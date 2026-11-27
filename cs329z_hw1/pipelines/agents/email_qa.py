import json, re

from cs329z_hw1.pipelines.config import CONFIG
from cs329z_hw1.pipelines.formatting import format_email_for_qa
from cs329z_hw1.pipelines.prompts import load_prompt, render_prompt


def parse_qa_reply(reply) -> dict:
    """Return {"action": "answer"|"search"|None, "answer", "query", "support"}.
    Never raises; unknown formats give action None."""
    text = reply if isinstance(reply, str) else ""
    out = {"action": None, "answer": None, "query": None,
           "support": re.findall(r"em-\d{5}", text)}

    # 1. JSON object (possibly inside a code fence or prose)
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict):
            action = str(obj.get("action", "")).strip().lower()
            if action == "search" and isinstance(obj.get("query"), str) and obj["query"].strip():
                return {**out, "action": "search", "query": obj["query"].strip()}
            if action == "answer" or "answer" in obj:
                ans = obj.get("answer")
                sup = obj.get("support")
                return {**out, "action": "answer",
                        "answer": None if ans is None else str(ans).strip(),
                        "support": [str(s) for s in sup] if isinstance(sup, list) else out["support"]}

    # 2. Line formats: "ANSWER: ..." / "SEARCH: ..." / "Next query: ..."
    m = re.search(r"^\s*answer\s*:\s*(.+)$", text, re.I | re.M)
    if m:
        return {**out, "action": "answer", "answer": m.group(1).strip()}
    m = re.search(r"(?:search|query)\s*:\s*(.+)$", text, re.I | re.M)
    if m and m.group(1).strip():
        return {**out, "action": "search", "query": m.group(1).strip()}
    return out


def email_qa(question, search, lm):
    cfg = CONFIG.email_qa
    hop_budget, qa_k = cfg.hop_budget, cfg.k
    no_answer = cfg.no_answer
    system_prompt = load_prompt("email_qa_system")

    seen: dict[str, dict] = {}   # id -> email, in retrieval order
    queries: list[str] = []
    query = question

    def ask(final: bool) -> dict:
        context = "\n\n".join(format_email_for_qa(e) for e in seen.values()) or "(no emails found)"
        rule = (load_prompt("email_qa_rule_final") if final
                else render_prompt("email_qa_rule_more", left=hop_budget - len(queries)))
        user_prompt = render_prompt("email_qa_user", question=question, context=context, rule=rule)
        try:
            reply = lm([{"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}])
        except Exception:
            reply = ""
        return parse_qa_reply(reply)

    decision = {"action": None}
    # The hop budget lives here, in code: the model can only suggest a query.
    while len(queries) < hop_budget:
        queries.append(query)
        try:
            results = search(query, qa_k) or []
        except Exception:
            results = []
        for e in results:
            if isinstance(e, dict) and e.get("id"):
                seen.setdefault(e["id"], e)

        decision = ask(final=len(queries) >= hop_budget)
        if decision["action"] != "search":
            break
        query = decision["query"]
        if query.strip().lower() in {q.strip().lower() for q in queries}:
            decision = ask(final=True)   # repeating a query cannot find anything new
            break

    if decision["action"] == "search":   # model still wants to search after the last hop
        decision = ask(final=True)
    if decision["action"] != "answer":
        return {"answer": None, "support": []}

    answer = decision["answer"]
    if answer is None or answer.strip().lower().strip(".") in no_answer:
        return {"answer": None, "support": []}

    # Keep only ids that search actually returned during this call.
    support = list(dict.fromkeys(s for s in decision["support"] if s in seen))
    if not support:
        # Fall back to the emails whose text contains the answer.
        needle = answer.lower()
        support = [i for i, e in seen.items() if needle and needle in (e.get("body") or "").lower()]
    return {"answer": answer, "support": support}
