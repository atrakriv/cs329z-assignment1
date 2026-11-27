import json, re

from cs329z_hw1.pipelines.config import CONFIG
from cs329z_hw1.pipelines.prompts import load_prompt, render_prompt

CATEGORIES = CONFIG.priority.categories


def parse_reply(reply: str) -> dict:
    # 1. Pull out a {...} block (handles ```json fences and extra prose)
    m = re.search(r"\{.*?\}", reply, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            cat = str(obj.get("category", "")).strip().lower()
            if cat in CATEGORIES:
                return {"category": cat, "reason": str(obj.get("reason", "")).strip()}
        except json.JSONDecodeError:
            pass

    # 2. Fallback: regex for the keys directly (malformed JSON, single quotes, etc.)
    cat_m = re.search(r"""["']?category["']?\s*[:=]\s*["']?(urgent|normal|ignore)\b""", reply, re.I)
    reason_m = re.search(r"""["']?reason["']?\s*[:=]\s*["'](.*?)["']\s*[,}]""", reply, re.I | re.DOTALL)
    if cat_m:
        return {"category": cat_m.group(1).lower(),
                "reason": reason_m.group(1).strip() if reason_m else ""}

    # 3. Nothing usable
    return {"category": "unknown", "reason": f"nothing usable in reply: {reply.strip()}"}


def priority(lm, email):
    user_prompt = render_prompt(
        "priority_user",
        to=email.get("to", ""),
        sender=email.get("from", ""),
        date=email.get("date", ""),
        body=email.get("body", ""),
    )
    reply = lm([{"role": "system", "content": load_prompt("priority_system")},
                {"role": "user", "content": user_prompt}])
    return parse_reply(reply)
