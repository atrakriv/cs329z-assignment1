from concurrent.futures import ThreadPoolExecutor

from cs329z_hw1.pipelines.config import CONFIG
from cs329z_hw1.pipelines.formatting import format_item
from cs329z_hw1.pipelines.prompts import load_prompt, render_prompt
from cs329z_hw1.pipelines.tasks.priority import priority


def daily_digest(lm, emails):
    if not emails:
        return "No important emails today."

    with ThreadPoolExecutor(max_workers=CONFIG.digest.max_workers) as pool:
        # pool.map: same order as emails
        results = list(pool.map(lambda e: priority(lm, e), emails))

    # pair each email with its classification
    classified = [{"email": e, "category": r["category"], "reason": r["reason"]}
                  for e, r in zip(emails, results)]

    # treat unknown as normal
    for c in classified:
        if c["category"] == "unknown":
            c["category"] = "normal"
    # drop ignore
    kept = [c for c in classified if c["category"] != "ignore"]

    # group by thread, keeping the most urgent item per thread
    score = {"urgent": 2, "normal": 1}
    by_thread = {}
    for k in kept:
        tid = k["email"].get("thread_id")
        if tid not in by_thread or score[k["category"]] > score[by_thread[tid]["category"]]:
            by_thread[tid] = k

    items = sorted(by_thread.values(), key=lambda c: score[c["category"]], reverse=True)

    item_text = "\n\n".join(
        format_item(n, c["email"], c["category"].upper())
        for n, c in enumerate(items, 1)
    )
    user_prompt = render_prompt("digest_user", date=emails[0].get("date", ""), items=item_text)

    return lm([{"role": "system", "content": load_prompt("digest_system")},
               {"role": "user", "content": user_prompt}])
