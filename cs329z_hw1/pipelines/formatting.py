"""Render emails as text blocks for prompts."""
from cs329z_hw1.pipelines.config import CONFIG


def format_item(i, e, label):
    """
    Input:
        e = {"from": "alice@example.com",
        "subject": "Q3 report due",
        "body": "Please send the Q3 report by Friday."}
    Output:
        [3] HIGH
        From: alice@example.com
        Subject: Q3 report due
        Body: Please send the Q3 report by Friday.
    """
    body = (e.get("body") or "")[:CONFIG.digest.body_chars]
    return (f"[{i}] {label}\n"
            f"From: {e.get('from', '')}\n"
            f"Subject: {e.get('subject', '')}\n"
            f"Body: {body}")


def format_email_for_qa(e) -> str:
    """
    Input:
        e = {"id": "msg_042",
        "from": "alice@example.com",
        "to": ["bob@example.com", "carol@example.com"],
        "date": "2024-09-27",
        "subject": "Q3 report due",
        "body": "Please send the Q3 report by Friday."}
    Output:
        <email id="msg_042">
        From: alice@example.com
        To: bob@example.com, carol@example.com
        Date: 2024-09-27
        Subject: Q3 report due
        Please send the Q3 report by Friday.
        </email>
    """
    to = e.get("to") or []
    to = ", ".join(to) if isinstance(to, list) else str(to)
    return (f"<email id=\"{e.get('id', '')}\">\n"
            f"From: {e.get('from', '')}\nTo: {to}\nDate: {e.get('date', '')}\n"
            f"Subject: {e.get('subject', '')}\n"
            f"{(e.get('body') or '')[:CONFIG.email_qa.body_chars]}\n</email>")
