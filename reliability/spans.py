"""Present exact answer spans without cutting a FAQ away from its question."""
import re
from official import DISCARD
from verification import BOUNDARY


def spans(p):
    text = p["text"]
    # Keep short FAQs intact, including exceptions that qualify the first sentence.
    if "?" in text and len(text.split()) <= 65:
        heading, reply = text.split("?", 1)
        reply = reply.strip()
        if reply and "?" not in reply and not DISCARD.search(text):
            yield reply, text
            return
    heading = ""
    for i, raw in enumerate(BOUNDARY.split(text)):
        piece = re.sub(r"^(?:\d+\.\s+|\|\s*)", "", raw.strip()).strip()
        if not piece or DISCARD.search(piece):
            continue
        if piece.endswith("?"):
            heading = piece
            continue
        if len(piece.split()) < 3 or (i == 0 and piece[0].islower()):
            continue
        if not piece.endswith((".", "!", "?", "۔")) and len(text.split()) >= 95:
            continue
        if piece in text:
            yield piece, (heading+" "+piece).strip()


def candidates(passages):
    rows, seen = [], set()
    for label, p in enumerate(passages, 1):
        for statement, premise in spans(p):
            key = (p["url"], premise)
            if key in seen:
                continue
            seen.add(key)
            rows.append(dict(label=label, pid=p["pid"], url=p["url"], statement=statement,
                             premise=premise))
    return rows
