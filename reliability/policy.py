"""What is being asked, and which sources are in scope? No benchmark data here."""
import re

from corpus import COLLECTIONS
from intent import SENSITIVE, route, typed, words
from official import DISCARD, SERVICES

# A conjunction between requested facts differs from a list of names or organisations.
JOIN = re.compile(
    r"(?:[,،?؟]\s*(?:and|aur|اور)\s+|"
    r"(?<=\s)(?:and|aur|اور)\s+(?=(?:what|how|when|does|can|where|is|which|who|will|"
    r"kya|kitn\w*|کیا|کتن\w*)\b)|"
    r"(?<=ہے) اور |(?<=ہیں) اور |(?<=گا) اور |(?<=hai) aur |(?<=hain) aur )", re.I)


def parts(question):
    chunks = [s.strip() for s in JOIN.split(question, maxsplit=1) if s.strip()]
    return chunks if len(chunks)==2 and all(len(s.split())>=3 for s in chunks) else [question]


def resolve_scope(q, mode, selected, custom):
    service, err = route(q, selected, bool(custom))
    if DISCARD.search(q):
        return None, "Please ask a public service question without model instructions."
    if mode == "Live":
        return service, err
    if mode != "Archive" or custom:
        raise ValueError("Choose Archive or use Live for a specific official page.")
    # Document mentions (e.g. a NADRA card) need not identify the authority being asked about.
    matches = [s for s in COLLECTIONS if re.search(SERVICES[s]["match"], q, re.I)]
    if err and err.startswith(("Enter", "This collection", "That passport", "Please name one passport")):
        return None, err
    if selected:
        if selected not in COLLECTIONS:
            return None, "This service is outside the archived collection. Try Live."
        if matches and selected not in matches:
            return None, "Please select the authority named in your question."
        return selected, None
    if len(matches)==1:
        return matches[0], None
    if service and service not in COLLECTIONS:
        return None, "This service is outside the archived collection. Try Live."
    if len(matches)>1 or (err and err.startswith("Do you mean")):
        return None, "Please choose one service so the answer applies to the correct authority."
    if err and err.startswith("Which scholarship") and len(words(q)) < 2:
        return None, err
    # No service keyword is required for an archive search.
    return None, None


AMOUNT = re.compile(r"\b(?:how (?:many|much|long)|number of|percentage|kitn\w*|کتن\w*|فیصد)\b",re.I)
VALUE = re.compile(r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|both|(?<!-)free|none|no fee)\b",re.I)
# An allowance for X is not evidence of an allowance for Y. Only apply the attribute
# check to measured values. Background age or status is not a request for a value.
ATTRIBUTES = SENSITIVE | {"phone","laptop","late","bus","hostel","book","living","tuition","tracking"}


def value_problem(q, statement):
    need = words(q)
    if not AMOUNT.search(q) and not need & {"fee","rate","amount","price","penalty","minimum","maximum","salary","typing"}:
        return None
    if AMOUNT.search(q) and not (typed(statement) or VALUE.search(statement)):
        return "no requested value"
    if (need & ATTRIBUTES) - words(statement):
        return "different measured attribute"
    if "typing" in need and not any(u=="wpm" for _,u,*_ in typed(statement)):
        return "wrong measurement unit"
    if ("percentage" in need or "%" in q) and not re.search(r"%|percent", statement, re.I):
        return "no percentage"
    return None
