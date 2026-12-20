"""Match a percentage to a distribution, an assessment weight or a qualifying mark."""
from functools import lru_cache
import re

RATE = re.compile(r"percent|%|fee?sad|فیصد", re.I)
SHARE = re.compile(r"\b(?:share of|proportion of|fraction of|quota|reserv\w*|allocat\w*|distribut\w*|"
                   r"hissa|hissah|seats?|slots?|go(?:es|ing) to)\b|کوٹہ|حصہ|مختص|تقسیم|نشست", re.I)
MARK = re.compile(r"\b(?:marks?|grades?|scor\w*|passing|pass|gpa|f[.]?sc|matric\w*|exam\w*)\b|نمبر|امتحان|"
                  r"ایف ایس سی|پاس کرنے", re.I)
WEIGHT = re.compile(r"weight(?:age)?|contribut\w*|compris\w*|counts? towards?|وزن", re.I)
DISTRIBUTION = re.compile(r"allocat|reserv|quota|distribut|earmark|awarded to|set aside|go(?:es|ing) to|"
                          r"of (?:the )?(?:awards|places|slots|scholarships|grants|seats|vacancies)", re.I)


@lru_cache(maxsize=512)
def percentage_role(q):
    if not RATE.search(q) and not re.search(r"(?:share|fraction|proportion) of\b",q,re.I):
        return ""
    if WEIGHT.search(q):
        return "weight"
    if SHARE.search(q):
        return "allocation"
    if MARK.search(q):
        return "academic score"
    return ""


def mismatch(role,text):
    if not role:
        return None
    # A neighbouring sentence may discuss a different percentage.
    pattern={"allocation":DISTRIBUTION,"weight":WEIGHT,"academic score":MARK}[role]
    for clause in re.split(r"[;!?]|\.\s+(?=[A-Z])",text):
        if not re.search(r"\d[\d. ]*(?:%|percent)",clause,re.I):
            continue
        if pattern.search(clause) and not (role=="academic score" and DISTRIBUTION.search(clause)):
            return None
    return f"percentage does not describe {role}"
