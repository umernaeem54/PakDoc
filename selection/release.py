"""Baseline reader and shared claim checks for the two Fast readers."""
import re

from selection.engine import PakDoc as StudyEngine, verify
from reliability.scoring import stems

# A query string is not an answer to an FAQ. This also excludes isolated tracking
# or form parameters when an archived HTML link contains a literal question mark.
PARAM = re.compile(r"(?:[\w.%-]+=[^\s&]*(?:&|$))+",re.I)
RATE = re.compile(r"\b(?:fees?|charges?|prices?|surcharges?|costs?|rates?|payable)\b|فیس|قیمت|چارج",re.I)
VALUE_REQUEST = re.compile(r"\b(?:how much|what (?:is|are)|what(?:'s| fee)|kitn\w*|rate|price)\b|کتن|کیا ہے",re.I)
MONEY = re.compile(r"(?:\b(?:rs\.?|pkr|gbp|usd|rupees?|pounds?|dollars?)\s*|[£$])\d|"
                   r"\d\s*(?:rupees?|pounds?|dollars?|percent|%)|\b(?:no (?:fee|charge)|free of charge|waived|without charge)\b",re.I)
# An expedited service is a distinct tariff. A payment network by itself does
# not establish that an instrument is accepted. Only bind explicitly named types.
TARIFF=re.compile(r"\b(?:urgent|expedited|express|fast[- ]track|rush|fori|fauri)\b|فوری|ارجنٹ",re.I)
INSTRUMENTS=[
    re.compile(r"\b"+s+r"[- ]?cards?\b|"+u+r"\s*کارڈ",re.I)
    for s,u in (("credit","کریڈٹ"),("debit","ڈیبٹ"))
]


def problem(part,text):
    if PARAM.fullmatch(text.strip()) or re.fullmatch(r"https?://\S+",text.strip(),re.I):
        return "isolated link or query parameter"
    if RATE.search(part):
        if TARIFF.search(part) and not TARIFF.search(text):
            return "no evidence for the requested tariff"
        if VALUE_REQUEST.search(part) and not MONEY.search(text):
            return "no explicit price or exemption"
    if any(pattern.search(part) and not pattern.search(text) for pattern in INSTRUMENTS):
        return "payment instrument not specified"
    return None


def claims(checker,part,source,draft):
    checks=verify(checker,part,source,draft)
    matched=stems(part)&stems(source["statement"])
    for c in checks:
        issue=problem(part,c["claim"])
        if issue:
            c["problems"].append(issue)
        if len(matched)>=2 and not matched.intersection(stems(c["claim"])):
            c["problems"].append("draft loses all matched focus terms")
    return checks


class PakDoc(StudyEngine):
    """The single public engine. Apply the same safeguards to both sources and answer styles."""
    accepted_claims=staticmethod(claims)

    def decide(self,r,evidence_sets):
        for part,_,_,rows in evidence_sets:
            for c in rows:
                issue=problem(part,c["statement"])
                if issue and issue not in c["problems"]:
                    c["problems"].append(issue)
        return super().decide(r,evidence_sets)
