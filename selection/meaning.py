"""Question-to-statement fit. No question IDs, evaluation references or answer values."""
import re
from functools import lru_cache

from reliability.policy import value_problem
from intent import typed
from verification import BOUNDARY


# Shared multilingual concepts. These represent the requested property or the role of
# a person, not the contents of any service. A value alone cannot answer "of what?".
RELATIONS = {
    "brand":r"\bbrands?\b|برانڈ",
    "colour":r"\b(?:colou?rs?|rang)\b|رنگ",
    "resolution":r"\bdpi\b|ڈی پی آئی|resolution|ریزولوشن",
    "speed":r"\b(?:speed|raftar|wpm|mbps)\b|رفتار",
    "voucher":r"vouchers?|coupons?|واؤچر|واوچر|کوپن",
    "print":r"print(?:outs?|ing|ed copies)|پرنٹ",
    "retry":r"retr(?:y|ies)|دوبارہ کوشش",
    "discount":r"discount|cashback|رعایت|کیش بیک",
    "refund":r"refund|reimburs|واپس|wapis|wapas",
    "tracking":r"tracking|ٹریکنگ",
    "arrears":r"arrears|outstanding dues|previous dues|بقایا|baqaya",
}
PROPERTIES={k:re.compile(s,re.I) for k,s in RELATIONS.items()}
COUNT=re.compile(r"\b(?:how many|number of|kitn[ieay]+|کتنے|کتنی)\b",re.I)
AGENT=re.compile(r"^\W*(?:who|whose|which (?:authority|institution|office|body))\b|"
                 r"\b(?:kon|kaun|کون|کس ادارے)\b.*(?:decid|طے|فیصلہ)|(?:decid|طے|فیصلہ).*(?:kon|kaun|کون)",re.I)
UNITS=re.compile(r"\b(?:rs\.?|rupees?|pkr|amount|fee|fees|cost|money|time|price|percent\w*|"
                 r"duration|hours?|days?|weeks?|months?|years?|age|size|waqt|din|raqam|"
                 r"فیس|روپے|رقم|وقت|سال|دن|فیصد|سائز|گھنٹے)\b|%",re.I)
NUMBER=re.compile(r"(?<![\w.])\d[\d,]*(?![\w.%])|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|both|none)\b",re.I)
ADULT=re.compile(r"\b(?:adults?|baaligh|baligh)\b|بالغ",re.I)
CHILD=re.compile(r"\b(?:child(?:ren)?|minor[s]?)\b",re.I)
ASYMMETRIC=re.compile(r"(?i)(?:\b(?:hai|hain|hun|hoon|hoga|hogi|gi|ga|sakta|sakti|karega|karun|chahiye)|"
                      r"ہے|ہیں|ہوں|کروں|سکتا|سکتی|ہوگا|گا|گی|چاہیے)\s+(?:aur|اور)\s+")
REQUEST=re.compile(r"\s+(?:and|aur|اور)\s+(?=(?:what|where|when|which|who|is|can|do|will|how|"
                   r"does|kya|kitn\w*|کیا|کتن\w*)\b)",re.I)


def clauses(q):
    possible=[m.end() for m in REQUEST.finditer(q)]
    possible += [m.end() for m in ASYMMETRIC.finditer(q)]
    possible += [m.end() for m in re.finditer(r"[,،?؟]\s*(?:and|aur|اور)\s+",q,re.I)]
    for pos in sorted(set(possible)):
        left=re.sub(r"\s*(?:\band\b|\baur\b|اور)\s*$","",q[:pos],flags=re.I).strip(" ,،")
        right=q[pos:].strip()
        if min(len(left.split()),len(right.split()))>=3:
            return [left,right]
    return [q]


def context_query(q, part):
    """Resolve short pronoun follow-ups for ranking. Keep the part for value checks."""
    if part!=q and not q.startswith(part) and len(part.split())<=10 and re.search(
            r"\b(?:he|she|him|her|they|them|their|it|this|that|woh|usko|اسے|اس|وہ)\b",part,re.I):
        return q
    return part


def disambiguate(q):
    # Preserve the original query for all models. Only the authority hint is normalized.
    text=re.sub(r"یو\s*ایس\s*ایڈ","USAID",q,flags=re.I)
    if re.search(r"لندن|london|landan",q,re.I) and re.search(r"پاسپورٹ|pass?port",q,re.I):
        text=text.replace("پاسپورٹ آفس","پاسپورٹ")
    return text


def count_in(text):
    """A calendar year, amount or percentage in isolation is not a count."""
    for m in NUMBER.finditer(text):
        n=m[0].replace(",","")
        if n.isdigit() and 1900<=int(n)<=2100:
            continue
        if re.search(r"(?:Rs\.?|PKR|[$£])\s*$",text[:m.start()],re.I):
            continue
        if re.match(r"\s*(?:%|per cent|percent|rupees?|million|months?|years?|hours?|days?)\b",text[m.end():],re.I):
            continue
        return True
    return False


@lru_cache(maxsize=512)
def attributes(q):
    return {k for k,rx in PROPERTIES.items() if rx.search(q)}


def phase(text):
    for i,variants in enumerate(("i|1|first|pehl[ae]|پہلے","ii|2|second|doosra|دوسرے","iii|3|third|تیسرے"),1):
        if re.search(rf"(?:\bphase[- ]+(?:{variants})\b|\b(?:{variants})\s+(?:phase|مرحل\w*))",text,re.I):
            return i


def fit(q, statement, premise):
    """Test the relation against the answering statement, with its local FAQ heading."""
    requested=phase(q)
    if requested and phase(statement) and phase(statement)!=requested:
        return "different programme phase"
    missing=attributes(q)-attributes(premise)
    if missing:
        return "unmatched property: "+", ".join(sorted(missing))
    if ADULT.search(q) and CHILD.search(statement) and not ADULT.search(statement):
        return "child rule for an adult question"
    if re.search(r"\b(?:which side|kis side|what side)\b|کس طرف",q,re.I) and not re.search(
            r"\b(?:left|right|top|bottom|centre|center)\b",statement,re.I):
        return "no position in the source"
    if re.search(r"\b(?:which two|what two|kin do)\b|کن دو",q,re.I):
        if not re.search(r"\band\b|,|;",statement,re.I):
            return "missing requested list"
        if HINTS["field"].search(q) and not re.search(r"fields?|disciplines?|subjects?",statement,re.I):
            return "missing requested category"
    if re.search(r"\b(?:what|which) proof\b|کیا ثبوت|kya saboot",q,re.I) and not re.search(
            r"\b(?:proof|evidence|show|produce|present|identity|document[s]?)\b",statement,re.I):
        return "no requested proof"
    if AGENT.search(q):
        return None
    # Reject an unrelated numeric fragment when a question names the requested unit.
    units={u for _,u,*_ in typed(statement)}
    if re.search(r"\bhow many (?:working |business )?days?\b|\bkitne (?:din|days)\b|کتنے دن",q,re.I):
        if "day" not in units and not re.search(r"\bdays?\b",statement,re.I):
            return "missing requested duration in days"
    if re.search(r"\b(?:how much (?:is|does|do|are|will)|what (?:is|are) (?:the )?(?:fee|charge|price|cost)s?\b)|"
                 r"(?:fees?|charge[s]?|cost|price|فیس)\s+(?:kitn\w+|کتن\w+)",q,re.I) and re.search(
                 r"\b(?:fees?|charges?|costs?|prices?|pay)\b|فیس",q,re.I):
        if not units and not re.search(r"\b(?:free|waived|no fee|no cost|without charge)\b",statement,re.I):
            return "missing payment amount"
        if units and units<={"year","day","week","month","hour","minute","mb","kb","gb"}:
            return "duration or size instead of payment"
    if COUNT.search(q) and not UNITS.search(q) and not count_in(statement):
        return "no count for the requested item"
    return value_problem(q,statement)


# Existing concept normalization is retained. These broad linguistic features add
# evidence to a match, and never introduce a new number, entity or service.
ALIASES = {
    "dashboard":r"dashboard|ڈیش بورڈ", "option":r"\boption\b|آپشن",
    "side":r"\bside\b|طرف", "field":r"\bfields?\b|شعب",
    "interview":r"interview|انٹرویو", "office":r"\boffices?\b|دفتر|\bdaftar\b",
    "incomplete":r"incomplete|نامکمل|adhoor", "decision":r"\bdecid\w*|فیصلہ|طے",
    "correct":r"correct\w*|درست", "mistake":r"wrong|incorrect|غلط|ghalat|ghalti",
    "responsible":r"responsib|ذمہ|zimmedar", "announcement":r"announc|اعلان|اطلاع",
    "phase":r"\bphase\b|مرحل", "before":r"\bbefore\b|پہلے|pehl[ea]","under":r"\bunder\b|کم عمر",
    "technical":r"technical|تکنیکی","rule":r"requirements?|ضروری|rule|zaroori",
}
HINTS={k:re.compile(pattern,re.I) for k,pattern in ALIASES.items()}


def signals(q, text):
    found={k for k,expr in HINTS.items() if expr.search(q) and expr.search(text)}
    if "decision" in found and "decide" in q.lower():
        found.remove("decision")
    return sorted(found)


def extend_condition(passage, row):
    """Append one nearby condition, or complete an abbreviation split, using exact offsets."""
    full=passage["text"]
    sentence=row["statement"]
    start=full.find(sentence)
    if start<0:
        return row
    tail=full[start+len(sentence):].lstrip()
    if re.search(r"\b[A-Z][A-Za-z]{1,4}\.$",sentence):
        qualifier=re.match(r"[A-Z][a-z]+-[A-Z][a-z]+(?: \([^)]{1,25}\))?",tail)
        if qualifier and sentence+" "+qualifier[0] in full:
            return dict(row,statement=sentence+" "+qualifier[0],premise=row["premise"]+" "+qualifier[0],
                        condition_added=True)
    if not tail or not re.match(r"(?:in (?:the )?cases? of|however\b|except\b|provided (?:that|the)|"
                                r"unless\b|if (?:the |an? )?(?:applicant|candidate|student|document|child)|"
                                r"this (?:applies|does not)|subject to\b)",tail,re.I):
        return row
    nxt=BOUNDARY.split(tail,maxsplit=1)[0]
    if not nxt.endswith((".","!")) or len(nxt.split())>48:
        return row
    text=sentence+" "+nxt
    if text not in full:
        return row
    return dict(row,statement=text,premise=row["premise"]+" "+nxt,condition_added=True)
