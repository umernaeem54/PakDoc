"""Describe the requested fact before ranking, then require evidence for that fact.

The raw wording is preserved. In particular, the lexical alias minimum -> least
in search.py must not switch off a semantic check. There is no answer dictionary.
"""
from dataclasses import asdict,dataclass
from functools import lru_cache
import re

from selection.meaning import fit, count_in
from selection.release import problem as basic_guard
from reliability.policy import value_problem
from reader.language import clean_text, view
from reader.percent import percentage_role, mismatch


def rx(pattern):
    return re.compile(pattern,re.I)


LOW=rx(r"\b(?:minimum|min|at least|no less than|not less than|lower (?:age )?limit|youngest|kam (?:se|az) kam)\b|کم (?:از|سے) کم|کم ترین")
HIGH=rx(r"\b(?:maximum|max|at most|no more than|not (?:exceed|more than)|less than or equal|upper (?:age )?limit|"
        r"up to|oldest|or younger|zyada se zyada)\b|زیادہ سے زیادہ|بالائی حد")
AGE=rx(r"\b(?:age|ages|how old|youngest|oldest|umar|umr|ageing)\b|عمر")
EXPERIENCE=rx(r"\b(?:experience|employment history|service experience|taj[ru]+[ieau]?ba|tajurba)\b|تجرب")
VALIDITY=rx(r"\b(?:valid(?:ity)?|expire[sd]?|expiry|expiration)\b|میعاد|کارآمد|معیاد")
DURATION=rx(r"\b(?:duration|how long|muddat|dorani\w*|arsa|length of|how many (?:academic )?(?:years?|months?|semesters?))\b|دورانیہ|مدت|کتنے (?:سال|مہینے)")
MEASURE=rx(r"\b(?:how (?:much|many|long)|what (?:is|are)|number of|price|amount|sum of|kitn[aeyi]+\w*|"
           r"raqam|rak[a]m|rupees?|rup[aey]+\w*)\b|کتن|رقم|روپے")
FINANCE=rx(r"\b(?:money|costs?|price|charges?|fee[s]?|stipends?|allowances?|expenses?|grant|salary|cash|amount|"
           r"funding|budget|rup[aey]+\w*|rupees?|raqam|pais[ae]\w*|kharcha)\b|فیس|وظیفے کی رقم|الاؤنس|قیمت|اخراجات|رقم|روپے|تنخواہ")
DAYS=rx(r"\b(?:how many (?:working |business )?days|kitn\w+ (?:din|days))\b|کتنے دن")
NUMBER=r"(?:\d{1,4}(?:[.]\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|eighteen|twenty)"
PERIOD=rx(r"\b"+NUMBER+r"(?:\s*(?:-|–|to|or|/)\s*"+NUMBER+r")?[- ]+(?:(?:academic|working|business) )?"
          r"(?:days?|years?|months?|weeks?|hours?|semesters?|minutes?)\b")
RANGE=rx(r"\b(?:between\s+)?"+NUMBER+r"\s*(?:-|–|to|and)\s*"+NUMBER+r"\s*(?:years?|yrs?)\b")
SPLIT=rx(r"(?<!\bRs)(?<!\bNo)(?:\.\s+(?=[A-Z(])|[;!?\n]|\s+(?:whereas|while)\s+)")
AGE_LABEL=rx(r"\b(?:age(?:d|s)?|years? old|years? of age|under[- ]\d+|\d+ or younger|younger than|older than)\b")
TENURE=rx(r"\b(?:experience|employment|worked|prior service|practice)\b")
VALID_LABEL=rx(r"\b(?:validity|valid for|expire[sd]?|period of validity|issued for|with a validity)\b")
CURRENCY=rx(r"(?i)(?:\b(?:rs\.?|pkr|gbp|usd)\s*[\d,]+|[£$]\s*\d|[\d,]+\s*(?:rupees?|pounds?|dollars?)\b|"
            r"\b(?:free of charge|at no cost|no fee|no charge|no payment|waived|without charge)\b)")
TIME=rx(r"(?:\b(?:what time|opening hours|closing time|at what hour|kitne baj[ae]y?|timings)\b|کتنے بجے|کس وقت)")
COVER=rx(r"\b(?:pay for|covers?|includes?|provides?|funds?|entitled to|expense[s]? for)\s+(?:the |my |a )?([^,?!.]{2,64})")
PAY=rx(r"\b(?:payments?|pay|paid|paying|fees?|charges?|invoice|wallet|deposit|adaigi|adaegi)\b|فیس|ادائیگی|والیٹ|والٹ")
CHANNEL=rx(r"\b(?:via|using|through|with|by|from)\s+(?:(?:my|a|an|the)\s+)?([\w.-]+(?:\s+[\w.-]+){0,2})")
WALLET=rx(r"([\w.-]+)\s+(?:wallet|وال[ی]?ٹ)\b")
PAY_STOP=set(("pay payment fee paid use with via using my your me i can the is a an this on to of for at from "
              "and by transfer portal account system service bank banking mobile internet a online phone app "
              "application form card wallet scholarship cashless debit credit mode method office or in cash which what how receipt incorrect wrong ghalti galti ghalat kon fee challan any fees required online "
              "kya se say kar karun karna hai ki kay k hain apply sakta do option through charges invoice "
              "والیٹ والٹ کارڈ بینک سے میں کیا رقم فیس ادائیگی آن لائن کر اور کی کے آپ کس غلط غلطی وجہ").split())
TRANSPORT=rx(r"\b(?:trains?|rail(?:way)?s?|buses|bus|flights?|ferries|coaches|gaariyan|gariyan)\b|ٹرین|ریل گاڑ|پرواز|بسیں")
NAMES=rx(r"\b(?:list|names?|which|what (?:are|trains|buses|flights)|kon(?:si|se)?|kaun|naam|chalti|chaltein|between)\b|فہرست|نام|کون|چلتی|چلنے")
DOCS=rx(r"\b(?:documents|paperwork|papers|kaghaz\w*|kaaghaz\w*|checklist)\b|دستاویزات|کاغذات")
APPLY=rx(r"\b(?:need|needed|required|require|bring|take|attach|upload|which|what|submit|kaun|kon|chahiye|lagane)\b|چاہی|درکار|کون|ضروری")
APPOINT=rx(r"\b(?:appointment|booking|walk[- ]?in|appointments)\b|اپائنٹمنٹ|اپوائنٹمنٹ|بکنگ")
BOOK=rx(r"\b(?:need|mandatory|without|require[d]?|book|necessary|compulsory|walk[- ]?in|chahiye|zar[o]+ri|bina|baghair)\b|ضرور|بغیر|لازم|درکار")
CONTACT=rx(r"\b(?:contact|rabta|raabta|reach|helpline)\b|رابط")
WAIT=rx(r"\b(?:where (?:do|should|must|can|will) i wait|kahan (?:intezar|intizar)|wait (?:kahan|kidhar))\b|کہاں انتظار|انتظار کہاں")
WEEKDAYS=set("monday tuesday wednesday thursday friday saturday sunday".split())
SCHEDULE=rx(r"\b(?:hours|timings?|open|close|baje|bajay)\b|بجے|اوقات")


def named_method(q):
    """Capture open-vocabulary instrument names, including previously unseen wallets."""
    if not PAY.search(q):
        return ""
    wallet=WALLET.search(q)
    if wallet and wallet[1] not in PAY_STOP:
        return wallet[1].strip(".")
    for match in CHANNEL.finditer(q):
        before=q[:match.start()]
        if not PAY.search(before) and not re.search(r"(?:to pay|payment|deposit)",q[match.end():]):
            continue
        first=match[1].split()[0].strip(".")
        if first not in PAY_STOP and first not in {"degree","passport","document","attestation","renewal","scholarship","hec","admission"}:
            return first
    # A provider can also be the subject of an acceptance question, or occur
    # before a postposition. Match the syntactic slot, never a vendor list.
    for pattern in (r"\b([\u0600-\u06ff]{2,})\s+(?:سے|کے ذریعے)\b.{0,46}(?:فیس|ادا|ادائیگی)",
                    r"\b([\w-]+)\s+(?:is |be )?(?:accepted|supported|allowed)\b",
                    r"\b(?:use|accepts?|supports?)\s+(?:my )?([\w-]+)\s+(?:for|to|as|on|ki|ka)\b",
                    r"\b([\w-]{3,})\s+(?:se|say|کے ذریعے|سے)\s+(?:de|ho|کر|ہو|جمع|ادا|pay|fee|فیس|ادائیگی)\w*",
                    r"\b([\w-]{3,})\s+(?:se|کے ذریعے|سے)\b.{0,50}(?:fee|pay|ادا|فیس)"):
        for m in re.finditer(pattern,q):
            if m[1] not in PAY_STOP:
                return m[1]
    m=re.search(r"\b(?:accept|supports?|accepts?|use|use my)\s+(?:my |a |an )?([\w-]+)\s+(?:pay|wallet|app|payment)\b",q)
    if m and m[1] not in PAY_STOP:
        return m[1]
    return ""


def quantity(q):
    # An age mentioned as background is not necessarily the question, e.g. renewal for a child.
    if re.search(r"\b(?:who|which (?:body|authority))\b.*(?:decid|fix|sets?)|فیصلہ.*کون|decide.*(?:kon|kaun)",q):
        return ""
    if TIME.search(q) or SCHEDULE.search(q) and set(view(q)) & WEEKDAYS:
        return "clock"
    if EXPERIENCE.search(q) and (MEASURE.search(q) or re.search(r"required|need|درکار|zaroori",q)):
        return "experience"
    if VALIDITY.search(q) and (DURATION.search(q) or re.search(r"validity|میعاد|معیاد|valid for how",q)):
        return "validity"
    if AGE.search(q) and (LOW.search(q) or HIGH.search(q) or MEASURE.search(q) or
                            re.search(r"(?:age|umr|umar) .{0,20}(?:limit|hadd?|requirement|restriction)|how old|عمر.{0,16}حد",q)):
        return "age"
    if re.search(r"percent|%|feesad|فیصد",q) and (MEASURE.search(q) or LOW.search(q) or HIGH.search(q) or "percent" in q):
        return "percentage"
    if DAYS.search(q):
        return "days"
    if FINANCE.search(q) and (MEASURE.search(q) or LOW.search(q) or HIGH.search(q)) and not re.search(
            r"\b(?:how many (?:trainees|students|payments|fees|allowances|install?ments|scholarships)|how long)\b",q):
        return "money"
    if DURATION.search(q) or re.search(r"kitn\w* (?:saal|sal|mahin\w*)",q):
        return "duration"
    if re.search(r"\bhow many\b|\bnumber of\b",q):
        return "count"
    return ""


VALUE=rx(r"\b"+NUMBER+r"\b(?:\s*(?:-|–|to|or|and)\s*"+NUMBER+r"\b)?")
STUDY=rx(r"\b(?:degree|course|programme?|curriculum|semester|study|duration|undergraduate|postgraduate)\b")


def time_values(clause):
    """Bind each number to its local role. No influence across another value or list item."""
    values=list(VALUE.finditer(clause))
    for i,n in enumerate(values):
        start=values[i-1].end() if i else 0
        stop=values[i+1].start() if i+1<len(values) else len(clause)
        left=clause[max(start,n.start()-72):n.start()]
        right=clause[n.end():min(stop,n.end()+56)]
        left=re.split(r",|:|\band\b|\bbut\b|\bwith\b",left,flags=re.I)[-1]
        right=re.split(r",|;|\band\b|\bbut\b|\bwith\b",right,flags=re.I)[0]
        name=n.group()
        context=left+name+right
        period=PERIOD.match(name+right)
        # Explicit postpositions take priority over more distant role words.
        if re.match(r"^[- ]*(?:years?[- ]+(?:old|of age)|or (?:older|younger))\b",right,re.I):
            role="age"
        elif re.match(r"^[- ]*years? (?:of |of relevant |of work )?experience\b",right,re.I):
            role="experience"
        elif re.match(r"^[- ]*years? (?:degree|course|program|programme)\b",right,re.I):
            role="duration"
        else:
            roles=[(abs(m.end()-len(left)) if m.end()<=len(left) else abs(m.start()-len(left)-len(name)),tag)
                   for tag,rule in (("age",AGE_LABEL),("experience",TENURE),("validity",VALID_LABEL),("duration",STUDY))
                   for m in rule.finditer(context)]
            role=min(roles)[1] if roles else "duration"
        if role=="age":
            if re.match(r"\s*(?:%|percent|rupees?|days?|months? of experience)",right,re.I):
                continue
            if not period and not re.search(r"\b(?:age[d]?|older|younger|under)\b.{0,26}\d",context,re.I):
                continue
        elif not period:
            continue
        yield role,context,left+name


def measure_issue(kind,bound,text):
    if not kind:
        return None
    if kind=="clock":
        if not re.search(r"\b\d{1,2}(?::\d\d|\s*[ap]\.?m\.?)",text,re.I):
            return "no clock time"
    elif kind=="money":
        if not CURRENCY.search(text):
            return "no monetary value or exemption"
    elif kind=="percentage":
        if not re.search(r"\d[\d. ]*(?:%|percent)",text,re.I):
            return "no percentage value"
    elif kind=="count":
        if not count_in(text):
            return "no item count"
    elif kind=="days":
        if not re.search(NUMBER+r"\s+(?:(?:business|working) )?days?",text,re.I):
            return "no number of days"
    else:
        for clause in SPLIT.split(text):
            if kind=="age" and re.search(r"\bno (?:minimum |maximum )?age (?:limit|requirement|restriction)",clause,re.I):
                if not (bound=="min" and HIGH.search(clause) or bound=="max" and LOW.search(clause)):
                    return None
            if kind=="experience" and re.search(r"\bno (?:work |prior |professional )?experience\b",clause,re.I):
                return None
            for role,context,before in time_values(clause):
                if role!=kind:
                    continue
                if bound=="min" and not (LOW.search(before) or RANGE.search(context) or re.search(
                        r"or older|and above|not younger|or above|or over|older than|greater than or equal",context,re.I)):
                    continue
                if bound=="max" and not (HIGH.search(context) or RANGE.search(context) or re.search(
                        r"below|younger than|not older|under |no older|not more|must be less than",context,re.I)):
                    continue
                return None
        return "no matching "+({"min":"lower ","max":"upper "}.get(bound,""))+kind+" value"
    return None


@dataclass(frozen=True)
class Request:
    kind: str
    bound: str
    form: str
    method: str
    concepts: tuple

    def trace(self):
        return asdict(self)


@lru_cache(maxsize=512)
def understand(question):
    q=clean_text(question)
    kind=quantity(q)
    bound="min" if LOW.search(q) else "max" if HIGH.search(q) else ""
    form="fact"
    if TRANSPORT.search(q) and not kind and (NAMES.search(q) or re.search(
            r"\b(?:from|to|se|between|jaati|jati|chalne|darmiyan)\b|درمیان|سے",q)) and not re.search(
            r"ticket|refund|fare|charges|porter|luggage|baggage|delay|cancel|کرایہ|ٹکٹ|سامان",q):
        form="route list"
    elif APPOINT.search(q) and BOOK.search(q) and not kind and not re.search(r"what (?:document|time)|who|how many|parent|والد",q):
        form="booking"
    elif CONTACT.search(q) and not kind:
        form="contact"
    elif WAIT.search(q):
        form="location"
    elif DOCS.search(q) and APPLY.search(q) and not kind and not re.search(
            r"set[s]? of|single set|share|both|separate|individual|کاپی|الگ",q):
        form="checklist"
    return Request(kind,bound,form,named_method(q),view(q))


def route_match(q,text):
    # A route pair and a named service or service number are both necessary.
    # Station names, prices and generic vehicle nouns alone do not qualify.
    pair=re.search(r"(?:\b(?:between|from)\s+)?\b([\w-]+)\s+(?:and|to|se|سے|اور)\s+([\w-]+)",q,re.I)
    if pair and not all(re.search(r"\b"+re.escape(city)+r"\b",text,re.I) for city in pair.groups()):
        return False
    named=re.search(r"\b[A-Z][\w'-]+(?: [A-Z][\w'-]+){0,3} (?:Express|Mail|Limited|Passenger|Shuttle|Service)\b|"
                    r"\b(?:Train|Flight|Bus|Route)\s*(?:No\.?|#|number|:)\s*[A-Z]*[- ]?\d+|\b\d{1,3}(?:UP|DN)\b",text)
    link=re.search(r"\b(?:runs?|between|operates?|to|via|route|connects?|departs?|arrives?)\b|[→|–]",text,re.I)
    return bool(named and link)


def check(question,text,premise):
    """Check the same request against either a quote or an Assisted claim."""
    spec=understand(question)
    q=clean_text(question)
    issue=measure_issue(spec.kind,spec.bound,text) or mismatch(percentage_role(question),text)
    if issue:
        return issue
    if spec.method and re.sub(r"\W","",spec.method) not in re.sub(r"\W","",clean_text(text)):
        return "named payment method absent"
    if spec.form=="route list" and not route_match(q,text):
        return "no named service on the requested route"
    if spec.form=="booking":
        if not re.search(r"\b(?:book|schedule|make|require|have|arrange)\b.{0,28}\bappointment|"
                         r"\bappointments?\b.{0,40}\b(?:mandatory|required|necessary|compulsory|optional|must be booked)\b|"
                         r"\bwithout\b.{0,24}\b(?:booking|appointment)\b|walk[- ]?in",text,re.I):
            return "no booking requirement"
        if re.search(r"senior citizens?|elderly|priority (?:processing|service)",text,re.I) and not re.search(
                r"senior|elderly|priority|بزرگ|ترجیح",q):
            return "only a special group's booking rule"
    if "refund" in spec.concepts and "fee" in spec.concepts and not (
            "refund" in view(premise) and "fee" in view(premise)):
        return "no fee refund rule"
    if spec.form=="contact" and not re.search(r"@|https?://|(?:\w+\.)+(?:pk|org|com)\b|\d[\d ()+-]{5,}\d|\b(?:helpdesk|helpline|contact|call)\b",text,re.I):
        return "no contact details"
    if spec.form=="location" and not re.search(r"\b(?:at|in|near|inside|outside|hall|desk|counter|floor|room|office)\b",text,re.I):
        return "no location"
    if spec.kind=="clock":
        requested=set(spec.concepts)&WEEKDAYS
        if requested-set(view(text)):
            return "day label missing"
    # Requested benefits may be named even when no number was requested.
    obj=COVER.search(q)
    if obj and re.search(r"\b(?:pay for|cover[s]?|include[s]?)\b",q):
        nouns=set(view(obj[1]))-{"student","application","scholarship","payment","university","education","document","cost","fee"}
        if nouns and not nouns.intersection(view(premise)):
            return "no evidence for the requested object"
    old=fit(question,text,premise)
    if old=="no count for the requested item" and spec.kind in {"money","clock","percentage","duration","experience","age","validity","days"}:
        old=value_problem(question,text)
    if old=="no requested value" and spec.kind in {"clock","money","validity","duration","age","experience","days"}:
        old=None  # measure_issue has already checked the actual unit and role.
    return old or basic_guard(question,text)
