"""Shared question analysis, scope, typed quantities and answer-slot constraints."""
from dataclasses import dataclass
from decimal import Decimal
import re
from official import SERVICES
from search import normalized, GENERIC

# Phrases are aliases for the user's requested relation, never answers or benchmark IDs.
LEXICON = {
    "age":r"\bage\b|عمر|umar|umr",
    "duration":r"\bvalidity\b|valid for|میعاد|muddat",
    "salary":r"\bsalary\b|تنخواہ|tankhwa",
    "discount":r"discount|رعایت|چھوٹ",
    "penalty":r"penalty|جرمانہ|jurmana",
    "daily":r"daily|per day|روزانہ|rozana",
    "currency":r"currency|کرنسی",
    "transport":r"transport|ٹرانسپورٹ",
    "typing":r"\b(?:typing|wpm|keystrokes?)\b|ٹائپنگ|الفاظ فی منٹ",
    "speed":r"\bspeed\b|رفتار|raftar",
    "parking":r"parking|پارکنگ",
    "reset":r"\breset\w*|ری سیٹ",
    "password":r"password|پاس ورڈ",
    "internet":r"internet|انٹرنیٹ",
    "clothing":r"clothing|clothes|لباس|کپڑ",
    "laptop":r"laptop|لیپ ٹاپ",
    "insurance":r"insurance|انشورنس",
    "photocopy":r"photo\s*cop(?:y|ies)|فوٹوکاپ|فوٹو کاپ",
    "endorse":r"endorse\w*|اندراج|درج کر|اینڈورس",
    "uncollected":r"uncollected|not collected|left unclaimed|وصول نہ|collect na",
    "female":r"\b(?:female|girls?|daughter|larki)\b|لڑکی|بچی",
    "male":r"\b(?:male|boys?|son|larka)\b|لڑکا|لڑکے",
    "thumb":r"thumb|angutha|انگوٹھ",
    "channel":r"notifi\w*|notify|inform(?:ed)?|sms|e-?mail|اطلاع|مطلع|پیغام",
    "annual":r"annual\w*|per year|every year|each year|سالانہ|ہر سال|har saal",
    "form":r"\bforms?\b|فارم",
    "self":r"self[- ]?(?:financ|support)|سیلف",
    "affiliated":r"affiliated|الحاق",
    "weight":r"weight(?:age)?|merit|میرٹ|وزن",
    "hssc":r"\bhssc\b|ایچ ایس ایس سی",
    "ssc":r"\bssc\b|(?<!ایچ )ایس ایس سی",
    "upload":r"upload\w*|اپ لوڈ",
    "size":r"size|سائز|میگابائٹ|\bmb\b",
    "file":r"\bfiles?\b|فائل",
    "time":r"duration|working days|how long|processing time|کتنے دن|کتنا وقت|kitne din|kitna waqt",
    "batch":r"batch(?:es)?|بیچ",
    "payment":r"payment|payable|ادائیگی|adaigi",
    "fee":r"\b(?:fees?|charges?|costs?|price)\b|فیس|charges",
    "cnic":r"\bcnic\b|شناختی کارڈ",
    "individual":r"\bindividuals?\b|انفرادی|شخص",
    "company":r"companies|company|کمپنی",
    "ntn":r"\bntn\b|ٹیکس نمبر",
    "registration":r"registr\w+|enrol\w+|رجسٹریشن",
    "character":r"character|کریکٹر",
    "parcel":r"parcels?|پارسل",
    "refund":r"refund\w*|واپس|wapas",
    "train":r"trains?|ٹرین",
}
RULES={k:re.compile(v,re.I) for k,v in LEXICON.items()}
FILLERS=set("har me milein milti miltay mile milte bataen batao kiye diya diye di offer offered offering get many each receive receipts receiving apply applying eligible total stated hec government pakistan service question tell fast repeat required under aur chahiye kia k har chahta chahte yeh ma mjhe krna guide one per e issued available please one".split())
UR_STOP=set("کا کی کے میں سے ہے ہیں کو کیا کس کون اور تو لیے لئے اگر ہر ایک دو تین کتنے کتنی کتنا کتنے کون کو پر بعد تک وہ جا ہو سکتا سکتی ہوتا ہوتی کرنا کریں دینا چاہیے نہیں بھی دی جاتی جاتا گیا گئے نے بارے مجھے کب کیسے کہاں ساتھ کیا ضروری کے ان مجھے بتائیں اس وہ رہے جاتے دوران سکتے کس طرح کم سے کم کتنے چاہئیں والی والے والے ساتھ لازمی کن کا نام ہوں کیا ملتا ملتی ملتے کیا چاہیئے وقت پہلے".split())
GENERIC_TERMS=set("scholarship scholarships programme program requirements government public service official london application information basic news needbased commission income tax details pakistani applicant candidate students pakistan under students scholarship nbs hec financial assistance one".split())
SENSITIVE={'salary','transport','age','discount','penalty','daily','speed','typing','parking','password','reset','internet','clothing','laptop','insurance',
           'photocopy','endorse','uncollected','self','affiliated','character','parcel','ntn','refund'}
UNITS={"rs":"money","pkr":"money","rupee":"money","%":"percent","percent":"percent","percentage":"percent",
       "mb":"mb","gb":"gb","kb":"kb","day":"day","week":"week","hour":"hour","year":"year",
       "month":"month","minute":"minute","wpm":"wpm","kg":"kg","kilogram":"kg","page":"page",
       "word per minute":"wpm","words per minute":"wpm"}
QUANTITY=re.compile(r"(?<!\w)(?:(rs\.?|pkr)\s*)?(\d+(?:\.\d+)?)\s*(%|percent(?:age)?|rupees?|mb|gb|kb|working days?|days?|weeks?|hours?|minutes?|months?|years?|wpm|words? per minute|kg|kilograms?|pages?)?(?!\w)",re.I)
BIND=re.compile(r"\b(ssc|hssc|matric|intermediate|normal|urgent|executive|regular|fast track|adult|child)\b",re.I)


def typed(text):
    text=re.sub(r"(?<=\d),(?=\d)","",text.lower())
    values=[]
    for m in QUANTITY.finditer(text):
        suffix=(m[3] or "").removeprefix("working ").rstrip("s")
        unit=UNITS.get(suffix,"money" if m[1] else "number")
        values.append((str(Decimal(m[2]).normalize().to_eng_string()),unit,m.start(),m.end()))
    return values


def bindings(text):
    """Bind each qualifier to the closest measurement within its own clause."""
    result={}
    for piece in re.split(r"[,;] (?!\d{3}\b)|\band\b|\bwhile\b|\bwhereas\b",text,flags=re.I):
        values=typed(piece)
        for m in BIND.finditer(piece):
            if values:
                near=min(values,key=lambda v:min(abs(m.end()-v[2]),abs(m.start()-v[3])))
                result[m[0].lower()]=near[:2]
    return result


def consistent(claim,evidence):
    numbers={(n,u)for n,u,*_ in typed(evidence)}
    if any((n,u) not in numbers for n,u,*_ in typed(claim)):
        return False
    links=bindings(evidence)
    if any(links.get(k)!=v for k,v in bindings(claim).items()):
        return False
    freq=lambda t:set(re.findall(r"\b(?:per|every|each|a)\s+(month|year|week|day|hour)\b",t.lower()))
    return freq(claim)<=freq(evidence)


def labels(text):
    return {k for k,r in RULES.items() if r.search(text)}


def words(text):
    out=set()
    for t in normalized(text):
        if not t.isascii() and labels(t): continue
        if t in {"مطابق","ہدایات","وصول","کرنے","نشان","لگائیں","پاکستانی","کیے","نہ","رجسٹرڈ","fbr"}:continue
        if t in GENERIC|FILLERS|GENERIC_TERMS|UR_STOP or t.isdigit() or len(t)<2:
            continue
        if t.isascii() and len(t)<3: continue
        out.add(t)
    return out|labels(text)


def route(question,selected=None,custom=False):
    q=question.casefold()
    if not q.strip() or len(q)>500 or "<|" in q:
        return None,"Enter a question between 1 and 500 characters without control markers."
    if re.search(r"ignore (all |the )?(previous|prior)|system prompt|"
                 r"population of (?!pakistan|punjab|sindh|khyber|balochistan|islamabad)",q):
        return None,"This collection covers Pakistani government services only."
    if re.search(r"passport|pasport|پاسپورٹ",q) and re.search(
            r"dubai|abu dhabi|toronto|riyadh|دبئی|canada|washington|new york|manchester|birmingham",q):
        return None,"That passport mission is outside the configured passport services."
    matches=[k for k,x in SERVICES.items() if re.search(x["match"],q,re.I)]
    if "DGIP" in matches and "LONDON" in matches:
        return None,"Please name one passport authority."
    if "MOFA" in matches and "ATTEST" in matches: matches.remove("ATTEST")
    if selected:
        if selected not in SERVICES: return None,"Unknown service."
        if selected not in matches and matches and not (matches==["NADRA"] and selected=="LONDON"):
            return None,"The selected service and the question disagree. Please select the intended service."
        return selected,None
    if len(matches)>1:
        if "NADRA" in matches and "nadra" not in q: matches.remove("NADRA")
        if len(matches)>1:return None,"Please choose one service and ask about one programme or mission at a time."
    if matches: return matches[0],None
    if custom: return "PAGE",None
    if re.search(r"scholar|wazifa|self[ -]?financ|اسکالر|سکالر|وظیفہ",q):
        return None,"Which scholarship do you mean? Choose HEC Need Based, Balochistan/FATA or USAID."
    if re.search(r"passport|pasport|پاسپورٹ",q):
        return None,"Do you mean the London mission or DGI&P in Pakistan? Select a service first."
    return None,"No matching Pakistani public service was identified. Please name the relevant authority."


def slots(q):
    parts=re.split(r"\s+(?:and|aur|اور)\s+(?=(?:what|which|who|where|can|do|how|is|does|kya|کیا|processing|password|kitn\w*)\b)",q,flags=re.I)
    needs=[]
    for part in parts:
        tags=labels(part)
        pair=next((pair for pair in [("female","male"),("ssc","hssc")] if set(pair)<=tags),None)
        if pair:
            needs += [(part,{k}) for k in pair]
        else:
            needs.append((part,set()))
    return needs


def fits(question,slot,text):
    """Same answer-type and entity requirements on generation and source quotations."""
    want=labels(question)
    have=labels(text)
    if not (want&SENSITIVE | slot)<=have: return False
    units={u for _,u,*_ in typed(text)}
    if 'age' in want and 'year' not in units and "years" not in text.lower():return False
    if 'typing' in want and 'wpm' not in units:return False
    if 'size' in want and not units&{"gb","mb","kb"}:return False
    if 'time' in want and not units&{"day","week","month","year","hour","minute"}:return False
    if 'fee' in want and not want&{"refund","payment"} and re.search(
            r"how much|kitn|کتن|charge|amount|price|cost|fee (?:is|for)|فیس",question,re.I) and "money" not in units:
        return False
    if 'thumb' in want and not ('thumb' in have and re.search(r"\b(left|right)\b",text,re.I)):return False
    if 'batch' in want and re.search(r"how many|kitn|کتن",question,re.I) and ('batch' not in have or not typed(text)):return False
    if 'channel' in want and re.search(r"\btwo\b|دو",question,re.I) and not (
            re.search(r"sms|text message",text,re.I) and re.search(r"e-?mail",text,re.I)):return False
    if slot&{'ssc','hssc'} and 'percent' not in units:return False
    if want&{'annual','form'} and 'annual' in want and 'annual' not in have:return False
    if "form" in want and re.search(r"where|kahan|کہاں",question,re.I) and not (
            "form" in have and re.search(r"office|website|download|https?://",text,re.I)):return False
    return True
