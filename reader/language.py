"""A compact second view for mixed-script search. No answer facts or service routing."""
from functools import lru_cache
import re
import unicodedata

from search import normalized, GENERIC
from intent import FILLERS, UR_STOP

# Retain core domain words even when the old overlap feature treats them as generic.
LANGUAGE = """
age|umar umr عمر عمرکی
experience|tajruba tajurba tajriba تجربہ تجربے
duration|dorania doraniya arsa دورانیہ عرصہ
money|amount raqam rakam paisa paisay rupay rupaye rupai rupaiya rupya rupees rupee rs روپے رقم
year|saal sal saalon annual yearly سال برس
minimum|least minimum
maximum|zyada maximum
supporting|sahayak supporting معاون
support|help assist madad مدد
contact|rabta raabta رابطے رابطہ
incorrect|wrong ghalat galat ghalti galti mistake غلط غلطی
select|selection selected chunna منتخب انتخاب
refund|refunded wapis wapas واپسی واپس
transfer|muntaqil منتقل منتقلی
required|chahiye zaruri zaroori ضروری درکار لازمی requirements
renewal|renew renewing tajdeed تجدید
thursday|thursdays جمعرات
wednesday|wednesdays بدھ
tuesday|tuesdays منگل
friday|fridays jumma jummah juma جمعہ جمعے
monday|mondays پیر
saturday|saturdays ہفتے ہفتہ
sunday|sundays اتوار
time|baje bajay waqt بجے وقت
close|closing closed band بند
collection|collect کلیکشن
appointment|appointments booking booked اپائنٹمنٹ اپوائنٹمنٹ بکنگ
without|bina baghair بغیر
lost|gumm gum gumshuda گم گمشدہ
where|kaha kahan kidhr kidhar کہاں
token|tokens ٹوکن
wait|intezar intizar انتظار awaiting
participating|participate participating شامل
list|fehrist فہرست
travel|travelling traveling safar safri سفری
allowance|allowances الاؤنس
identity|shanakhti shanakhti شناختی
digital|ڈیجیٹل
birth|paidaish پیدائش
different|differs differing alag mukhtalif مختلف
copy|photocopy copies photocopies nakal نقل کاپی
proof|saboot ثبوت
forged|fake jaali jali جعلی
cancel|cancelled canceled mansookh منسوخ
train|trains ٹرین ٹرینیں ٹرینوں
boarding|بورڈنگ
lodging|رہائش
tuition|ٹیوشن
district|ضلع ضلعی
quota|کوٹہ
"""
ALIAS={t:line.split("|")[0] for line in LANGUAGE.strip().splitlines()
       for t in line.split("|")[1].split()}
KEEP={"degree","attestation","passport","hec","london","university","application","document",
      "scholarship","about","need","based","phase","programme","balochistan","fata","where","contact"}
DROP=(set(GENERIC)|set(FILLERS)|set(UR_STOP)|set(
    "hain main agr paye kitnay kitni kitna kitne kia kese kaise karun krnay lene lagane karwane "
    "hote theek chale milay skti skta sktay hun kyun liye hay se kon konsi konse honge hoga "
    "aye baad pehlay mera pe yeh mera hua zaroor kia btao bta dein miltay liye wala banta "
    "hain tak kahaan hoti muje bhai meri mey kisko sawal nahi kabhi dega houn walay".split()))-KEEP


def clean_text(text):
    return unicodedata.normalize("NFKC",text).casefold().translate(str.maketrans("يك","یک"))


def stem(word):
    word=ALIAS.get(word,word)
    return word.removesuffix("s") if len(word)>4 and not word.endswith(("ss","us")) else word


@lru_cache(maxsize=4096)
def view(text):
    text=clean_text(text)
    text=re.sub(r"\b(?:book|schedule|make) (?:an? |the )?appointment\b","booking appointment",text)
    text=re.sub(r"ایم\s*آر\s*پی","mrp",text)
    text=re.sub(r"(?i)\b(?:kam (?:se|az) kam)\b|کم (?:از|سے) کم","minimum",text)
    text=re.sub(r"(?i)\b(?:zyada se zyada)\b|زیادہ سے زیادہ","maximum",text)
    terms=[]
    for raw in normalized(text):
        w=stem(raw)
        if w.isascii() and w.isalnum() and w not in DROP and len(w)>1 and w not in terms:
            terms.append(w)
    return tuple(terms)


# Select useful content for a second, English keyword view. Do not replace the user's query.
def alternate(q):
    if not re.search(r"[\u0600-\u06ff]|\b(?:ki|ka|ke|ky|kis|kya|hai|hay|hain|hn|hun|mein|mujhe|"
                     r"kitn\w*|chahiye|kahan|karna|se|milta|krna|nahi|kaun|kab|konsa)\b",q,re.I):
        return ""
    words=list(view(q))
    return " ".join(words) if len(words)>=2 else ""


def evidence_terms(q):
    domain=set("hec need based scholarship pakistan london passport attestation degree programme "
               "program application balochistan fata phase usaid university document required information service".split())
    return {w for w in view(q) if w not in domain and not w.isdigit()}
