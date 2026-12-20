"""Domain-aware lexical expansion, combined with multilingual E5 and BM25."""
from collections import Counter
from functools import lru_cache
import math
import re
import numpy as np
from pakdoc import Retrieval, tokens

# Domain vocabulary from document headings, UI terms and common query spellings.
# Each row maps surface forms to an English retrieval term, never to an answer.
VOCAB = """
hec|ایچ ای سی
london|لندن landan londan
passport|پاسپورٹ pasport پاسپورٹس mrp passports
child|children minors minor بچہ بچے بچوں بچی bache bacha bachay bachon bachchey bachon bchay bchy bachy kid kids
parent|parents والدین walidain waliden
father|والد abbu
mother|والدہ
separated|الگ علیحدہ divorced separation
custody|حضانَت تحویل custody
attestation|attest attested attesting tasdeeq tasdiq تصدیق اٹیسٹیشن اٹیسٹ
degree|degrees ڈگری ڈگریوں
document|documents کاغذات دستاویز دستاویزات kaaghaz kaghaz documentations
photocopy|photocopies copies فوٹوکاپی فوٹوکاپیوں نقول
original|اصل asli asal originals
transcript|transcripts ٹرانسکرپٹ
foreign|غیرملکی بیرون mulki overseas
equivalence|equivalent ایکویویلنس مساوات
scholarship|scholarships سکالرشپ اسکالرشپ وظیفہ وظیفے skolarship
need|نیڈ needbased
based|بیسڈ
balochistan|بلوچستان balochistan baluchistan blochistan
fata|فاٹا
phase|فیز
usaid|یوایس‌ایڈ یوایسایڈ
flood|floods flooding سیلاب selab selaab sailaab sailab
damage|نقصان nuqsan nuksan
proof|ثبوت saboot suboot
application|applications apply applying درخواست درخواستیں اپلائی
appointment|appointments booking book اپائنٹمنٹ بکنگ وقت
counter|کاؤنٹر kaunter
collection|collect collecting collected وصولی لینا lena
validity|valid validities میعاد معیاد مدت muddat miyad miaad
year|years yearly سال سالانہ saal sal saalana
month|months monthly مہینے ماہ ماہانہ mahinay maheene mahana maah
deadline|تاریخ آخری
day|days دن din
hour|hours گھنٹے اوقات ghantay
phone|فون mobile موبائل cellphone
recording|recordings record ویڈیو ریکارڈنگ
fingerprint|fingerprints فنگرپرنٹس انگلیوں
photo|photos photograph photographs تصویر تصاویر tasveer tasvir
lost|loss گم gum
delivery|ڈلیوری ترسیل
postal|post ڈاک daak dak
tracking|track ٹریکنگ
email|ایمیل
certificate|certificates سرٹیفکیٹ
identity|identification شناخت شناختی
cnic|شناختی‌کارڈ
card|cards کارڈ
fee|fees فیس
amount|رقم raqam rupees روپے
payment|pay paid paying ادائیگی adaigi adaegi
refund|refundable refunded واپسی wapas wapsi واپس ریفنڈ
transfer|transferable transferred ٹرانسفر منتقل منتقلی muntaqil
allowance|الاؤنس
stipend|stipends وظیفہ سٹائپنڈ
living|رہائش گزارہ
book|books کتابوں کتابیں kitabon
hostel|ہاسٹل
tuition|ٹیوشن
university|universities یونیورسٹی جامعہ جامعات
college|colleges کالج کالجوں
affiliated|الحاق منسلک ilhaq
admission|داخلہ داخلے dakhla daakhla admissions
finance|فنانس financial
self|سیلف
merit|میرٹ
eligible|eligibility اہلیت اہل ahl ehliat
test|tests ٹیسٹ امتحان imtehan
score|scores marks نمبر نمبرز
percentage|percent فیصد feesad
batch|بیچ batches
distribution|distributed تقسیم taqseem
result|results رزلٹ نتیجہ نتائج natija nateejay
awaiting|awaited انتظار intezar intizar
intermediate|انٹرمیڈیٹ inter
enrolled|enrollment enrollment داخل
category|کیٹیگری
sign|signed signature دستخط dastakhat
thumb|انگوٹھا انگوٹھے angutha angootha
paper|کاغذ پیپر
bond|بانڈ
guarantee|guaranteed ضمانت گارنٹی pakka pakki
edit|change changes corrected correct correction تبدیل تبدیلی tabdeel badal
submit|submitted submission submitting جمع jama
after|بعد baad bad
format|فارمیٹ
size|سائز
file|files فائل
committee|کمیٹی
contact|رابطہ rabta
locked|lock لاک بند
account|اکاؤنٹ
password|پاسورڈ
support|مدد madad
directory|ڈائریکٹری
name|نام naam
head|سربراہ chairs chaired headed sarbarah
review|reviewed reviews reviewing جانچنے
fee|پیسے paisay paise
announce|announcements announcement announces جاری
date|تاریخیں dates tareekhein
desk|ڈیسک
page|صفحے صفحہ safhay safha pages
fine|جرمانہ jurmana
limit|حد
bus|بس
route|روٹ
laptop|لیپ ٹاپ
insurance|انشورنس
late|دیر
tie|tied برابر barabar
priority|ترجیح tarjeeh
home|گھر
password|پاس‌ورڈ
internet|انٹرنیٹ
video|ویڈیو
data|ڈیٹا
order|حکم
income|آمدنی
semester|semester semesters سمسٹر
ticket|ٹکٹ
training|تربیت
rate|شرح
annual|سالانہ
assist|help مدد
office|دفتر
information|معلومات
required|require requires requirement ضروری لازمی zaroori lazmi
"""
ALIASES = {}
for line in VOCAB.strip().splitlines():
    english, forms = line.split("|")
    for variant in forms.split():
        ALIASES[variant] = english
ALIASES.update({"book": "book", "وظیفہ": "scholarship", "scholars": "scholarship",
                "payments": "payment", "dues": "fee", "cost": "fee", "charge": "fee",
                "charges": "fee", "costs": "fee", "documents": "document", "attending": "accompany", "attend": "accompany",
                "come": "accompany", "accompanying": "accompany", "accompanies": "accompany",
                "counter": "counter", "minimum": "least", "amounts": "amount",
                "reapply": "apply", "aid": "assistance", "endorse": "endorsed",
                "flooded": "flood", "notifications": "notified", "notify": "notified",
                "taleemi": "academic", "universities": "university", "school": "school"})
# Keep common service labels out of the fact-specific part of a question.
GENERIC = set("""a an and are am as at be been by can could did do does for from get has have how i if in into
is it me my of on or our s should that the their this to under was what when where which who whose why will
with would you your there much many long must may allowed please give tell about any need based hec pakistan
pakistani uk london high commission balochistan fata erstwhile scholarship usaid phase iii 3 passport
degree attestation program programme service services scheme undergraduate application required applicant
applicants about requesting using used use want us have kya kia kyaa ky key ka ki ke ko kay kis kon kaun
konsa konsi kitna kitni kitne kitnay hota hoti hain hai ha hen hy he h hain kia main mein mey k se say liye
liye lye par pe aur ya aik ek mujhe meri mera ham mai kar kr karna karni karnay ho sakta sakti skta skti
mil milta milti chahiye chaiye chahye wale wala wali bhi ye yeh hy hoga iss uss kya mujhay kon sa si
more than through about each every take get give put bring find called provide obtain possible already
mere meray mera apne apni apna uske uski hona honi hona jaana kitni se mere mujhy
sa kiya hotay karte karta krta karti krti karwanay karna lenay jana mangwanay sabiq zyada lagana hain
kaise konsay kahan kidhar kese liay lain btao konsey hain chahta hai agar honay tak sath saath laazmi
person selected regarding information specifically relevant rules rule asks system under has issued following
also other without all needs new per after receive say ask know need please show policy applicable""".split())

def normalized(query):
    query = re.sub(r"ایچ\s*ای\s*سی", "hec", query, flags=re.I)
    query = re.sub(r"یو\s*ایس\s*ایڈ", "usaid", query, flags=re.I)
    query = re.sub(r"پاس\s+پورٹ", "passport", query)
    query = re.sub(r"ای\s+میل", "email", query)
    query = re.sub(r"پی\s*ایچ\s*ڈی", "phd", query)
    query = re.sub(r"ضرورت پر مبنی", "need based", query)
    query = re.sub(r"(?i)کم از کم|\bkam\s+(?:az|se)\s+kam\b", "minimum", query)
    query = re.sub(r"(?i)\b(?:aana|ana|aaye|aayen|aana|saath aana)\b", "attend", query)
    query = re.sub(r"(?i)\bph\.?d\.?\b", "phd", query)
    query = re.sub(r"(?i)\b(?:h\.?e\.?c\.?)\b", "hec", query)
    query = re.sub(r"(?i)\b(?:needbased|need-based)\b", "need based", query)
    return [ALIASES.get(word, word) for word in tokens(query)]


def scope(query):
    words = set(normalized(query))
    if words & {"passport", "london", "nicop"}:
        return "LONDON"
    if words & {"fata", "balochistan", "bf3"}:
        return "BF3"
    if words & {"usaid", "flood", "mdcat"}:
        return "USAID"
    if {"need", "based"} <= words or "needbased" in tokens(query):
        return "NBS"
    if words & {"attestation", "attest", "transcript", "equivalence"}:
        return "ATTEST"
    return None


@lru_cache(maxsize=1024)
def concepts(text):
    return frozenset(w for w in normalized(text) if w.isascii() and (len(w) > 2 or w.isdecimal()) and w not in GENERIC)


def compatible(p, service, focus):
    if service and not p["doc_id"].startswith(service + "-"):
        return False
    # An umbrella scholarship has separate notices for different awards.
    if "flood" in focus and "flood" not in concepts(p["title"] + " " + p["text"]):
        return False
    return True


class Search:
    def __init__(self, passages):
        self.passages = passages
        self.base = Retrieval(passages)
        self.bodies = [concepts(p["text"]) for p in passages]
        df = Counter(w for body in self.bodies for w in body)
        self.weights = {w: math.log((1 + len(passages)) / (1 + count)) + 1 for w, count in df.items()}

    def coverage(self, focus, body):
        total = sum(self.weights.get(w, 4) for w in sorted(focus))
        hit = sum(self.weights.get(w, 4) for w in sorted(focus & body))
        return hit / total if total else 0.0

    def rank(self, query):
        ranks = self.base.rank(query)
        focus = concepts(query)
        service = scope(query)
        scores = np.zeros(len(self.passages))
        for method, weight in [("E5", 1.0), ("BM25", 0.35)]:
            for n, idx in enumerate(ranks[method][:30]):
                scores[idx] += weight / (n + 4)
        for idx, (p, body) in enumerate(zip(self.passages, self.bodies)):
            scores[idx] += 0.65 * self.coverage(focus, body)
            if not compatible(p, service, focus):
                scores[idx] -= 2
        ranks["Scoped"] = [int(i) for i in np.argsort(-scores, kind="stable") if scores[i] >= 0]
        return ranks
