"""Restore contiguous source structure and trim orphaned list markup.

No fabricated table labels or answer synthesis. Every final span carries its offsets
in the original passage, and generated answers cannot replace structured lists.
"""
import re

from official import DISCARD
from verification import BOUNDARY
from selection.meaning import extend_condition
from reader.request import understand

ROMAN=re.compile(r"(?:^|\s)(?:[ivx]{1,5})[.)]\s*$")
HEADER=re.compile(r"(?:Service|Category|Description|Day|Type|Office|Document|Item|Particulars)\s*\|[^.]{1,130}\s+\.",re.I)
CHECKLIST=re.compile(r"\b(?:required documents|documents required|supporting documents(?: required)?[:.]|"
                     r"the following documents[:.]|documents to (?:bring|provide|upload)[:.])",re.I)
END=re.compile(r"\s+(?=(?:Important|Note|Warning|Exceptions?|Procedure|Conditions?|Fee schedule|"
               r"First-time|Processing time|Step \d+|Please note)\b|(?:\d+\.\s+)?(?:How |When |Can |What |Where ))")
CONSEQUENCE=re.compile(r"^(?:Failing (?:this|that|to)|Otherwise[, ]|Failure to |Non-compliance|"
                       r"If not[, ]|In the absence of |Without (?:this|it|these)[, ])",re.I)


def checklist(full,position):
    """Do not cross a section heading or a window whose tail is an incomplete item."""
    for h in CHECKLIST.finditer(full):
        end=END.search(full,h.end())
        stop=end.start() if end else len(full)
        if h.start()<=position<stop:
            block=full[h.start():stop].strip()
            if (len(block.split())<=90 and block.endswith((".","!","۔",")"))
                    and (block.count(". ")>=1 or block.count(";")>=1)):
                return block
    return None


def table_context(full,position,statement):
    headers=list(HEADER.finditer(full,0,position))
    if not headers:
        return None
    # Include the intervening rows verbatim so the source remains directly searchable.
    start=headers[-1].start()
    text=full[start:position+len(statement)]
    if len(text.split())<=70 and "?" not in text:
        return text


def restore(part,passage,row):
    full=passage["text"]
    src=row["statement"]
    pos=full.find(src)
    spec=understand(part)
    assert pos>=0
    chosen=src
    why=""
    if spec.form=="checklist":
        block=checklist(full,pos)
        if block:
            chosen,why=block,"document list"
    if spec.kind=="clock" and "|" in src:
        block=table_context(full,pos,src)
        if block:
            chosen,why=block,"table with column headings"
    if not why:
        extended=extend_condition(passage,row)
        chosen=extended["statement"]
        if chosen!=src:
            why="adjacent qualification"
        tail=full[pos+len(chosen):].lstrip()
        if CONSEQUENCE.search(tail):
            following=BOUNDARY.split(tail,maxsplit=1)[0]
            if len(following.split())<=45 and following.endswith((".","!",")")):
                chosen+=" "+following
                why="consequence"
    trimmed=ROMAN.sub("",chosen).strip()
    # A numbered service heading can be followed by a parenthesized payment code.
    # Keep the complete, price-bearing sentence when it can stand alone.
    if not spec.method and not re.search(r"payment method|through|1[- ]?link|invoice|how (?:do|can).*pay",part,re.I):
        trimmed=re.sub(r"^[^?!.]{1,60}\.\s+\([^)]{1,32}\)\s+(?=The [^.!?]{0,50}fee is)", "",trimmed)
    if trimmed.startswith("If ") and "; For " in trimmed:
        from reader.language import evidence_terms
        first,other=trimmed.split("; For ",1)
        need=evidence_terms(part)
        if need.intersection(evidence_terms(first)) and not need.intersection(evidence_terms(other)):
            trimmed=first
    if trimmed!=chosen and len(trimmed.split())>=3 and trimmed in full:
        chosen=trimmed
        why=why or "removed list or heading fragment"
    if chosen not in full or DISCARD.search(chosen):
        chosen,why=src,""
    premise=row["premise"]
    if chosen!=src:
        premise=premise.replace(src,chosen,1) if src in premise else chosen
        if premise not in full:
            premise=chosen
    offset=full.index(chosen)
    return dict(row,statement=chosen,premise=premise,start=offset,end=offset+len(chosen),
                span_change=why,raw_statement=src,condition_added=why in {
                  "document list","table with column headings","adjacent qualification","consequence"})
