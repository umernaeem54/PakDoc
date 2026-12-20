"""Shared engine for the public UI and CLI. Fast uses verbatim, offset-checked quotes."""

from collections import Counter
from math import log
from assistant_core import bm25
from reliability.answer import MIN_RELEVANCE, reranked_sources, find_spans
from reliability.rerank import Scorer
from selection.engine import PakDoc as Base, BORDER
from selection.meaning import clauses, context_query, signals
from selection.release import claims
from reader.language import alternate, evidence_terms, view
from reader.reader import restore
from reader.request import check, understand


def second_view(part):
    """Keep the words of the request, emphasize its relation in a fallback query."""
    spec=understand(part)
    gloss=alternate(part)
    relation={"contact":"contact support", "booking":"appointment required",
              "location":"where to wait", "checklist":"required documents"}.get(spec.form)
    if spec.form=="booking" and "appointment" in spec.concepts:
        return "is an appointment required " + " ".join(
            w for w in spec.concepts if w not in {"appointment","required","renewal","need"})
    if relation:
        base=gloss or " ".join(spec.concepts)
        return " ".join(dict.fromkeys((relation+" "+base).split()))
    return gloss


def reader_pool(scorer,part,ranked,service,gloss):
    """Combine hybrid, passage, lexical and normalized concept retrieval."""
    sources,order=reranked_sources(scorer,part,ranked,service)
    allowed=[p for p in ranked if not service or p["doc_id"].startswith(service+"-")]
    extra=allowed[:1]
    if gloss and allowed:
        lexical=bm25(gloss,allowed)
        extra.extend(allowed[i] for i in sorted(range(len(allowed)),key=lambda i:(-lexical[i],allowed[i]["pid"]))[:2]
                     if lexical[i]>0)
        # Raw BM25 can miss derivational variants (e.g. refund vs refunded).
        # One additional reader slot rewards several query concepts together.
        focus=evidence_terms(part)
        if len(focus)>=2:
            overlap=[focus.intersection(view(p["text"])) for p in allowed]
            df=Counter(word for words in overlap for word in words)
            def weight(i):
                return (sum(log((len(allowed)+1)/df[w]) for w in sorted(overlap[i])), -i)
            hit=max(range(len(allowed)),key=weight)
            if len(overlap[hit])>=2:
                extra.append(allowed[hit])
    seen={p["pid"] for p in sources}
    for p in extra:
        if p["pid"] not in seen:
            sources.append(p)
            seen.add(p["pid"])
    added=[p for p in sources if p["pid"] not in {r["pid"] for r in order}]
    if added:
        results=scorer.scores(part,[p["topic"]+". "+p["text"] for p in added])
        order.extend(dict(pid=p["pid"],relevance=v,in_scope=True,extra=True)
                     for p,v in zip(added,results))
        order.sort(key=lambda r:(-r["relevance"],r["pid"]))
    return sources,order


def corroborated(candidate):
    """An isolated generic keyword cannot override a very weak original match."""
    original = candidate["base_relevance"] + candidate["language_bonus"]
    cues = set(candidate["matching_terms"]) | set(candidate["shared"])
    return original >= BORDER or len(cues) >= 2 or candidate["request"]["form"] != "fact"


def score_rows(part,sources,order,rows,scorer,gloss):
    spec=understand(part)
    scope=[x for x in order if x["in_scope"]]
    passage={x["pid"]:(i,x["relevance"]) for i,x in enumerate(scope,1)}
    output=[]
    focus=evidence_terms(part)
    for row in rows:
        p=sources[row["label"]-1]
        c=restore(part,p,row)
        statement=c["statement"]
        issue=check(part,statement,c["premise"])
        cues=signals(part,c["premise"])
        added=min(1.5,.75*len(set(cues)-set(c["shared"])),max(0,3.-c["bonus"]))
        score=c["neural"]+c["bonus"]+added
        rank,logit=passage[c["pid"]]
        overlap=sorted(focus.intersection(view(c["premise"])))
        c.update(base_relevance=c["neural"]+c["bonus"],relevance=score,language_bonus=added,
                 passage_rank=rank,passage_score=logit,language_cues=cues,secondary=False,
                 value_issue=issue,problems=[issue] if issue else [],request=spec.trace(),
                 matching_terms=overlap,gloss_score=None,gloss_used=False)
        output.append(c)

    # A second language view never reverses a failed type or relation check. Only
    # rerank when the first view has no strong viable match. Keep the originals.
    viable=[c for c in output if not c["problems"]]
    if gloss and viable and max(c["relevance"] for c in viable)<MIN_RELEVANCE+1:
        pool=[c for c in viable if c["matching_terms"] and
              (len(c["matching_terms"])>=2 or len(focus)<=2 or
               spec.form!="fact" or spec.kind or c["passage_rank"]<=2)]
        texts=[sources[c["label"]-1]["topic"]+". "+c["premise"] for c in pool]
        for c,score in zip(pool,scorer.scores(gloss,texts)):
            c["gloss_score"]=score
            other=score+c["bonus"]+c["language_bonus"]
            if other>c["relevance"]:
                if corroborated(c):
                    c.update(relevance=other,gloss_used=True)
                else:
                    c["gloss_blocked"]="insufficient corroboration for alternate wording"

    # Stable passage identity and source offset break genuine score ties.
    output.sort(key=lambda c:(-c["relevance"],c["pid"],c["start"]))
    eligible=[c for c in output if not c["problems"]]
    if eligible:
        top=eligible[0]
        runner=next((c for c in eligible if c["statement"]!=top["statement"]),None)
        gap=top["relevance"]-runner["relevance"] if runner else None
        anchors=(set(top["shared"])|set(top["language_cues"]))-{"fee","time","year","month","day","payment"}
        supported=(len(anchors)>=2 or (gap is not None and gap>=1.5 and top["passage_score"]>=1.5))
        top.update(distinct_margin=gap,secondary=bool(BORDER<=top["relevance"]<MIN_RELEVANCE
            and top["passage_rank"]<=2 and top["passage_score"]>0 and supported))
    for c in output:
        if c["relevance"]<MIN_RELEVANCE and not c["secondary"]:
            c["problems"].append("weak question relevance")
    return output


def verified_claims(checker,part,source,draft):
    checks=claims(checker,part,source,draft)
    for c in checks:
        issue=check(part,c["claim"],c["claim"])
        if issue and issue not in c["problems"]:
            c["problems"].append(issue)
        if understand(part).form=="checklist":
            c["problems"].append("retain the source list")
    return checks


def explain(part):
    spec=understand(part)
    bound={"min":"minimum ","max":"maximum "}.get(spec.bound,"")
    if spec.method:
        return "whether the specified payment method is accepted"
    if spec.form=="route list":
        return "the names of services operating on the requested route"
    if spec.form=="booking":
        return "the requested booking requirement"
    if spec.kind in {"age","experience","validity","duration"}:
        return "the "+bound+dict(age="applicant age",experience="work experience requirement",
                   validity="validity period",duration="duration")[spec.kind]
    return "this detail"


class PakDoc(Base):
    accepted_claims=staticmethod(verified_claims)

    def draft(self,q,context):
        # Load Qwen only for Assisted requests.
        from reader.low_memory import low_memory_draft
        return low_memory_draft(self,q,context)

    def search_evidence(self,query,ranked,service):
        if self.scorer is None:
            self.scorer=Scorer()
        for part in clauses(query):
            focused=context_query(query,part)
            gloss=second_view(part)
            sources,order=reader_pool(self.scorer,focused,ranked,service,gloss)
            rows=find_spans(self.scorer,focused,sources)
            for row in rows:
                if focused!=part:
                    row["ranking_query"]=focused
            yield part,sources,order,score_rows(part,sources,order,rows,self.scorer,gloss)

    def decide(self,r,evidence_sets):
        r=super().decide(r,evidence_sets)
        for slot in r["slots"]:
            slot.update(request=understand(slot["part"]).trace(),alternate=second_view(slot["part"]))
        for c in r["released"]:
            source=r["context"][c["label"]-1]
            assert c["pid"]==source["pid"]
            if c["route"]=="excerpt":
                assert source["text"][c["start"]:c["end"]]==c["statement"]
                assert c["claim"] in source["text"]
        if r["status"]=="insufficient" and len(r["slots"])==1:
            r["reason"]="I couldn’t verify "+explain(r["query"])+" in the available sources. The closest passages are shown for reference."
        return r
