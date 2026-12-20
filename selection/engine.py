"""One evidence selector shared by Fast and Assisted answers in Archive and Live."""
import gc
import re
from threading import RLock

from assistant_core import archive, evidence, scoped_pages
from official import SERVICES, capture, windows
from reliability.answer import Reliable, MIN_RELEVANCE, grounded_checks, reranked_sources, find_spans
from reliability.policy import resolve_scope
from reliability.rerank import Scorer
from selection.meaning import clauses, context_query, disambiguate, extend_condition, fit, signals

# No global lowering of the selection threshold. Only the leading eligible candidate
# can be rescued, and only when the wider search also ranks its source highly.
BORDER = 1.5


def authority(q, mode, selected, custom):
    hint = disambiguate(q)
    # An incidental identity card or postal method need not identify the issuer.
    if mode=="Live" and re.search(r"لندن|london|landan",q,re.I) and re.search(
            r"pass?port|پاسپورٹ",q,re.I) and not selected:
        if not re.search(r"\bdgip\b|dgi&p|پاکستان میں|passport office pakistan",q,re.I):
            selected="LONDON"
    return resolve_scope(hint,mode,selected,custom)


def page_choices(q,service):
    """Keep the configured bound. Prior text can prioritize a URL, never answer a Live request."""
    urls=scoped_pages(q,service,())
    if len(SERVICES[service]["urls"])<=len(urls):
        return urls
    from assistant_core import bm25
    known=[p for p in archive() if p["url"] in SERVICES[service]["urls"]]
    if known:
        from search import normalized
        query=" ".join(normalized(q))
        ranking=bm25(query,known)
        for i in ranking.argsort()[::-1][:2]:
            if ranking[i]>0 and known[i]["url"] not in urls:
                urls.insert(0,known[i]["url"])
    if known and set(normalized(q)) & {"postal","delivery","collection"}:
        relevant=next((p["url"] for p in known if re.search("collect|deliver",p["title"],re.I)),None)
        if relevant:
            urls=[relevant]+[u for u in urls if u!=relevant]
    return urls[:4]


def evaluate_spans(part, sources, passage_scores, candidates):
    """Contrast the requested relation with the source and expose all decisions."""
    by_id={x["pid"]:i for i,x in enumerate(p for p in passage_scores if p["in_scope"])}
    scores={x["pid"]:x["relevance"] for x in passage_scores}
    output=[]
    for original in candidates:
        p=sources[original["label"]-1]
        c=extend_condition(p,original)
        c=dict(c)
        # Preserve the original neural score and capped term bonus in the record.
        base=c["neural"]+c["bonus"]
        cues=signals(part,c["premise"])
        extra=set(cues)-set(c["shared"])
        bonus=min(1.5,.75*len(extra),max(0,3.-c["bonus"]))
        issue=fit(part,c["statement"],c["premise"])
        c.update(base_relevance=base,relevance=base+bonus,language_cues=cues,language_bonus=bonus,
                 passage_rank=by_id[c["pid"]]+1,passage_score=scores[c["pid"]],
                 value_issue=issue,problems=[issue] if issue else [],secondary=False)
        output.append(c)
    output.sort(key=lambda c:-c["relevance"])
    eligible=[c for c in output if not c["problems"]]
    if eligible:
        top=eligible[0]
        other=next((x for x in eligible[1:] if x["statement"]!=top["statement"]),None)
        gap=top["relevance"]-other["relevance"] if other else None
        anchors=(set(top["shared"]) | set(top["language_cues"]))-{"fee","time","year","month","day","payment"}
        top["distinct_margin"]=gap
        # Corroboration must come from both the source and the local answer.
        # A gap to the next distinct statement can help even with little Latin text.
        corroborated=(len(anchors)>=2 or (gap is not None and gap>=1.5 and top["passage_score"]>=1.5))
        top["secondary"]=bool(BORDER<=top["relevance"]<MIN_RELEVANCE and
                              top["passage_rank"]<=2 and top["passage_score"]>0 and corroborated)
    for c in output:
        if c["relevance"]<MIN_RELEVANCE and not c["secondary"]:
            c["problems"].append("weak question relevance")
    return output


def verify(checker,part,source,draft):
    checks=grounded_checks(checker,part,source,draft)
    for row in checks:
        claim=row["claim"]
        problem=fit(part,claim,claim)
        if problem and problem not in row["problems"]:
            row["problems"].append(problem)
        if source.get("condition_added"):
            row["problems"].append("preserve the source condition")
    return checks


def constrained():
    """Keep only the active model family resident on low-memory laptops."""
    try:
        import psutil
        return psutil.virtual_memory().available < 5*1024**3
    except ImportError:
        return True


class PakDoc(Reliable):
    scope_for=staticmethod(authority)
    accepted_claims=staticmethod(verify)

    def __init__(self,use_generator=False):
        super().__init__()
        self.use_generator=use_generator
        self.lock=RLock()

    def ask(self,*args,assisted=None,**kwargs):
        # A single Streamlit resource can serve both styles without loading E5 twice.
        with self.lock:
            previous=self.use_generator
            if assisted is not None:
                self.use_generator=assisted
            try:
                return super().ask(*args,**kwargs)
            finally:
                self.use_generator=previous

    def draft(self,q,context):
        # Search scores and content-keyed vectors survive releasing the ONNX handles.
        if constrained():
            self.encoder=self.scorer=self.check=None
            gc.collect()
        try:
            return super().draft(q,context)
        except Exception as exc:
            if not isinstance(exc,MemoryError) and not re.search(
                    "bad allocation|out of memory|failed to allocate|bad_alloc",str(exc),re.I):
                raise
            return "", "memory_fallback"
        finally:
            if constrained():
                self.generator=None
                gc.collect()

    def load_live(self,q,service,mode,custom,refresh):
        if custom:
            return evidence(q,service,mode,custom,refresh)
        pages,errors=capture(page_choices(q,service),refresh)
        passages=[p for page in pages for p in windows(page,service)]
        return passages,[{k:v for k,v in p.items() if k!="parts"}for p in pages],errors

    def search_evidence(self,query,ranked,service):
        if self.scorer is None:
            self.scorer=Scorer()
        for part in clauses(query):
            focused=context_query(query,part)
            sources,ordering=reranked_sources(self.scorer,focused,ranked,service)
            rows=find_spans(self.scorer,focused,sources)
            for row in rows:
                if focused!=part:
                    row["ranking_query"]=focused
            yield part,sources,ordering,evaluate_spans(part,sources,ordering,rows)
