"""One supported-answer pipeline. The initial draft is shared with the ungated RAG control."""
import re
from time import perf_counter

from assistant_core import Assistant, archive, conflict, evidence, refuse, equal_scope
from corpus import clean
from intent import consistent, words
from official import DISCARD
from pakdoc import Generator
from prompts import generate
from reliability.policy import parts, resolve_scope, value_problem
from reliability.rank import rank, K
from reliability.rerank import Scorer
from reliability.scoring import score_span
from reliability.spans import candidates
from verification import EvidenceCheck, negation_conflict, parse_claims

POOL = 32
READ = 4
MIN_RELEVANCE = 3.0  # cross-encoder logit plus a bounded term bonus
ENTAILMENT = .80
CONTRADICTION = .15
LIMIT = 128


def reranked_sources(scorer, part, ranked, service):
    pool = ranked[:POOL]
    scores = scorer.scores(part, [p["topic"]+". "+p["text"] for p in pool])
    positions = sorted(range(len(pool)), key=lambda j: -scores[j])
    # Service can disambiguate an attributed answer. It cannot prevent retrieval or drafting.
    ordering = [dict(pid=pool[i]["pid"], relevance=scores[i], in_scope=not service or
                     pool[i]["doc_id"].startswith(service+"-")) for i in positions]
    selected = [pool[i] for i,x in zip(positions,ordering) if x["in_scope"]][:READ]
    return selected, ordering


def find_spans(scorer, part, passages):
    rows = candidates(passages)
    texts = [passages[c["label"]-1]["topic"]+". "+c["premise"] for c in rows]
    for c, score in zip(rows, scorer.scores(part, texts)):
        c.update(score_span(part,c,score))
        c["problems"] = []
        if c["relevance"] < MIN_RELEVANCE:
            c["problems"].append("weak question relevance")
        problem = c["value_issue"]
        if problem:
            c["problems"].append(problem)
    return sorted(rows, key=lambda c: -c["relevance"])


def grounded_checks(checker, part, source, draft):
    """Check the best answering source, not whichever passage endorses an unrelated draft."""
    claims = [(text,refs) for text,refs in parse_claims(draft) if not DISCARD.search(text)
              and not text.endswith("?") and not re.search(
                  r"insufficient evidence|(?:not|no) (?:stated|specified|provided|mention|information)",text,re.I)][:4]
    scores = checker.score([(source["premise"],claim) for claim,_ in claims])
    checks = []
    for (claim, refs), score in zip(claims, scores):
        problems = []
        if score["entailment"] < ENTAILMENT or score["contradiction"] >= CONTRADICTION:
            problems.append("NLI")
        if not equal_scope(claim,source["pid"].split("-")[0]):
            problems.append("programme mismatch")
        if not consistent(claim,source["statement"]):
            problems.append("quantity or entity")
        if negation_conflict(claim,source["statement"]):
            problems.append("polarity")
        if value_problem(part, claim):
            problems.append("missing requested value or attribute")
        checks.append(dict(source, **score, problems=problems, claim=claim, supplied=refs, route="generated"))
    return checks


def opposing(a,b):
    # Do not turn two different fees, or two different FAQ topics, into a false conflict.
    x,y = words(a["premise"]),words(b["premise"])
    return conflict(a,b) and bool(x | y) and len(x & y) >= .5*len(x | y)


def add_source(context, source):
    if not any(p["pid"] == source["pid"] for p in context):
        context.append(source)
    return next(i for i,p in enumerate(context,1) if p["pid"] == source["pid"])


class Reliable(Assistant):
    """Reuse the local encoder cache, model handles and request lock of the frozen system."""
    scorer = None
    use_generator = True
    scope_for = staticmethod(resolve_scope)
    def load_live(self,*args):
        return evidence(*args)

    accepted_claims = staticmethod(grounded_checks)

    def draft(self, q, context):
        if self.generator is None:
            self.generator = Generator()
        return generate(self.generator, q, context, "strict", LIMIT)

    def search_evidence(self, query, ranked, service):
        if self.scorer is None:
            self.scorer = Scorer()
        for part in parts(query):
            sources, ranking = reranked_sources(self.scorer, part, ranked, service)
            rows = find_spans(self.scorer, part, sources)
            yield part, sources, ranking, rows

    def decide(self, r, evidence_sets):
        released, missing = [], []
        context = r["context"]
        for part, sources, ranking, rows in evidence_sets:
            labels = [add_source(context, p) for p in sources]
            for c in rows:
                c["label"] = labels[c["label"]-1]
            usable = [c for c in rows if not c["problems"]]
            slot = dict(part=part, ranking=ranking, read=[p["pid"] for p in sources],
                        candidates=rows, matches=len(usable), decision="unsupported")
            r["slots"].append(slot)
            if not usable:
                missing.append(part)
                continue
            best = usable[0]
            rival = next((c for c in usable[1:] if opposing(best,c)), None)
            if rival:
                r["conflicts"] = [best,rival]
                slot["decision"] = "conflict"
                return refuse(r,"These sources disagree. Check the issuing authority and applicable dates.","conflict")
            checks = []
            if self.use_generator and r["draft"]:
                if self.check is None:
                    self.check = EvidenceCheck(None)
                checks = self.accepted_claims(self.check, part, best, r["draft"])
            r["checks"].extend(checks)
            good = [c for c in checks if not c["problems"]]
            # Keep exceptions attached to a multi-sentence rule. Never use self-NLI for a quote.
            if good and len(best["statement"].split(". ")) == 1:
                picked = max(good, key=lambda c:c["entailment"])
            else:
                # A bare yes or no answers the publisher's FAQ, which can use the opposite polarity.
                quote = best["statement"]
                if "?" in best["premise"] and re.match(r"^(yes|no)\.[ ]",quote,re.I):
                    quote = best["premise"]
                picked = dict(best, claim=quote, route="excerpt",
                              entailment=None,contradiction=None)
                r["checks"].append(picked)
            slot.update(decision=picked["route"], pid=picked["pid"])
            if all(old["claim"]!=picked["claim"] for old in released):
                released.append(picked)
        r["unresolved"] = missing
        if not released:
            return refuse(r,"I couldn't verify the requested detail. The closest passages are available below.")
        reason = ("Only part of the question is supported. I couldn't verify “"+" | ".join(missing)+"”"
                  if missing else "Each displayed statement is linked to the supporting text. Check any conditions in the source.")
        r.update(status="partial" if missing else "supported",reason=reason,
                 released=released, route=" + ".join(sorted({c["route"] for c in released})),
                 answer=" ".join(f"{c['claim']} [{c['label']}]" for c in released))
        return r

    def ask(self,question,mode="Archive",selected=None,custom=(),refresh=False,progress=None,preview=None):
        with self.lock:
            q = clean(question)
            mark = progress or (lambda text: None)
            t0 = perf_counter()
            times = dict(evidence=0., retrieval=0., generation=0., verification=0.)
            service, error = self.scope_for(q,mode,selected,custom)
            r = dict(query=q, mode=mode, scope=service, context=[], pages=[], errors=[], checks=[],
                     draft="", finish="skipped", seconds=times, conflicts=[], slots=[], style="strict",
                     unresolved=[], prompt_labels=[])
            r["answer_style"]="assisted" if self.use_generator else "fast"
            def done(row):
                times["total"] = perf_counter()-t0
                return row
            if error:
                state = "clarify" if re.search("choose|select|which scholarship",error,re.I) else "insufficient"
                return done(refuse(r,error,state))
            if mode=="Archive":
                mark("Reading the frozen archive")
                items = archive()
                if selected:
                    items = [p for p in items if p["doc_id"].startswith(selected+"-")]
            else:
                mark("Checking official pages")
                items,r["pages"],r["errors"] = self.load_live(q,service,mode,custom,refresh)
            times["evidence"] = perf_counter()-t0
            if not items:
                return done(refuse(r,"No readable source was available. Try another official page.","unavailable"))
            mark("Ranking passages with E5 and BM25")
            t = perf_counter()
            ranked,_ = rank(self,q,items,selected)
            r.update(context=ranked[:K],prompt_labels=list(range(1, min(K,len(ranked))+1)),
                     ranking=[p["pid"] for p in ranked])
            mark("Checking a wider set of sources")
            evidence_sets = list(self.search_evidence(q,ranked,service))
            times["retrieval"] = perf_counter()-t
            if preview:
                # These are search results, not verified claims. No Qwen prompt change.
                hits = [(part, sources[rows[0]["label"]-1], rows[0]["statement"])
                        for part, sources, _, rows in evidence_sets if rows]
                if hits:
                    times["first_evidence"] = perf_counter()-t0
                    preview(hits)
            if self.use_generator:
                mark("Drafting locally with Qwen")
                t = perf_counter()
                r["draft"],r["finish"] = self.draft(q,r["context"])
                times["generation"] = perf_counter()-t
                mark("Verifying the draft against the selected evidence")
            else:
                r.update(finish="extractive",style="extractive",prompt_labels=[])
                mark("Checking source relevance and exact attribution")
            t = perf_counter()
            result = self.decide(r,evidence_sets)
            times["verification"] = perf_counter()-t
            return done(result)
