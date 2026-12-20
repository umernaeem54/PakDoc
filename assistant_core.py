"""One answering path. Only the evidence provider depends on the selected mode."""
from collections import Counter
from functools import lru_cache
import math
import re
import threading
from time import perf_counter
from urllib.parse import urlsplit

import numpy as np
from corpus import build, clean
from official import SERVICES, capture, windows, public_url, DISCARD
from intent import words, slots, labels, typed, fits, route, consistent, SENSITIVE
from pakdoc import REFUSAL, Encoder, Generator, tokens
from prompts import generate
from verification import EvidenceCheck, facts, negation_conflict, parse_claims

# One relevance threshold for all stages and both answer routes.
MIN_COVERAGE = 0.46
MAX_CONTEXT = 5


def scoped_pages(question, service, custom):
    if custom:
        urls=[public_url(link) for link in custom]
        if not 1<=len(urls)<=2: raise ValueError("Choose one or two official pages.")
        if service!="PAGE":
            hosts={urlsplit(s).hostname.removeprefix("www.") for s in SERVICES[service]["urls"]}
            if any(urlsplit(u).hostname.removeprefix("www.") not in hosts for u in urls):
                raise ValueError("The page is from a different authority. Match the page and selected service.")
        return list(dict.fromkeys(urls))
    links=SERVICES[service]["urls"]
    hints=words(question)|set(tokens(question))
    def priority(link):
        path=urlsplit(link).path.lower()
        boost=2*len(hints & set(tokens(path)))
        if "faq" in path or "freqently" in path: boost+=2
        if "degree-attested" in path or "degree-attestation" in path: boost+=3
        if "collection" in path and hints & {"uncollected","thumb","collect","collection"}: boost+=4
        if "child" in path and hints & {"child","parent","endorse"}:boost+=4
        if "eligib" in path and hints&{"eligible","self","eligibility","application"}:boost+=3
        if "financial" in path and hints&{"stipend","cover","amount","allowance"}:boost+=4
        return boost
    return sorted(links,key=priority,reverse=True)[:4]


def evidence(q, service, mode, custom, refresh):
    if mode=="Archive":
        if custom: raise ValueError("Official page links are available in Live mode.")
        rows=[x for x in archive() if x["doc_id"].startswith(service+"-")]
        return rows,[],[]
    if mode!="Live": raise ValueError("Unknown evidence mode.")
    pages,errors=capture(scoped_pages(q,service,custom),refresh)
    passages=[p for page in pages for p in windows(page,service)]
    return passages,[{k:v for k,v in page.items() if k!="parts"} for page in pages],errors


@lru_cache(maxsize=1)
def archive():
    return build()[1]


def coverage(need,body):
    # Preserve unknown script terms. Give them a smaller weight than mapped terms.
    weight=lambda w: 1.6 if w in SENSITIVE else (1.0 if w.isascii() else 0.45)
    total=sum(weight(w) for w in sorted(need))
    return sum(weight(w) for w in sorted(need & body))/total if total else 0.0


def bm25(query, passages):
    tokens_by_doc=[Counter(tokens(p["text"])) for p in passages]
    lengths=np.array([sum(x.values()) for x in tokens_by_doc])
    scores=np.zeros(len(passages))
    for term in sorted(set(tokens(query))|words(query)):
        tf=np.array([c.get(term,0) for c in tokens_by_doc])
        freq=(tf>0).sum()
        if freq:
            idf=math.log(1+(len(passages)-freq+.5)/(freq+.5))
            scores+=idf*2.2*tf/(tf+1.2*(.25+.75*lengths/max(lengths.mean(),1)))
    return scores


def conflict(left,right):
    """Conservative check of competing single values and near-identical polarity reversals."""
    a,b=left["statement"],right["statement"]
    if left["url"]==right["url"]: return False
    va={(n,u) for n,u,*_ in typed(a)}
    vb={(n,u) for n,u,*_ in typed(b)}
    if len(va)==len(vb)==1 and va!=vb and next(iter(va))[1]==next(iter(vb))[1]:
        return True
    wa,wb=words(a),words(b)
    return bool(wa&wb) and len(wa&wb)/len(wa|wb)>=.5 and negation_conflict(a,b)


def equal_scope(text,service):
    if service in {"NBS","BF3","USAID"}:
        return all(k==service or not re.search(SERVICES[k]["match"],text,re.I)
                   for k in ("NBS","BF3","USAID"))
    return True


def quantities_request(q):
    return bool(re.search(r"how (?:many|much)|کتن[یےا]|kitn[ayie]+|percentage|percent|فیصد",q,re.I))


def applicable(part,entity,statement,need):
    if not fits(part,entity,statement):return False
    if quantities_request(part) and not re.search(
            r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|both|free)\b",statement,re.I):
        return False
    if labels(part)&{"female","male","thumb"} and not labels(statement)&{"male","female","thumb"}:return False
    if "individual" in need and "individual" not in labels(statement):return False
    if "company" in need and "company" not in labels(statement):return False
    if re.search(r"\b(?:which two|both|what two)\b",part,re.I) and not entity and not re.search(
            r"\band\b|\bboth\b|,|;",statement,re.I):return False
    return True


def refuse(r, reason, status="insufficient"):
    r.update(status=status,reason=reason,released=[],answer=REFUSAL,route="refusal")
    return r


class Assistant:
    def __init__(self):
        self.encoder=None
        self.generator=None
        self.check=None
        self.lock=threading.Lock()
        self.vectors={}

    def embed(self,texts):
        if self.encoder is None:self.encoder=Encoder("e5")
        missing=list(dict.fromkeys(t for t in texts if t not in self.vectors))
        if missing:
            if len(self.vectors)+len(missing)>3500:
                self.vectors={k:v for k,v in self.vectors.items() if k in texts}
            vectors=self.encoder.embeddings(missing)
            self.vectors.update(zip(missing,vectors))
        return np.stack([self.vectors[t] for t in texts])

    def rank(self,q,items):
        # Content-keyed embeddings are reused after a refresh if the text stayed identical.
        lexical=bm25(q,items)
        need=words(q)
        overlap=np.array([coverage(need,words(p["text"])) for p in items])
        order=np.argsort(-(overlap*3+lexical/(1+lexical)),kind="stable")[:64]
        texts=["passage: "+items[i]["title"]+" "+items[i]["text"] for i in order]
        matrix=self.embed(texts)
        qvec=self.encoder.embeddings(["query: "+q])[0]
        semantic=matrix@qvec
        scores=.65*overlap[order]
        for channel,weight in [(semantic,1.),(lexical[order],.35)]:
            for n,i in enumerate(np.argsort(-channel,kind="stable")[:30]):
                if channel[i]>0:scores[i]+=weight/(4+n)
        ranked=[dict(items[order[j]],similarity=float(semantic[j]),rank_score=float(scores[j]))
                for j in np.argsort(-scores,kind="stable")]
        # Keep one result for every fetched page, including a low-ranked competing source.
        chosen=ranked[:MAX_CONTEXT]
        for source in dict.fromkeys(p["url"] for p in items):
            if not any(p["url"]==source for p in chosen):
                candidates=[p for p in ranked if p["url"]==source]
                if candidates:
                    chosen.append(candidates[0])
                else:
                    extra=next(items[i] for i in np.argsort(-overlap) if items[i]["url"]==source)
                    sim=self.embed(["passage: "+extra["title"]+" "+extra["text"]])[0]@qvec
                    chosen.append(dict(extra,similarity=float(sim),rank_score=0.))
        return chosen,qvec

    def candidates(self,q,service,context,qvec):
        found={}
        for label,p in enumerate(context,1):
            for text,premise in facts(p):
                if DISCARD.search(premise) or not equal_scope(premise,service):continue
                found.setdefault((p["url"],text),dict(label=label,pid=p["pid"],url=p["url"],
                                  statement=text,premise=premise))
        items=list(found.values())
        if not items:return []
        texts=["passage: "+c["premise"] for c in items]
        for c,sim in zip(items,self.embed(texts)@qvec):
            c["semantic"]=float(sim)
        return items

    def choices(self,part,entity,candidates):
        need=words(part)
        if entity:
            need=(need-{"male","female","ssc","hssc"})|entity
        results=[]
        for c in candidates:
            statement=c["statement"]
            if not applicable(part,entity,statement,need):continue
            premise=words(c["premise"])
            relevance=coverage(need,premise)
            if relevance<MIN_COVERAGE or not any(t.isascii() for t in need&premise): continue
            score=(.46*relevance+.40*c["semantic"]+.14*coverage(need,words(statement)))
            results.append(dict(c,relevance=relevance,score=score))
        return sorted(results,key=lambda c:-c["score"])

    def ask(self,question,mode="Live",selected=None,custom=(),refresh=False,progress=None):
        with self.lock:
            q=clean(question)
            mark=progress or (lambda message:None)
            t0=perf_counter()
            times=dict(evidence=0.,retrieval=0.,generation=0.,verification=0.)
            service,err=route(q,selected,bool(custom))
            result=dict(query=q,mode=mode,scope=service,context=[],pages=[],errors=[],checks=[],
                        draft="",finish="skipped",seconds=times,conflicts=[],slots=[],style="strict")
            def done(row):
                times["total"]=perf_counter()-t0
                return row
            if err:
                status="clarify" if "choose" in err.lower() or "select" in err.lower() else "insufficient"
                return done(refuse(result,err,status))
            mark("Checking official pages" if mode=="Live" else "Checking archived evidence")
            items,pages,errors=evidence(q,service,mode,custom,refresh)
            result.update(pages=pages,errors=errors)
            times["evidence"]=perf_counter()-t0
            if not items:
                return done(refuse(result,"No readable source was available. Try Archive or another official page."
                                   if errors else "This service is outside the selected collection.","unavailable"))
            mark("Ranking passages and matching the requested details")
            t=perf_counter()
            context,qvec=self.rank(q,items)
            result["context"]=context
            candidates=self.candidates(q,service,context,qvec)
            needs=slots(q)
            groups=[self.choices(part,entity,candidates) for part,entity in needs]
            result["slots"]=[dict(part=part,entity=sorted(entity),terms=sorted(words(part)),matches=len(g))
                             for (part,entity),g in zip(needs,groups)]
            times["retrieval"]=perf_counter()-t
            if not all(groups):
                return done(refuse(result,"The available text does not establish every requested fact or unit. "
                                   "Try asking about one detail and naming its programme."))
            for g in groups:
                for rival in g[1:]:
                    if rival["score"]>=g[0]["score"]-.12 and conflict(g[0],rival):
                        result["conflicts"]=[g[0],rival]
                        return done(refuse(result,"Official passages give different values or conditions. "
                                           "Check the source dates and eligibility rules below.","conflict"))
            mark("Drafting locally with Qwen")
            t=perf_counter()
            if self.generator is None:self.generator=Generator()
            # Limit the prompt to evidence that passed the shared question check.
            excerpts=list(dict.fromkeys(c["label"] for g in groups for c in g[:2]))
            prompt=[]
            for label in excerpts:
                relevant=list(dict.fromkeys(c["premise"] for g in groups for c in g[:2] if c["label"]==label))
                prompt.append({"topic":context[label-1]["topic"],"text":" ".join(relevant)})
            draft,finish=generate(self.generator,q,prompt,"strict",128)
            result.update(draft=draft,finish=finish,prompt_labels=excerpts)
            times["generation"]=perf_counter()-t
            mark("Verifying claims and assigning source links")
            t=perf_counter()
            if self.check is None:self.check=EvidenceCheck(None)
            claims=[text for text,refs in parse_claims(draft)[:5] if not DISCARD.search(text)]
            selected_claims=[]
            for (part,entity),g in zip(needs,groups):
                eligible=[]
                pairs=[(c,claim)for claim in claims for c in g[:3] if applicable(part,entity,claim,words(part))]
                scores=self.check.score([(c["premise"],claim) for c,claim in pairs])
                for (c,claim),score in zip(pairs,scores):
                    problems=[]
                    if score["entailment"]<.80 or score["contradiction"]>=.15:problems.append("NLI")
                    if not consistent(claim,c["statement"]):problems.append("quantity or entity")
                    if negation_conflict(claim,c["statement"]):problems.append("polarity")
                    if not equal_scope(claim,service) or claim.endswith("?"):problems.append("scope")
                    if not (words(claim)&words(part) or typed(claim)):problems.append("relevance")
                    entry=dict(c,**score,problems=problems,claim=claim,route="generated")
                    result["checks"].append(entry)
                    if not problems: eligible.append(entry)
                if eligible:
                    choice=max(eligible,key=lambda c:c["score"]+.2*c["entailment"])
                else:
                    # Source identity is exact. Self-entailment is not used as a confidence signal.
                    c=g[0]
                    choice=dict(c,claim=c["statement"],problems=[],route="excerpt",
                                entailment=None,contradiction=None)
                    result["checks"].append(choice)
                if not any(x["claim"]==choice["claim"] for x in selected_claims):selected_claims.append(choice)
            times["verification"]=perf_counter()-t
            result.update(released=selected_claims,status="supported",
                          route=" + ".join(sorted({c["route"] for c in selected_claims})),
                          answer=" ".join(f"{c['claim']} [{c['label']}]"for c in selected_claims),
                          reason="Every detected part has an attributed statement in the retrieved evidence.")
            return done(result)
