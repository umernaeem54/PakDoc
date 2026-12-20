"""Run with python launch.py. The application never reads test questions or model outputs."""
import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "local_packages"))
import streamlit as st
from reader.engine import PakDoc
from official import SERVICES
from urllib.parse import urlsplit

st.set_page_config(page_title="PakDoc · Public service documents", page_icon="📖", layout="centered")
st.markdown("""<style>
[data-testid="stAppViewContainer"]{background:#f6f8f7;color:#172e33}
[data-testid="stHeader"]{background:transparent}
[data-testid="stToolbar"],#MainMenu,footer{display:none}
[data-testid="stMainBlockContainer"]{max-width:960px;padding:2.7rem 2.8rem 4rem}
[data-testid="stVerticalBlock"]{gap:.8rem}
.mast{display:flex;align-items:center;justify-content:space-between;padding-bottom:1.15rem;border-bottom:1px solid #cbdad6}
.brand{display:flex;align-items:center;gap:10px;font-weight:730;letter-spacing:-.9px;font-size:25px;color:#113e39}
.mark{width:34px;height:36px;background:#096858;display:inline-grid;place-content:center;color:white;border-radius:9px;font:italic 700 27px Georgia}
.status{font-size:13px;color:#3e655e;display:flex;align-items:center;gap:8px}
.dot{border-radius:50%;width:8px;height:8px;background:#218473}
.hero{padding:1.4rem 0 .3rem}
.hero h1{font:normal clamp(34px,4.8vw,49px)/1.1 Georgia,serif;color:#123f38;letter-spacing:-1.6px;padding:0;margin:0 0 12px}
.hero p{font-size:16px;line-height:1.55;color:#455f60;margin:0;max-width:720px}
[data-testid="stForm"]{padding:18px 20px 12px;background:white;border:1px solid #b6cfca;border-radius:17px;box-shadow:0 7px 21px #173c3509}
[data-testid="stTextArea"] textarea{font-size:17px;line-height:1.5;background:#fff;color:#133639}
[data-testid="stTextArea"] [data-baseweb="textarea"]{border-radius:10px;border:1px solid #dae4e1}
div[data-testid="stFormSubmitButton"] button{background:#096858;color:white;border:1px solid #096858;border-radius:10px;font-weight:650;padding:.54rem 1.1rem}
div[data-testid="stFormSubmitButton"] button:hover{background:#074e41}
div[data-testid="stButton"] button{min-height:86px;background:#fff;border:1px solid #cfded9;border-radius:12px;justify-content:flex-start;text-align:left;padding:13px 16px;color:#184c43}
div[data-testid="stButton"] button:hover{border-color:#096858;box-shadow:0 2px 10px #175b4e0c}
div[data-testid="stButton"] button *{white-space:normal!important;overflow:visible!important;text-overflow:clip!important;-webkit-line-clamp:unset!important;word-break:normal!important}
div[data-testid="stButton"] button p{font-size:15px;text-align:left;line-height:1.55}
div[data-testid="stButton"] button{min-height:115px}
div[data-testid="stButton"] [data-testid="stIconMaterial"]{color:#0b7160}
.label{font-size:13px;letter-spacing:.04em;font-weight:650;margin:14px 0 2px;color:#375e56}
.answer{background:#e6f3ee;border-left:4px solid #137962;padding:21px 24px;border-radius:4px 13px 13px 4px;margin-top:.6rem}
.answer h2{font-size:14px;font-weight:650;color:#12604e;padding:0 0 9px}
.answer p{font:20px/1.5 Georgia,serif;color:#193d36;margin:.2em 0;overflow-wrap:anywhere}
.answer a{font:600 15px system-ui;color:#006655}
.declined{background:#fbf3e2;border-color:#b27d2c}
.declined h2{color:#895e1c}
.Note{font-size:13px;color:#56716c;line-height:1.6;margin-top:10px}
[data-testid="stExpander"]{background:#fff;border-radius:12px}
@media(max-width:680px){[data-testid="stMainBlockContainer"]{padding:1.65rem 1rem 3rem}.hero{padding:1.4rem 0 .5rem}.hero h1{font-size:35px}.status{font-size:12px}
div[data-testid="stButton"] button{min-height:48px}.answer p{font-size:18px}}
.stamp{font-size:12px;color:#41655e;margin-top:6px}
[data-testid="stMetricValue"]{font-size:22px}
[data-testid="stRadio"] label{font-weight:600}
[data-testid="stExpander"] summary{color:#164f43}
[data-testid="stForm"] label{color:#164f43}
.resultLink{font-weight:600;color:#156253;text-decoration:none;font-size:15px}
.proof{background:#edf6f1;padding:14px 17px;line-height:1.65;color:#183c35;margin:7px 0;border-radius:8px}
.proof mark{background:#ffedaf;color:#163d36}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_system():
    return PakDoc()


def example(text):
    st.session_state.update(question=text, pending=True, service="Automatic", links="")


def escaped(value):
    return html.escape(str(value),quote=True)


def source_link(item,label):
    host=urlsplit(item["url"]).hostname
    return (f'<a class="resultLink" target="_blank" rel="noopener noreferrer" '
            f'href="{escaped(item["url"])}">[{label}] {escaped(host)} ↗</a>')


def early_reading(container,hits):
    with container.container(border=True):
        st.markdown('<div class="label">Source preview · checking answer</div>',unsafe_allow_html=True)
        st.caption("This is related text from the search. It may address a different detail.")
        for part,item,statement in hits:
            if len(hits)>1:
                st.text(part)
            st.markdown('<div class="proof">'+escaped(statement)+'</div>',unsafe_allow_html=True)
            st.link_button(item["topic"]+" · "+item["pid"],item["url"])


def render(result):
    sources=result["context"]
    if result["released"]:
        body=[]
        for c in result["released"]:
            p=sources[c["label"]-1]
            body.append(f'<p>{escaped(c["claim"])} {source_link(p,c["label"])}</p>')
        title={"excerpt":"Source excerpt","generated":"Cited answer"}.get(result["route"],"Answer and source excerpt")
        if result["status"]=="partial":
            title="Partial answer"
        st.markdown(f'<section class="answer"><h2>{title}</h2>{"".join(body)}</section>',unsafe_allow_html=True)
    else:
        title={"conflict":"Sources disagree","unavailable":"Source unavailable",
               "clarify":"One detail needed"}.get(result["status"],"Insufficient evidence")
        st.markdown(f'<section class="answer declined"><h2>{title}</h2><p>{escaped(result["reason"])}</p></section>',
                    unsafe_allow_html=True)
    if result["finish"]=="memory_fallback":
        st.info("There was too little memory to draft an answer. This result uses the Fast source check.")
    if result["status"]=="partial":
        st.warning(result["reason"])
    if result["errors"]:
        st.warning(f'{len(result["errors"])} page(s) could not be checked. Coverage is limited to readable sources.')
    if result["pages"]:
        status=", ".join(sorted({p["status"] for p in result["pages"]}))
        st.caption(f'{len(result["pages"])} official page(s) · {status} · See source checks below for times.')
    if result["released"] or result["conflicts"]:
        st.markdown('<div class="label">Supporting evidence</div>',unsafe_allow_html=True)
    for c in result["released"] or result["conflicts"]:
        item=sources[c["label"]-1]
        sentence=escaped(c["statement"])
        premise=escaped(c["premise"]).replace(sentence,"<mark>"+sentence+"</mark>",1)
        with st.container(border=True):
            st.markdown(source_link(item,c["label"])+" · "+escaped(item["title"]),unsafe_allow_html=True)
            st.caption(item["topic"])
            st.markdown('<div class="proof">'+premise+'</div>',unsafe_allow_html=True)
            label="Checked" if result["mode"]=="Live" else "Archived"
            st.caption(f'{label} {item["access_date"]} · {item["pid"]} · Version {item["version"][:16]}')
    if not result["released"] and result["slots"] and not result["conflicts"]:
        with st.expander("Closest sources · for reference only",expanded=False):
            st.caption("A related passage can mention the topic without answering your question.")
            seen=set()
            for part in result["slots"]:
                for pid in part["read"][:2]:
                    if pid in seen:
                        continue
                    seen.add(pid)
                    source=next((p for p in sources if p["pid"]==pid),None)
                    if source:
                        st.link_button(source["topic"]+" · "+pid,source["url"])
                        hit=next((c for c in part["candidates"] if c["pid"]==pid),None)
                        body=escaped(source["text"])
                        if hit:
                            span=escaped(hit["statement"])
                            body=body.replace(span,"<mark>"+span+"</mark>",1)
                        st.markdown('<div class="proof">'+body+'</div>',unsafe_allow_html=True)
    if result["mode"]=="Live" and (result["pages"] or result["errors"]):
        with st.expander("Official source checks", expanded=bool(result["errors"] and not result["pages"])):
            for item in result["pages"]:
                st.link_button(item["title"][:100],item["resolved"])
                st.caption(f'{item["status"]} · checked {item["checked"]} · last modified {item["modified"] or "not provided"}')
                st.text("Text SHA-256  "+item["version"]+"\nHTML SHA-256  "+item["raw_sha256"])
            for err in result["errors"]:
                st.text(f'{err["url"]}\n{err["error"]}')
    with st.expander("How PakDoc reached this decision", icon=":material/manage_search:"):
        st.write(result["reason"])
        st.caption(f'{result["mode"]} · {result["answer_style"].title()} · {result["scope"] or "Automatic"} · Seconds include any model startup')
        if "first_evidence" in result["seconds"]:
            st.caption(f'Source preview ready in {result["seconds"]["first_evidence"]:.2f} s. Retrieval includes reranking.')
        cols=st.columns(5)
        for col,key in zip(cols,("evidence","retrieval","generation","verification","total")):
            col.metric(key.capitalize(),f'{result["seconds"][key]:.2f}')
        for part in result["slots"]:
            st.text(part["part"])
            req=part.get("request",{})
            attr=" ".join(x for x in ({"min":"minimum","max":"maximum"}.get(req.get("bound")),
                                      req.get("kind"),req.get("form") if req.get("form")!="fact" else "",
                                      req.get("method")) if x)
            if attr:
                st.caption("Requested detail · "+attr)
            if part.get("alternate"):
                st.caption("Additional search terms · "+part["alternate"])
            st.caption(f'{len(part["ranking"])} passages rescored · {part["matches"]} eligible spans · {part["decision"]}')
            for row in part["candidates"][:3]:
                st.text(row["statement"])
                why=", ".join(row["problems"]) or "eligible"
                if row.get("secondary"):
                    why+=" · borderline match corroborated by passage rank and local evidence"
                if row.get("span_change"):
                    why+=" · "+row["span_change"]
                if row.get("gloss_used"):
                    why+=" · rescored using additional search terms"
                st.caption(f'[{row["label"]}] · question relevance {row["relevance"]:.2f} · {why}')
        st.markdown("**Retrieved passages**")
        if result["prompt_labels"]:
            st.caption("Draft sources "+", ".join(str(x) for x in result["prompt_labels"])+
                       ". Additional sources come from the wider evidence search.")
        for i,p in enumerate(sources,1):
            st.markdown(source_link(p,i),unsafe_allow_html=True)
            st.caption(f'{p["pid"]} · E5 {p["similarity"]:.3f} · combined rank score {p["rank_score"]:.3f}')
            st.text(p["text"])
        st.markdown("**Draft and verification**")
        if result["finish"]=="extractive":
            st.write("Fast uses the wording of the source. The system checked question relevance and the requested detail. No text was generated and no entailment model ran.")
        elif result["finish"]=="memory_fallback":
            st.write("Qwen could not finish in available memory. Only source excerpts were considered.")
        elif result["finish"]=="skipped":
            st.write("The decision preceded generation. No NLI scores were computed.")
        else:
            st.text(result["draft"] or "Empty draft")
            st.caption(f'Strict prompt · {result["finish"]} · source numbers assigned after generation')
        for c in result["checks"]:
            st.text(c["claim"])
            decision=", ".join(c["problems"]) or ("selected" if c in result["released"] else "unused")
            score=("verbatim source text" if c["entailment"] is None else
                   f'entailment {c["entailment"]:.3f} · contradiction {c["contradiction"]:.3f}')
            st.caption(f'{c["route"].capitalize()} · [{c["label"]}] · {score} · relevance {c["relevance"]:.2f} · {decision}')
        st.caption("Relevance is a ranking score. Entailment measures textual support. Neither establishes that a policy is current.")
        st.download_button("Download evidence record",data=json.dumps(result,ensure_ascii=False,indent=2),
                           file_name="PakDoc_"+result["mode"]+"_"+result["answer_style"]+".json",mime="application/json",
                           on_click="ignore",icon=":material/download:")
        st.caption("The local JSON export includes your question, the draft, retrieved passages, links, decisions and timing.")


st.markdown("""<div class="mast"><div class="brand"><span class="mark">P</span>PakDoc</div>
<div class="status"><span class="dot"></span>Local search · Pakistan</div></div>
<div class="hero"><h1>Ask about a public service</h1>
<p>Find an answer in Pakistani government documents. Ask in English, اردو or Roman Urdu.
Answers and quoted evidence appear in English.</p></div>""",unsafe_allow_html=True)

source_col,style_col=st.columns(2)
mode=source_col.radio("Evidence source",["Archive","Live"],horizontal=True,key="mode")
style=style_col.radio("Answer style",["Fast","Assisted"],horizontal=True,key="answer_style",
    help="Fast quotes the source. Assisted also asks Qwen to draft an answer and checks its claims. Both search the same evidence.")
assisted=style=="Assisted"
if assisted:
    st.caption("Qwen drafts locally. When the draft fails verification, PakDoc can show a relevant source excerpt. This takes longer.")
else:
    st.caption("Fast shows the source’s own words with a link to the passage. Choose Assisted to try a verified paraphrase.")
live=mode=="Live"
if live:
    st.caption("Checks official pages on demand. Recent copies are reused for 15 minutes. Questions stay on this computer.")
else:
    st.caption("Fixed collection · 29 indexed pages · 162 passages · 22 November 2026 · No web requests")
services=["Automatic"]+[s for s in SERVICES if live or s in ("ATTEST","NBS","BF3","USAID","LONDON")]
if st.session_state.get("service") not in services: st.session_state["service"]="Automatic"
with st.form("lookup"):
    selected=st.selectbox("Service",services,format_func=lambda key: SERVICES[key]["title"] if key in SERVICES else "Detect from my question",key="service")
    question=st.text_area("Your question",placeholder="What would you like to check?",height=90,max_chars=500,key="question")
    custom=[]
    refresh=False
    if live:
        with st.expander("Check specific government pages or refresh"):
            links=st.text_area("Optional official links, one per line",key="links",height=75,
                help="Up to two public HTTPS pages under .gov.pk or phclondon.org. No sign-in pages or personal details.")
            custom=[x.strip() for x in links.splitlines() if x.strip()]
            refresh=st.checkbox("Refresh from the publisher now",value=False)
    send=st.form_submit_button("Find answer",icon=":material/search:",type="primary")
pending=st.session_state.pop("pending",False)
if send or pending:
    st.session_state.pop("result",None)
    status=st.empty()
    preview=st.empty()
    try:
        with st.spinner("Searching and checking the evidence…",show_time=True):
            st.session_state["result"]=get_system().ask(question,mode,None if selected=="Automatic" else selected,
                                                       custom,refresh,progress=status.caption,
                                                       assisted=assisted,preview=(lambda hits:early_reading(preview,hits)) if assisted else None)
    except ValueError as exc:
        st.warning(str(exc))
    except (FileNotFoundError,StopIteration):
        st.error("Model files are missing. Run python prepare_models.py in the project directory.")
    finally:
        status.empty()
        preview.empty()
result=st.session_state.get("result",{})
if result.get("mode")==mode and result.get("answer_style")==style.lower():
    render(st.session_state["result"])
st.markdown('<div class="label">Try a question</div>',unsafe_allow_html=True)
examples=[
    ("What is the NTN for an individual registered with FBR?" if live else "How much does HEC charge to attest one document?",":material/description:"),
    ("سیلف فنانس پر داخلے کے بعد کیا میں ایچ ای سی نیڈ بیسڈ اسکالرشپ کے لیے اہل ہوں؟",":material/school:"),
    ("Balochistan FATA Phase III ke har batch mein kitni scholarships milti hain?",":material/search:")]
for col,(text,icon) in zip(st.columns(3),examples):
    col.button(text,icon=icon,on_click=example,args=(text,),width="stretch")
st.markdown('<div class="Note">Verify important rules with the issuing authority. Some schemes are historical. '
            'The archive covers selected HEC programmes and London passport services. Never enter personal identification numbers.</div>',
            unsafe_allow_html=True)
