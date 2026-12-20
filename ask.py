"""Command-line interface to the same application as Streamlit."""
import argparse
import json
from reader.engine import PakDoc
from official import SERVICES


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--mode",choices=["Archive","Live"],default="Archive")
    parser.add_argument("--service",choices=list(SERVICES))
    parser.add_argument("--page",action="append",default=[])
    parser.add_argument("--refresh",action="store_true")
    parser.add_argument("--trace",action="store_true")
    parser.add_argument("--assisted",action="store_true",help="Try a Qwen draft before falling back to a source excerpt.")
    opts=parser.parse_args()
    result=PakDoc(use_generator=opts.assisted).ask(opts.question,opts.mode,opts.service,opts.page,opts.refresh)
    print(result["answer"])
    print(result["reason"])
    for c in result["released"] or result["conflicts"]:
        s=result["context"][c["label"]-1]
        print(f"[{c['label']}] {s['title']} | {s['access_date']} | {s['url']}")
    if opts.trace:print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__=="__main__":main()
