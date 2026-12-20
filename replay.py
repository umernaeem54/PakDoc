"""Rerun Archive/Fast on the 72 question forms. A match checks reproducibility only."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evaluation"


def fingerprint(result):
    cites = [(entry["pid"], entry.get("start"), entry.get("end"), entry["statement"])
             for entry in result["released"]]
    return result["status"], result["answer"], cites


def replay(arm, output):
    if arm == "current":
        from reader.engine import PakDoc
    else:
        from selection.release import PakDoc
    model = PakDoc(use_generator=False)
    questions = json.loads((EVIDENCE / "questions.json").read_text(encoding="utf8"))
    saved = [json.loads(line) for line in (EVIDENCE / (arm + ".jsonl")).read_text(encoding="utf8").splitlines()]
    inputs = [(x["id"], language, text) for x in questions for language, text in x["questions"].items()]
    if [(r["id"], r["language"], r["input"]) for r in saved] != inputs:
        raise ValueError("Question order differs from the saved run")
    differences = []
    with output.open("x", encoding="utf8") as out:
        for n, ((qid, language, question), record) in enumerate(zip(inputs, saved), 1):
            answer = model.ask(question, mode="Archive")
            matched = fingerprint(answer) == fingerprint(record["result"])
            if not matched:
                differences.append((qid, language))
            out.write(json.dumps(dict(id=qid, language=language, input=question, result=answer,
                                      matched=matched), ensure_ascii=False) + "\n")
            out.flush()
            print(n, qid, language, answer["status"], "match" if matched else "changed", flush=True)
    print("Changes:", differences)
    return bool(differences)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("current", "prior"))
    parser.add_argument("output", type=Path, help="New JSONL file. Existing files are protected.")
    args = parser.parse_args()
    raise SystemExit(replay(args.arm, args.output))
