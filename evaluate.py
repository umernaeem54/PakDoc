"""Reconstruct the paper's paired tables and verify links to archived text, offline."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
E = ROOT / "evaluation"
LANGUAGES = ("English", "Urdu", "Roman Urdu")
KINDS = ("answerable", "absent", "mixed")
ARMS = ("prior", "current")


def read_csv(name):
    with (E / name).open(encoding="utf8", newline="") as file:
        return list(csv.DictReader(file))


def read_json(file):
    return json.loads(file.read_text(encoding="utf8"))


def validate():
    if not __debug__:
        raise RuntimeError("Run without the -O flag so data checks are active.")
    passages = {p["pid"]: p for p in read_json(ROOT / "data/passages.json")}
    assert len(passages) == 162 and len({p["doc_id"] for p in passages.values()}) == 29
    questions = {q["id"]: q for q in read_json(E / "questions.json")}
    assert Counter(q["kind"] for q in questions.values()) == dict(answerable=12, absent=8, mixed=4)
    rows = read_csv("decisions.csv")
    index = {(r["arm"], r["id"], r["language"]): r for r in rows}
    assert len(index) == len(rows) == 144
    for arm in ARMS:
        traced = set()
        with (E / (arm + ".jsonl")).open(encoding="utf8") as handle:
            for line in handle:
                record = json.loads(line)
                key = (arm, record["id"], record["language"])
                assert key not in traced
                traced.add(key)
                q, d, r = questions[key[1]], index[key], record["result"]
                assert r["mode"] == "Archive" and r["answer_style"] == "fast"
                assert q["questions"][key[2]] == d["question"] == record["input"] == r["query"]
                assert d["kind"] == q["kind"] and d["expected"] == q["expected"]
                assert r["status"] == d["status"] and r["answer"] == d["answer"]
                assert abs(float(d["total_s"]) - r["seconds"]["total"]) < .000001
                success = d["verdict"] == ("refused" if d["kind"] == "absent" else "correct")
                assert success == bool(int(d["success"])) == (d["stage"] == "none")
                if d["kind"] == "absent":
                    assert success == (not r["released"])
                elif d["kind"] == "mixed" and success:
                    assert r["released"] and r["unresolved"] and r["status"] == "partial"
                if q["ids"]:
                    found = any(set(slot["read"]).intersection(q["ids"]) for slot in r["slots"])
                    assert int(found) == int(d["read_reference"])
                for c in r["released"]:
                    p = passages[c["pid"]]
                    s = r["context"][c["label"] - 1]
                    assert (s["pid"], s["text"], s["url"]) == (p["pid"], p["text"], p["url"])
                    assert c["claim"] in p["text"] and c["route"] == "excerpt"
                    if arm == "current":
                        assert p["text"][c["start"]:c["end"]] == c["statement"]
            assert len(traced) == 72
    return rows


def paired(rows):
    pairs = defaultdict(dict)
    for d in rows:
        key = d["kind"], d["id"], d["language"]
        assert d["arm"] not in pairs[key]
        pairs[key][d["arm"]] = int(d["success"])
    table = []
    for kind in KINDS:
        items = {k: (v["prior"], v["current"]) for k, v in pairs.items() if k[0] == kind}
        family = defaultdict(list)
        for (_, qid, lang), pair in items.items():
            family[qid].append(pair)
        assert all(len(group) == 3 for group in family.values())
        table.append(dict(kind=kind, forms=len(items),
                          prior=sum(a for a, b in items.values()), current=sum(b for a, b in items.values()),
                          gain=sum(b > a for a, b in items.values()), loss=sum(a > b for a, b in items.values()),
                          families=len(family), prior_all=sum(all(a for a, b in g) for g in family.values()),
                          current_all=sum(all(b for a, b in g) for g in family.values())))
    return table


def languages(rows):
    for lang in LANGUAGES:
        out = dict(language=lang)
        for kind in KINDS:
            group = [r for r in rows if r["kind"] == kind and r["language"] == lang and r["arm"] == "current"]
            out[kind] = f"{sum(int(d['success']) for d in group)}/{len(group)}"
        yield out


def diagnostics(rows, arm):
    sample = [d for d in rows if d["arm"] == arm]
    pos = [d for d in sample if d["kind"] == "answerable"]
    return dict(arm=arm, reference_read=sum(int(d["read_reference"]) for d in pos),
                answerable_outcomes=dict(Counter(d["verdict"] for d in pos)),
                answerable_errors=dict(Counter(d["stage"] for d in pos if d["success"] == "0")),
                median_seconds=round(median(float(d["total_s"]) for d in sample), 3))


if __name__ == "__main__":
    rows = validate()
    print("Checked both readers on 72 wordings of 24 questions. Labels are AI-assisted.")
    for title, table in [("Main comparison", paired(rows)), ("Current by language", languages(rows)),
                         ("Diagnostics", [diagnostics(rows, a) for a in ARMS]),
                         ("Development only", paired(read_csv("development.csv")))]:
        print("\n" + title)
        for item in table:
            print("   ".join(f"{k}={v}" for k, v in item.items()))
