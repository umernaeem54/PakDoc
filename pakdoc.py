"""Local CPU inference for PakDoc's checkpoint experiment."""
from collections import Counter
from pathlib import Path
import json
import re
import sys
from time import perf_counter
import unicodedata

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from tokenizers import Tokenizer

from corpus import ROOT, clean

sys.path.insert(0, str(ROOT / "local_packages"))
import onnxruntime as ort

import os
MODELS = Path(os.environ.get("PAKDOC_MODELS", ROOT / "models"))
REFUSAL = "INSUFFICIENT EVIDENCE"
CITE = re.compile(r"\[(?:P|S|Source\s*)?(\d+)\]", re.I)


def session(path, threads=4):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def tokens(text):
    text = unicodedata.normalize("NFKC", text).casefold().translate(str.maketrans("يك", "یک"))
    return re.findall(r"[^\W_]+", text, flags=re.UNICODE)


class Encoder:
    def __init__(self, name):
        directory = MODELS / name
        self.model = session(next((directory / "onnx").glob("*.onnx")))
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        pad = self.tokenizer.token_to_id("<pad>")
        self.tokenizer.enable_padding(pad_id=pad if pad is not None else 0, pad_token="<pad>")
        self.tokenizer.enable_truncation(max_length=512)

    def forward(self, entries):
        enc = self.tokenizer.encode_batch(entries)
        feeds = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                 "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
                 "token_type_ids": np.array([e.type_ids for e in enc], dtype=np.int64)}
        values = self.model.run(None, {arg.name: feeds[arg.name] for arg in self.model.get_inputs()})[0]
        return values, feeds["attention_mask"]

    def embeddings(self, entries):
        parts = []
        for i in range(0, len(entries), 8):
            hidden, mask = self.forward(entries[i:i + 8])
            pool = (hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
            parts.append(pool / np.linalg.norm(pool, axis=1, keepdims=True))
        return np.vstack(parts)


class Retrieval:
    def __init__(self, passages):
        self.passages = passages
        named = [f"{p['topic']} | {p['title']} | {p['text']}" for p in passages]
        self.vectorizer = TfidfVectorizer(tokenizer=tokens, token_pattern=None, lowercase=False,
                                          sublinear_tf=True, norm="l2")
        self.tfidf = self.vectorizer.fit_transform(named)
        counts = [Counter(tokens(s)) for s in named]
        self.length = np.array([sum(c.values()) for c in counts])
        self.postings = {}
        for i, freq in enumerate(counts):
            for term, value in freq.items():
                self.postings.setdefault(term, []).append((i, value))
        self.encoder = Encoder("e5")
        self.vectors = self.encoder.embeddings(["passage: " + s for s in named])

    def rank(self, query):
        count = len(self.passages)
        lexical = np.zeros(count)
        length_penalty = 1.2 * (0.25 + 0.75 * self.length / self.length.mean())
        for term in set(tokens(query)):
            entries = self.postings.get(term, [])
            if not entries:
                continue
            ids, tf = np.array(entries).T
            df = len(entries)
            idf = np.log1p((count - df + 0.5) / (df + 0.5))
            lexical[ids] += idf * 2.2 * tf / (tf + length_penalty[ids])
        cosine = (self.tfidf @ self.vectorizer.transform([query]).T).toarray().ravel()
        dense = self.vectors @ self.encoder.embeddings(["query: " + clean(query)])[0]
        def ranking(scores, positive=False):
            ids = np.argsort(-scores, kind="stable")
            return [int(i) for i in ids if not positive or scores[i] > 0]
        bm, e5 = ranking(lexical, True), ranking(dense)
        fused = np.zeros(count)
        for order in (bm, e5):
            for rank, index in enumerate(order[:20], start=1):
                fused[index] += 1 / (60 + rank)
        return {"TF-IDF": ranking(cosine, True), "BM25": bm, "E5": e5, "Hybrid": ranking(fused, True)}


class Generator:
    def __init__(self):
        directory = MODELS / "generator"
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.model = session(directory / "onnx/model_q4.onnx", threads=4)
        self.past_names = [x.name for x in self.model.get_inputs() if x.name.startswith("past_key_values")]

    def chat(self, messages, limit):
        prompt = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        prompt += "<|im_start|>assistant\n"
        ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids
        past = {name: np.empty((1, 2, 0, 128), dtype=np.float32) for name in self.past_names}
        output = []
        offset = 0
        reason = "length"
        for _ in range(limit):
            end = offset + len(ids)
            inputs = dict(input_ids=np.array([ids], dtype=np.int64),
                          attention_mask=np.ones((1, end), dtype=np.int64),
                          position_ids=np.arange(offset, end, dtype=np.int64)[None, :])
            logits, *values = self.model.run(None, inputs | past)
            next_id = int(logits[0, -1].argmax())
            del logits
            if next_id in (151643, 151645):
                reason = "stop"
                break
            past = dict(zip(self.past_names, values, strict=True))
            offset = end
            output.append(next_id)
            ids = [next_id]
        return self.tokenizer.decode(output).strip(), reason

    def generate(self, query, context=None, max_tokens=64):
        if context is None:
            instruction = ("Answer the question from memory in English in one or two short sentences. "
                           "If you do not know the answer, reply only INSUFFICIENT EVIDENCE.")
            user = query
        else:
            instruction = ("Answer the question in English using only the listed sources. "
                           "Write a short factual sentence prefixed by its source number, e.g. [2]. "
                           "If the requested information is missing, reply only INSUFFICIENT EVIDENCE.")
            evidence = "\n\n".join(f"[{i}] {p['topic']}. {p['text']}" for i,p in enumerate(context, 1))
            user = evidence + "\n\nQuestion: " + query
        messages = [{"role": "system", "content": instruction}, {"role": "user", "content": user}]
        return self.chat(messages, max_tokens)[0]


def refused(answer):
    cleaned = CITE.sub("", answer).strip().strip(".* -\n").casefold()
    cleaned = re.sub(r'^(?:answer\s*:\s*|the answer is\s*:?\s*)', '', cleaned).strip('"\' .')
    return cleaned.startswith("insufficient evidence") or bool(re.fullmatch(
        r"(?:the (?:passages?|documents?|information) (?:do not|does not|don't|doesn't) "
        r"(?:provide|contain|specify|mention|state|include).{0,170}|i (?:do not|don't) know)", cleaned))


def claims(answer):
    # A model line normally begins with a citation; a trailing citation also resolves.
    result = []
    for line in answer.splitlines():
        if not line.strip():
            continue
        for part in re.split(r"\s+(?=\[(?:P|S)?\d+\]\s+\w)", line):
            refs = [int(m) for m in CITE.findall(part)]
            sentence = CITE.sub("", part).strip(" \t*-:•")
            for claim in re.split(r"(?<=[!?])\s+|(?<!Rs\.)(?<=\.)\s+(?=[A-Z])", sentence):
                if claim.strip(" ."):
                    result.append((claim.strip(), refs))
    return result


def numbers(text):
    return set(re.findall(r"(?<!\w)\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d)", "", text)))


def sentence_windows(text):
    """Slide over adjacent sentence pairs, retaining a lone or clipped sentence."""
    boundary = r"(?<!\bRs\.)(?<!\bNo\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<=[.!?])\s+"
    sentences = [s.strip() for s in re.split(boundary, text.strip(), flags=re.I) if s.strip()]
    if len(sentences) <= 2:
        return [" ".join(sentences)] if sentences else []
    return [" ".join(pair) for pair in zip(sentences, sentences[1:])]


class Verifier:
    def __init__(self, premise_mode="passage", encoder=None):
        if premise_mode not in {"passage", "two-sentence"}:
            raise ValueError(f"Unknown premise mode: {premise_mode}")
        self.premise_mode = premise_mode
        self.encoder = encoder if encoder is not None else Encoder("nli")
        config = json.loads((MODELS / "nli" / "config.json").read_text())
        self.labels = config["label2id"]

    def inspect(self, answer, context):
        if refused(answer):
            return []
        trace = []
        for claim, refs in claims(answer):
            valid = list(dict.fromkeys(r for r in refs if 1 <= r <= len(context)))
            headers = {clean(context[r-1][k]).casefold().strip(" .") for r in valid for k in ("topic","title")}
            if claim.casefold().strip(" .") in headers:
                continue
            row = dict(claim=claim, references=refs, cited_passages=[context[r-1]["pid"] for r in valid],
                       entailment=0.0, contradiction=0.0, numbers_supported=False, valid_citation=False)
            if valid and len(valid) == len(set(refs)):
                candidates = []
                for label in valid:
                    passage = context[label - 1]
                    bodies = (sentence_windows(passage["text"]) if self.premise_mode == "two-sentence"
                              else [passage["text"]])
                    candidates.extend((label, passage["topic"] + ". " + body) for body in bodies)
                if not candidates:
                    trace.append(row)
                    continue
                logits, _ = self.encoder.forward([(premise, claim) for _, premise in candidates])
                exp = np.exp(logits - logits.max(axis=1, keepdims=True))
                probabilities = exp / exp.sum(axis=1, keepdims=True)
                best = int(np.argmax(probabilities[:, self.labels["entailment"]]))
                label, premise = candidates[best]
                passage = context[label - 1]
                number_source = passage["topic"] + ". " + passage["text"]
                row.update(entailment=float(probabilities[best, self.labels["entailment"]]),
                           contradiction=float(probabilities[best, self.labels["contradiction"]]),
                           numbers_supported=numbers(claim).issubset(numbers(number_source)), valid_citation=True)
                if self.premise_mode == "two-sentence":
                    row.update(winning_passage=passage["pid"], winning_label=label,
                               winning_premise=premise, candidate_windows=len(candidates))
            trace.append(row)
        return trace


def release(trace, threshold):
    return bool(trace) and all(c["valid_citation"] and c["numbers_supported"] and
                               c["entailment"] >= threshold for c in trace)


def reference_hits(answer, question):
    text = CITE.sub("", answer)
    return [bool(re.search(pattern, text, re.I)) for pattern in question["answer_patterns"]]


def resolved_sources(answer, context):
    refs = sorted({int(n) for n in CITE.findall(answer) if 1 <= int(n) <= len(context)})
    return [{k: context[r-1][k] for k in ("pid", "url", "access_date", "version", "title")} | {"label": r} for r in refs]
