"""Rank the entire collection. Service is a soft preference, never an entry requirement."""
import re
import numpy as np
from pakdoc import tokens
from assistant_core import bm25
from intent import route

K = 4


def rank(engine, question, passages, selected=None):
    # Reciprocal ranks keep lexical and multilingual signals on the same scale.
    text = ["passage: " + p["topic"] + " | " + p["title"] + " | " + p["text"] for p in passages]
    matrix = engine.embed(text)
    query = engine.encoder.embeddings(["query: " + question])[0]
    dense = matrix @ query
    lexical = bm25(question, passages)
    service = selected or route(question)[0]
    scores = np.zeros(len(passages))
    for values, weight in ((dense, 1.0), (lexical, 0.50)):
        for position, i in enumerate(np.argsort(-values, kind="stable"), 1):
            if values[i] > 0:
                scores[i] += weight / (12 + position)
    if service:
        scores += np.asarray([0.025 if p["doc_id"].startswith(service+"-") else 0.0 for p in passages])
    order = np.argsort(-scores, kind="stable")
    return [dict(passages[i], similarity=float(dense[i]), lexical=float(lexical[i]),
                 rank_score=float(scores[i])) for i in order], query
