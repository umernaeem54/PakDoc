"""A bounded bonus for matching normalized terms. No term is mandatory to enter the search."""
from intent import words
from reliability.policy import value_problem


def stems(text):
    return {t.removesuffix("s") if len(t)>4 else t for t in words(text) if t.isascii()}


def score_span(q, c, neural, weight=3.0):
    focus = stems(q)
    terms = sorted(focus & stems(c["premise"]))
    bonus = weight*len(terms)/max(1, len(focus))
    return dict(neural=neural, shared=terms, bonus=bonus, relevance=neural+bonus,
                value_issue=value_problem(q,c["statement"]))
