"""Check claims against short evidence, then check coverage of the question."""
import re
import numpy as np
from pakdoc import Verifier, numbers, refused
from search import concepts, scope, compatible, normalized

LABELS = re.compile(r"\[(?:source\s*|[ps])?(\d+(?:\s*[,;]\s*\d+)*)\]", re.I)
BOUNDARY = re.compile(r"(?<!\bRs\.)(?<!\bNo\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<=[.!?])\s+(?=[A-Z0-9])")
NEGATIVE = re.compile(r"\b(no|never|not|cannot|ineligible|prohibited|without|non[- ]?refundable|non[- ]?transferable)\b", re.I)


def parse_claims(text):
    """Accept runs of leading labels, suffixes, and grouped labels such as [1, 2]."""
    if refused(text):
        return []
    claims = []
    for line in text.splitlines():
        line = re.sub(r"^(?:answer|response)\s*:\s*", "", line.strip(" •*-"), flags=re.I)
        prefix = bool(LABELS.match(line))
        parts = re.split(r"(?<=\.)\s+(?=\[\d+\]\s+[A-Z])", line) if prefix else re.split(
            r"(?<=\])\s+(?=[A-Z])", line)
        for part in parts:
            labels = [int(n) for group in LABELS.findall(part) for n in re.findall(r"\d+", group)]
            body = LABELS.sub("", part).strip(" •*-:")
            for sentence in BOUNDARY.split(body):
                if len(sentence.split()) >= 2 and sentence.strip() not in [c[0] for c in claims]:
                    claims.append((sentence.strip(), list(dict.fromkeys(labels))))
    return claims


def facts(passage):
    """Return (statement, local premise) pairs including relevant FAQ headings."""
    text = passage["text"]
    parts = BOUNDARY.split(text)
    heading = ""
    for i, sentence in enumerate(parts):
        sentence = re.sub(r"^\d+\.\s*", "", sentence).strip()
        if sentence.endswith("?"):
            heading = sentence
            continue
        if sentence.casefold() in ("yes.", "no.") or len(sentence.split()) < 3:
            continue
        if not sentence.endswith((".", "!", "?")) and len(text.split()) >= 90:
            continue
        if i == 0 and sentence[0].islower():
            continue
        if re.search(r"Download Forms|Book an Appointment|click here to|List-of-Eligible", sentence, re.I):
            continue
        premise = (heading + " " + sentence).strip()
        yield sentence, premise


def numerical_match(claim, sentence):
    if not numbers(claim).issubset(numbers(sentence)):
        return False
    units = r"(\d+(?:\.\d+)?)\s*(%|percent|mb|years?|months?|days?|hours?|minutes?)(?!\w)"
    def quantities(text):
        text = re.sub(r"(?<=\d),(?=\d)", "", text.lower()).replace("percent", "%")
        return {(num, unit.rstrip("s")) for num, unit in re.findall(units, text)}
    def frequency(text):
        return set(re.findall(r"\b(?:per|each|a)\s+(day|week|month|year|annum)\b",
                              text.casefold().replace("annum", "year")))
    return (quantities(claim).issubset(quantities(sentence)) and
            (not frequency(claim) or not frequency(sentence) or frequency(claim) <= frequency(sentence)))


def negation_conflict(claim, statement):
    return bool(NEGATIVE.search(claim)) != bool(NEGATIVE.search(statement))


def requirements(question):
    """Each question clause must have evidence. Detect common amount, count and list requests."""
    clauses = re.split(r"\s+(?:and|aur|اور)\s+(?=(?:what|which|who|where|can|do|how|is|does|kya|کیا)\b)",
                       question, flags=re.I)
    return [concepts(c) for c in clauses if concepts(c)]


def intent_fit(question, sentence):
    """Prefer the requested attribute within a multi-sentence FAQ answer."""
    terms = set(normalized(question))
    body = set(normalized(sentence))
    bonus = 0.04 * len(terms & body)
    if terms & {"fee", "size", "amount", "stipend", "allowance", "percentage", "counter", "page"}:
        bonus += 0.14 * bool(numbers(sentence))
    return bonus


def complete(question, statements):
    joined = " ".join(statements)
    if re.search(r"\b(how much|how many|kitn[aeiy]+|کتنی|کتنے|کتنا|percentage|percent|فیصد)\b", question, re.I):
        if not re.search(r"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|both)\b", joined, re.I):
            return False
    if re.search(r"\b(both|which two|what two|کن دو|kin do)\b", question, re.I):
        if not re.search(r"\band\b|\bboth\b|,|;|\bor\b", joined, re.I) and len(statements) < 2:
            return False
    return True


class EvidenceCheck:
    def __init__(self, search):
        self.search = search
        self.nli = Verifier("two-sentence")

    def score(self, pairs):
        if not pairs:
            return []
        logits, _ = self.nli.encoder.forward(pairs)
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = exp / exp.sum(axis=1, keepdims=True)
        return [dict(entailment=float(row[self.nli.labels["entailment"]]),
                     contradiction=float(row[self.nli.labels["contradiction"]])) for row in probs]

    def candidates(self, question, context):
        service = scope(question)
        focus = concepts(question)
        seen = set()
        candidates = []
        for label, p in enumerate(context, 1):
            if not compatible(p, service, focus):
                continue
            for text, premise in facts(p):
                if premise in seen:
                    continue
                seen.add(premise)
                candidates.append(dict(label=label, pid=p["pid"], statement=text, premise=premise,
                                       relevance=self.search.coverage(focus, concepts(premise))))
        return candidates

    def verify(self, question, draft, context):
        candidates = self.candidates(question, context)
        trace, accepted = [], []
        parts = requirements(question)
        if not candidates or not parts:
            return [], [], "No specific evidence was found for this question."
        def coverage(part, item):
            return self.search.coverage(part, concepts(item["premise"]))
        for claim, refs in parse_claims(draft)[:5]:
            # A model citation is a preference. Require support even if its label is valid.
            def affinity(item):
                return (self.search.coverage(concepts(claim), concepts(item["statement"])) +
                        0.20 * item["relevance"] + 0.05 * (item["label"] in refs))
            options = sorted(candidates, key=affinity, reverse=True)[:3]
            scores = self.score([(o["premise"], claim) for o in options])
            best = max(range(len(options)), key=lambda i: scores[i]["entailment"] + 0.15 * affinity(options[i]))
            item = options[best]
            score = scores[best]
            problems = []
            asserted_service = scope(claim)
            if asserted_service and not item["pid"].startswith(asserted_service + "-"):
                problems.append("service mismatch")
            if claim.endswith("?") or re.search(r"insufficient evidence|not (?:provided|specified|mentioned)", claim, re.I):
                problems.append("no factual answer")
            if score["entailment"] < 0.80 or score["contradiction"] >= 0.15:
                problems.append("weak entailment")
            if not numerical_match(claim, item["statement"]):
                problems.append("number or unit mismatch")
            if negation_conflict(claim, item["statement"]) and not (
                    len(claim.split()) <= 3 and numbers(claim) and numbers(claim) <= numbers(item["statement"])
                    and not NEGATIVE.search(claim)):
                problems.append("polarity mismatch")
            if max(coverage(part, item) for part in parts) < 0.46 or (
                    not (concepts(claim) & concepts(question)) and
                    "?" not in item["premise"] and not numbers(claim)):
                problems.append("question mismatch")
            if concepts(claim) and self.search.coverage(concepts(claim), concepts(item["premise"])) < 0.50:
                problems.append("extra detail")
            entry = dict(**item, **score, claim=claim, supplied=refs, problems=problems, route="generated")
            trace.append(entry)
            if not problems:
                accepted.append(entry)
        # Try an exact sentence from a highly relevant passage when generation misses evidence.
        selected = []
        for part in parts:
            good = [item for item in accepted if coverage(part, item) >= 0.50]
            matched = sorted(candidates, key=lambda item: coverage(part, item) +
                             intent_fit(question, item["statement"]), reverse=True)
            if good:
                choice = max(good, key=lambda item: coverage(part, item))
            else:
                item = matched[0]
                score = self.score([(item["premise"], item["statement"])])[0]
                errors = []
                if coverage(part, item) < 0.55:
                    errors.append("insufficient question coverage")
                if score["entailment"] < 0.8:
                    errors.append("weak entailment")
                choice = dict(**item, **score, claim=item["statement"], supplied=[], problems=errors, route="excerpt")
                trace.append(choice)
                if errors:
                    return [], trace, "The evidence does not cover the requested detail."
            if choice not in selected:
                selected.append(choice)
        # Keep complementary claims from the same answer only if they add query terms.
        for entry in accepted:
            if len(selected) >= 3:
                break
            existing = concepts(" ".join(c["claim"] for c in selected))
            if (concepts(entry["claim"]) & concepts(question)) - existing and entry not in selected:
                selected.append(entry)
        # Replacement questions need the alternative as well as any denial.
        if re.search(r"\b(in place of|instead of|alternative to|substitute for|badlay|badle|بجائے)\b", question, re.I):
            for entry in list(selected):
                if not NEGATIVE.search(entry["claim"]):
                    continue
                p = context[entry["label"] - 1]
                statements = list(facts(p))
                extra = next(((text, premise) for (prev, _), (text, premise) in zip(statements, statements[1:])
                              if prev == entry["statement"] and not NEGATIVE.search(text)
                              and concepts(text) & concepts(question)), None)
                if extra is None:
                    return [], trace, "The source rules out one option without identifying a supported alternative."
                text, premise = extra
                score = self.score([(premise, text)])[0]
                if score["entailment"] < 0.8:
                    return [], trace, "The alternative could not be verified."
                supplement = dict(label=entry["label"], pid=entry["pid"], statement=text, premise=premise,
                                  claim=text, supplied=[], problems=[], route="excerpt", **score,
                                  relevance=self.search.coverage(concepts(question), concepts(premise)))
                trace.append(supplement)
                selected.append(supplement)
        if not complete(question, [x["claim"] for x in selected]):
            return [], trace, "The evidence does not supply all requested details."
        return selected, trace, "The selected claims passed the citation, relevance and coverage rules."
