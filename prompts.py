"""Shared ChatML prompts. Demonstrations describe fictional services outside the index."""
import re
from pakdoc import CITE, REFUSAL, refused

INSTRUCTION = """Answer the question in English from the evidence only. Write one short complete factual sentence per requested fact. Copy exact names, amounts, units and restrictions. Put the supporting source number at the END of each sentence in square brackets. Never start with a citation. Never repeat the question. If a requested fact is missing, write only INSUFFICIENT EVIDENCE."""
DEMONSTRATIONS = [
    ("[1] The museum opens at noon.\n[2] The library opens at nine.\nQuestion: When does the library open?",
     "The library opens at nine. [2]"),
    ("[1] The museum opens at noon.\nQuestion: What is the museum entry price?", REFUSAL),
]


def generate(generator, query, context, style, limit=128):
    messages = [{"role": "system", "content": INSTRUCTION}]
    if style == "few-shot":
        for prompt, response in DEMONSTRATIONS:
            messages.extend([{"role": "user", "content": prompt},
                             {"role": "assistant", "content": response}])
    elif style != "strict":
        raise ValueError(style)
    sources = "\n\n".join(f"[{i}] {p['topic']}. {p['text']}" for i, p in enumerate(context, 1))
    messages.append({"role": "user", "content": sources + "\nQuestion: " + query})
    return generator.chat(messages, limit)


def malformed(text):
    return not refused(text) and not re.search(r"\w", CITE.sub("", text))

