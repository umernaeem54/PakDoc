# PakDoc

**Evidence-grounded question answering for Pakistani public services**  
CS 5316, Lahore University of Management Sciences, Fall 2026  
Group 21 · Muhammad Umar, Muhammad Ahmed, Abdullah Haider and Zoona Khan

Ask a question in English, اردو or Roman Urdu. PakDoc searches official documents, quotes the English evidence and links to its source. If a question asks for two facts and the archive supports just one, PakDoc can answer that part and identify what remains unknown.

[Run the app](#run-the-app) · [Try the examples](#try-the-examples) · [Check the results](#check-the-results) · [Read the executed notebook](PakDoc_Evaluation.ipynb)

![The PakDoc interface showing an HEC attestation question, a source excerpt and the highlighted passage](docs/interface.png)

## Check the results

The fastest way to inspect the project is to run the following command in this folder with Python 3.13. It needs only the standard library. It reads both sets of saved answers, checks the quoted text against the archive and computes the tables again.

```console
python evaluate.py
```

We compared two **Archive / Fast** readers on 24 additional questions, each phrased in English, Urdu and Roman Urdu. Each row below uses its own success criterion. The three wordings of a question share a factual target.

| Success criterion | Baseline | Proposed | Gains | Losses |
| --- | ---: | ---: | ---: | ---: |
| Complete answer, including necessary conditions | 25/36 | 24/36 | 0 | 1 |
| Correct withholding when a fact is absent | 21/24 | 22/24 | 2 | 1 |
| Correct answer to one part and explicit withholding of the other | 8/12 | 6/12 | 0 | 2 |

Both readers saw a reference passage for 35 of the 36 answerable wordings. Six of the proposed reader's twelve misses arose when two list items failed to become usable excerpts. Its two gains on absent facts both concerned NayaPay. The comparison gives no evidence of a general improvement in completeness.

![Outcomes by evidence availability and language, with denominators](docs/example.png)

The questions and judgments used AI assistance. We fixed the questions before inference, then made two changes based on development cases, one for percentages and one for alternate query wording. The developers could see the questions. We set the second rule before inspecting these outputs. The 22 development families in [development.csv](evaluation/development.csv) informed the design and are reported separately. None of these measures estimates performance on the open web.

## Run the app

Use 64-bit Python 3.13 on Windows. We tested on Python 3.13.9 with CPU inference. Start in a short, writable path. In PowerShell use a virtual environment so the application dependencies stay separate from other coursework.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe prepare_models.py --fast-only
.\.venv\Scripts\python.exe -m unittest discover
.\.venv\Scripts\python.exe launch.py
```

Fast mode downloads about 271 MB of model files. For Assisted mode, run `.\.venv\Scripts\python.exe prepare_models.py` without the flag. The complete set takes about 2 GB. [The model manifest](models/manifest.json) and [reranker manifest](reliability/reranker.json) pin the files and their SHA-256 digests. Run the downloader again to resume an interrupted setup. For an existing environment, use its Python executable in the commands below.

Streamlit opens a local page on `127.0.0.1`. Allow time for the first search to load the models. Leave the terminal open while testing. Press Ctrl+C there to stop. After setup, Archive runs without web requests. If you already have the verified models elsewhere, set `PAKDOC_MODELS` to the directory containing their manifest and subfolders before launch.

## Try the examples

Keep **Archive**, **Fast** and **Detect from my question** selected. Paste a question, choose **Find answer**, and inspect **Supporting evidence**. The archived pages date from 22 November 2026. These examples describe the saved collection, and current policy may differ.

| Try this question | What to look for |
| --- | --- |
| In London's Pakistani passport process, what do they issue once the document check is complete? | The quotation names a bank voucher and includes the condition that the documents are complete. |
| ایچ ای سی سے تصدیق کے لیے نامکمل ٹرانسکرپٹ پر یونیورسٹی کو کیا لکھنا ہو گا؟ | The university must indicate academic status. Compare the English quotation with the next example. |
| HEC attestation ke liye incomplete transcript par university kya likhe? | The same academic-status requirement appears for the Roman Urdu wording. |
| Is NayaPay accepted for HEC degree attestation fees? | Insufficient evidence. A generic fee notice cannot confirm a particular payment channel. |
| Is the USAID Merit and Needs-Based Scholarship Program open for new applicants, and what is the next reopening date? | The archive says intake is closed. The application leaves the reopening date unresolved. |
| Meri age 17 hai, Balochistan FATA scholarship ke liye konsi ID lagaoon? | Known failure. The reader quotes an age limit. The requested fact is the identification document. Inspect R01 in the decisions file. |

Open **How PakDoc reached this decision** to see candidate passages and checks. **Download evidence record** saves a JSON trace locally. Avoid personal identifiers. The same engine is available from the command line.

```powershell
.\.venv\Scripts\python.exe ask.py "Is NayaPay accepted for HEC degree attestation fees?" --trace
.\.venv\Scripts\python.exe ask.py "What must my university write on an incomplete transcript for HEC attestation?" --assisted
```

### Other modes

- **Live** reads up to four pages from its directory or two supplied public HTTPS pages on permitted domains. A 15-minute cache limits repeat requests. The question stays local, while publishers receive the URL request and the visitor's IP address. Page availability and content can change. Network failure does not trigger an Archive answer.
- **Assisted** tries a Qwen2.5-1.5B-Instruct draft and checks claims against the selected passage. It can fall back to the excerpt. Its first run creates a small external-data graph beside the verified ONNX weights. This folder must be writable. Fast uses quotes directly and skips generation.

## How the reader works

1. [The corpus builder](corpus.py) keeps FAQ boundaries and table labels where possible. The release includes [162 extracted passages](data/passages.json) from 29 pages in five service collections. [Source metadata](data/acquisition.json) records all 43 captures, including exclusions and digests of the original HTML. The released index stores text in place of raw site files. The optional HTML extraction routine documents how the index was built.
2. [The retriever](reliability/rank.py) combines multilingual E5 and BM25 ranks. A cross-encoder scores up to 32 passages for each clause. The [proposed reader](reader/engine.py) can supplement the first four in-scope results with lexical and concept matches.
3. [The request parser](reader/request.py) checks the requested quantity or relation. [The span reader](reader/reader.py) restores nearby conditions, headings and list items when possible. A separate keyword view helps match multilingual wording. The score threshold is 3.0 with a narrow corroboration rule for leading matches from 1.5 to below 3.0.
4. [The release logic](reliability/answer.py) checks conflicting candidates, attaches source identifiers and indicates unsupported clauses. A quote guarantees attribution, but it can still be irrelevant to the request.

## Repeat inference

After model setup, run each command **once with a fresh destination**. The script compares the status, answer, source passage and available span offsets to the saved traces. It refuses to overwrite an existing file. Small numerical differences across machines may alter rankings. Matching the saved response confirms reproducibility, including known mistakes.

```powershell
.\.venv\Scripts\python.exe replay.py current rerun-current.jsonl
.\.venv\Scripts\python.exe replay.py prior rerun-prior.jsonl
```

| Evidence | Contents |
| --- | --- |
| [Questions](evaluation/questions.json) | Wordings, expected facts and evidence identifiers. Inference receives only the question text. |
| [Decisions](evaluation/decisions.csv) | Both answers, AI-assisted judgments, failure notes and timings for each wording. |
| [Baseline](evaluation/prior.jsonl) and [proposed](evaluation/current.jsonl) | One JSON record per wording with rankings, source text and reader decisions. |
| [Reference stages](evaluation/stages.csv) | Whether a reference reached the reader, occurred in a candidate and appeared in the answer. |
| [Notebook](PakDoc_Evaluation.ipynb) | Executed tables, per-language counts and failure examples. |
| [Environment](evaluation/runtime.json) | Original CPU environment and package versions. |

### Sources and credits

The archived text comes from the [Higher Education Commission](https://www.hec.gov.pk/) and the [Pakistan High Commission in London](https://phclondon.org/consular-services/mrp/). The publishers retain rights to their content. Model versions and usage terms are available from [multilingual E5](https://huggingface.co/intfloat/multilingual-e5-small), [mMARCO MiniLM](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1), [Qwen2.5](https://huggingface.co/onnx-community/Qwen2.5-1.5B-Instruct) and [MiniLM NLI](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768).
