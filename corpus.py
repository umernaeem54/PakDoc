"""Build the passage index from the archived official HTML, without network access."""
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
COLLECTIONS = {
    "ATTEST": "HEC degree attestation",
    "NBS": "HEC Need Based Scholarships",
    "BF3": "HEC Balochistan and Erstwhile FATA Phase III undergraduate scholarship",
    "USAID": "HEC USAID-funded Merit and Needs-Based Scholarship Program",
    "LONDON": "Pakistan High Commission London passport services",
}
EXCLUDED = {
    "ATTEST-3c6d07dd": "navigation only", "ATTEST-77812223": "empty article",
    "ATTEST-5398227e": "download directory", "ATTEST-676665e4": "status link only",
    "ATTEST-c5dc23cd": "contact directory", "BF3-71cccc93": "contact directory",
    "NBS-a0071117": "contact directory", "USAID-cc5da305": "contact directory",
    "USAID-b47de66f": "download directory", "NBS-e9f9a8bb": "download directory",
    "USAID-0d80ae22": "staff directory", "LONDON-9e35fef9": "publisher flags fee schedule for verification before publication",
    "LONDON-dd2a2736": "repeated legacy FAQ conflicts with current child passport page on Form B",
    "LONDON-d477fe4b": "general office hours extend beyond passport service",
}
VERSIONS = {
    "USAID-154caaa9": "academic session 2021", "USAID-80795e32": "Fall 2023 and Spring 2024",
    "USAID-c0702d52": "MDCAT 2024", "BF3-0889387f": "Phase III, Batch V",
}


def clean(text):
    text = unicodedata.normalize("NFKC", text).replace("\u200b", "").replace("\ufeff", "")
    return " ".join(text.split())


def text_of(tag):
    return clean(tag.get_text(" ", strip=True))


def sections(body, doc_id):
    for tag in body.select("button,script,style,nav,.aur-cta-row"):
        tag.decompose()
    # Keep answer and question together when the publisher supplies FAQ boundaries.
    if cards := body.select(".faq-card"):
        return [text_of(card) for card in cards]
    if doc_id == "BF3-769c744f":
        groups = []
        pieces = []
        for node in body.children:
            if not getattr(node, "name", None):
                continue
            if node.name in {"h2", "h4"} and pieces:
                groups.append(" ".join(pieces))
                pieces = []
            if t := text_of(node):
                pieces.append(t)
        return groups + ([" ".join(pieces)] if pieces else [])
    # Keep table rows visibly separate in the text windows.
    for row in body.select("tr"):
        cells = [text_of(cell) for cell in row.find_all(["th", "td"], recursive=False)]
        if cells:
            row.replace_with(" | ".join(cells) + " . ")
    return [text_of(body)]


def build_from_snapshots():
    docs = json.loads((DATA / "acquisition.json").read_text(encoding="utf-8"))
    passages = []
    for doc in sorted(docs, key=lambda x: x["doc_id"]):
        key = doc["doc_id"]
        raw = (DATA / doc["snapshot"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == doc["sha256"], key
        soup = BeautifulSoup(raw, "html.parser")
        doc["publisher"] = "Pakistan High Commission, London" if doc["collection"] == "LONDON" else "Higher Education Commission, Pakistan"
        doc["document_version"] = VERSIONS.get(key, "undated")
        doc["access_date"] = doc["accessed_utc"][:10]
        doc["exclusion"] = EXCLUDED.get(key, "")
        if doc["exclusion"]:
            continue
        article = soup.select_one("article") if doc["collection"] == "LONDON" else soup.select_one('[id$="RichHtmlField"]')
        assert article is not None, key
        for section, content in enumerate(sections(article, key), start=1):
            words = content.split()
            if len(words) < 5 or (key == "BF3-769c744f" and re.fullmatch(r"[A-H]\. [^?]+", content) and len(words) < 12):
                continue
            for start in range(0, len(words), 65):
                text = " ".join(words[start:start + 95])
                pid = f"{key}.{section:02d}.{start:03d}"
                passages.append(dict(pid=pid, doc_id=key, text=text, title=doc["title"],
                                     topic=COLLECTIONS[doc["collection"]], url=doc["url"],
                                     version=doc["document_version"], access_date=doc["access_date"]))
                if start + 95 >= len(words):
                    break
    assert len({p["pid"] for p in passages}) == len(passages)
    return docs, passages


def build():
    """Load the same passages without shipping executable HTML or redownloading pages."""
    archive = DATA / "passages.json"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != "735f65200970686488f5751cc8bea5238853ff53816348bf511dfd64eeee6ca4":
        raise ValueError("Archive changed. Restore data/passages.json from the repository.")
    return (json.loads((DATA / "acquisition.json").read_text(encoding="utf8")),
            json.loads(archive.read_text(encoding="utf8")))


if __name__ == "__main__":
    docs, passages = build()
    for p in passages:
        print(p["pid"], p["text"])
