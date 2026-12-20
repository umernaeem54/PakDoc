"""Fetch exactly the CPU model artifacts recorded for this experiment."""
from pathlib import Path
from hashlib import file_digest
import json
import time
import requests

ROOT = Path(__file__).resolve().parent


def matches(file, checksum):
    if not file.is_file():
        return False
    with file.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest() == checksum


def restore(item):
    path = (ROOT / item["path"]).resolve()
    if not path.is_relative_to(ROOT / "models") or not item["url"].startswith("https://huggingface.co/"):
        raise ValueError("Unexpected path or source in model manifest")
    path.parent.mkdir(exist_ok=True, parents=True)
    if matches(path, item["sha256"]):
        return
    tmp = path.with_suffix(path.suffix + ".part")
    for attempt in range(4):
        try:
            start = tmp.stat().st_size if tmp.exists() else 0
            with requests.get(item["url"], headers={"Range": f"bytes={start}-"} if start else {},
                              stream=True, timeout=(30, 180)) as response:
                if response.status_code == 416:
                    tmp.unlink(missing_ok=True)
                response.raise_for_status()
                mode = "ab" if response.status_code == 206 and start else "wb"
                with tmp.open(mode) as stream:
                    for block in response.iter_content(1024 * 1024):
                        stream.write(block)
            if not matches(tmp, item["sha256"]):
                tmp.unlink(missing_ok=True)
                raise ValueError(f"SHA-256 mismatch for {item['path']}")
            tmp.replace(path)
            return
        except (ValueError, requests.RequestException):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast-only", action="store_true",
                        help="Download only E5 and the reranker for Fast mode.")
    args = parser.parse_args()
    records = [record for path in ["models/manifest.json","reliability/reranker.json"]
               for record in json.loads((ROOT / path).read_text(encoding="utf8"))]
    for record in records:
        if args.fast_only and not record["path"].startswith(("models/e5/", "models/reranker/")):
            continue
        restore(record)
        print("Verified", record["path"], flush=True)
