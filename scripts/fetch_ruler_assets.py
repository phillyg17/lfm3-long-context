"""Fetch pinned official RULER external assets (SQuAD, HotpotQA, Paul Graham essays, NLTK)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

import certifi

os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())

ROOT = Path(__file__).resolve().parents[1]
RULER_JSON_DIR = ROOT / "third_party" / "RULER" / "scripts" / "data" / "synthetic" / "json"
NLTK_DIR = ROOT / "data" / "nltk_data"
ASSET_MANIFEST = ROOT / "data" / "ruler_assets_manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_url(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "lfm3-long-context-study/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        while True:
            buf = resp.read(1 << 20)
            if not buf:
                break
            out.write(buf)
    tmp.replace(dest)


def ensure_qa_datasets() -> None:
    squad = RULER_JSON_DIR / "squad.json"
    if not squad.exists() or squad.stat().st_size < 1_000_000:
        print("Downloading SQuAD dev-v2.0.json...", flush=True)
        download_url(
            "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json",
            squad,
        )
    else:
        print(f"squad.json already present ({squad.stat().st_size:,} bytes)", flush=True)

    hotpot = RULER_JSON_DIR / "hotpotqa.json"
    if not hotpot.exists() or hotpot.stat().st_size < 10_000_000:
        urls = [
            "https://huggingface.co/datasets/namlh2004/hotpotqa/resolve/7e54db4656209750ff487f6fdf8e39a66dba136b/hotpot_dev_distractor_v1.json",
            "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json",
        ]
        last_err: Exception | None = None
        for url in urls:
            try:
                print(f"Downloading HotpotQA from {url}...", flush=True)
                download_url(url, hotpot)
                last_err = None
                break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                print(f"Fallback triggered ({exc})", flush=True)
        if last_err is not None:
            raise last_err
    else:
        print(f"hotpotqa.json already present ({hotpot.stat().st_size:,} bytes)", flush=True)


def ensure_paul_graham() -> None:
    pg_json = RULER_JSON_DIR / "PaulGrahamEssays.json"
    if pg_json.exists() and pg_json.stat().st_size > 1_000_000:
        print(f"PaulGrahamEssays.json already present ({pg_json.stat().st_size:,} bytes)", flush=True)
        return
    print("Running official RULER download_paulgraham_essay.py...", flush=True)
    subprocess.run(
        [sys.executable, "download_paulgraham_essay.py"],
        cwd=str(RULER_JSON_DIR),
        check=True,
    )
    if not pg_json.exists() or pg_json.stat().st_size < 500_000:
        raise RuntimeError(f"PaulGrahamEssays.json missing or too small: {pg_json}")


def ensure_nltk() -> None:
    import nltk

    NLTK_DIR.mkdir(parents=True, exist_ok=True)
    if str(NLTK_DIR) not in nltk.data.path:
        nltk.data.path.insert(0, str(NLTK_DIR))
    for pkg, res in [("punkt", "tokenizers/punkt"), ("punkt_tab", "tokenizers/punkt_tab")]:
        try:
            nltk.data.find(res)
            print(f"NLTK {pkg} already present", flush=True)
        except LookupError:
            print(f"Downloading NLTK {pkg} into {NLTK_DIR}...", flush=True)
            ok = nltk.download(pkg, download_dir=str(NLTK_DIR), quiet=False)
            if not ok:
                raise RuntimeError(f"Failed downloading NLTK {pkg}")


def ensure_english_words() -> None:
    ew = RULER_JSON_DIR / "english_words.json"
    expected_sha = "affcd6d45fdf3cc843d585c99c97ad615094e760e6c4756b654bab6c73bc2eca"
    if ew.exists() and ew.stat().st_size > 1_000_000 and sha256_file(ew) == expected_sha:
        print(f"english_words.json already present ({ew.stat().st_size:,} bytes)", flush=True)
        return
    print("Downloading Git LFS english_words.json from pinned NVIDIA/RULER commit...", flush=True)
    download_url(
        "https://media.githubusercontent.com/media/NVIDIA/RULER/db43f92ff634bbce1c33d1fb15858aec4bba509a/scripts/data/synthetic/json/english_words.json",
        ew,
    )
    got_sha = sha256_file(ew)
    if got_sha != expected_sha:
        raise RuntimeError(f"english_words.json SHA256 mismatch: got {got_sha}, expected {expected_sha}")


def main() -> None:
    ensure_nltk()
    ensure_qa_datasets()
    ensure_paul_graham()
    ensure_english_words()

    files = {}
    for name in ("squad.json", "hotpotqa.json", "PaulGrahamEssays.json", "english_words.json"):
        p = RULER_JSON_DIR / name
        files[name] = {
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
    ASSET_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    ASSET_MANIFEST.write_text(json.dumps({"files": files, "nltk_dir": str(NLTK_DIR)}, indent=2) + "\n")
    print(json.dumps(files, indent=2), flush=True)


if __name__ == "__main__":
    main()
