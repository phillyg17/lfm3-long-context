"""Download and SHA256-pin official Google Research IFEval `input_data.jsonl` (541 prompts)."""

from __future__ import annotations

import argparse
import json
import ssl
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import certifi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lfm3_lc.provenance import sha256_file  # noqa: E402

OFFICIAL_IFEVAL_URLS = [
    "https://raw.githubusercontent.com/google-research/google-research/master/instruction_following_eval/data/input_data.jsonl",
    "https://huggingface.co/datasets/google/IFEval/resolve/main/ifeval_input_data.jsonl",
]


def main() -> None:
    p = argparse.ArgumentParser(description="Fetch & SHA256-pin official Google IFEval input_data.jsonl.")
    p.add_argument("--out-dir", type=Path, default=ROOT / "data" / "ifeval")
    args = p.parse_args()

    out_dir = args.out_dir if args.out_dir.is_absolute() else (ROOT / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "input_data.jsonl"

    if not out_file.exists():
        ssl_ctx = ssl.create_default_context(cafile=certifi.where())
        last_err: Exception | None = None
        for url in OFFICIAL_IFEVAL_URLS:
            try:
                print(f"Downloading {url} ...", flush=True)
                with urllib.request.urlopen(url, context=ssl_ctx, timeout=60) as resp:
                    out_file.write_bytes(resp.read())
                break
            except Exception as e:  # noqa: BLE001
                last_err = e
        if not out_file.exists():
            raise RuntimeError(f"Failed to download official IFEval dataset: {last_err}")

    rows = [json.loads(ln) for ln in out_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    meta = {
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "path": str(out_file),
        "n_prompts": len(rows),
        "sha256": sha256_file(out_file),
    }
    (out_dir / "ifeval_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
