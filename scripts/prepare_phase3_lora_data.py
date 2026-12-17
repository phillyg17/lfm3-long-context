"""
Generate and SHA256-verify the deterministic, isolated Phase 3 LoRA datasets:
  - data/phase3_lora/train_v1/        (320 synthetic training examples, seeds 330000-330999)
  - data/phase3_lora/pilot_16k/       (2 disposable 16K pilot examples, seeds 330998-330999)
  - data/phase3_lora/local_gate_16k/  (48 local M1 Max gate pairs, seeds 331000-331099)
  - data/phase3_lora/isolation_audit.json

Verifies exact byte-for-byte reproducibility via double-build comparison and checks
0 prompt/UUID collisions against all prior v1/v2/v3 datasets.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from transformers import AutoTokenizer  # noqa: E402

from lfm3_lc.phase3_lora import (  # noqa: E402
    _build_dense_kv_example,
    audit_phase3_isolation,
    build_local_gate_dataset,
    build_training_dataset,
    collect_historical_collision_index,
)
from lfm3_lc.provenance import sha256_file, sha256_json  # noqa: E402


def _write_jsonl_gz(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Deterministic mtime=0 for byte-for-byte reproducible gzip hashes
    payload = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")
    with path.open("wb") as raw_f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, mtime=0) as gz:
            gz.write(payload)
    return sha256_file(path)


def _write_manifest(path: Path, rows: list[dict[str, Any]], *, drop_keys: set[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for r in rows:
        slim = {k: v for k, v in r.items() if k not in drop_keys}
        lines.append(json.dumps(slim, ensure_ascii=False, sort_keys=True))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sha256_file(path)


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare deterministic Phase 3 LoRA datasets.")
    p.add_argument("--out-root", type=Path, default=ROOT / "data" / "phase3_lora")
    p.add_argument("--model-dir", type=Path, default=ROOT / "models" / "LFM3-1.7B")
    p.add_argument("--skip-double-build", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    out_root = args.out_root if args.out_root.is_absolute() else (ROOT / args.out_root)
    model_dir = args.model_dir if args.model_dir.is_absolute() else (ROOT / args.model_dir)

    if out_root.exists() and not args.overwrite:
        raise FileExistsError(f"Output dir already exists (pass --overwrite): {out_root}")

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)

    print("[Phase 3 Data] Building deterministic train_v1 (320 rows) and local_gate_16k (48 rows)...", flush=True)
    train_rows = build_training_dataset(tokenizer)
    gate_rows = build_local_gate_dataset(tokenizer)

    # 2 disposable 16K pilot examples (never used for training or evaluation)
    pilot_used: set[str] = set()
    pilot_rows = [
        _build_dense_kv_example(
            item_id="pilot_16k_000",
            seed=330998,
            target_tokens=16384,
            kind="uuid",
            tokenizer=tokenizer,
            used_ids=pilot_used,
            depth_frac=0.3,
        ),
        _build_dense_kv_example(
            item_id="pilot_48k_001",
            seed=330999,
            target_tokens=49152,
            kind="uuid",
            tokenizer=tokenizer,
            used_ids=pilot_used,
            depth_frac=0.7,
        ),
    ]

    if not args.skip_double_build:
        print("[Phase 3 Data] Verifying byte-for-byte reproducibility via second build...", flush=True)
        train_rows_2 = build_training_dataset(tokenizer)
        gate_rows_2 = build_local_gate_dataset(tokenizer)
        if sha256_json(train_rows) != sha256_json(train_rows_2):
            raise RuntimeError("Non-deterministic build_training_dataset detected!")
        if sha256_json(gate_rows) != sha256_json(gate_rows_2):
            raise RuntimeError("Non-deterministic build_local_gate_dataset detected!")
        print("[Phase 3 Data] Double-build determinism: PASS (exact SHA256 match)", flush=True)

    print("[Phase 3 Data] Running historical collision audit across v1/v2/v3/probes/ifeval...", flush=True)
    hist_hashes, hist_uuids = collect_historical_collision_index(ROOT)
    audit = audit_phase3_isolation(
        train_rows=train_rows + pilot_rows,
        gate_rows=gate_rows,
        historical_prompt_hashes=hist_hashes,
        historical_uuids=hist_uuids,
    )
    if not audit["audit_passed"]:
        raise RuntimeError(f"Isolation audit FAILED: {json.dumps(audit, indent=2)}")
    print(
        f"[Phase 3 Data] Isolation audit PASSED (0 collisions vs {audit['historical_prompt_hashes_checked']} "
        f"prompts & {audit['historical_uuids_checked']} UUIDs)",
        flush=True,
    )

    drop_big = {"user_prompt", "rendered_prompt"}
    train_gz_sha = _write_jsonl_gz(out_root / "train_v1" / "train.jsonl.gz", train_rows)
    train_man_sha = _write_manifest(out_root / "train_v1" / "manifest.jsonl", train_rows, drop_keys=drop_big)
    pilot_gz_sha = _write_jsonl_gz(out_root / "pilot_16k" / "pilot.jsonl.gz", pilot_rows)
    gate_gz_sha = _write_jsonl_gz(out_root / "local_gate_16k" / "gate.jsonl.gz", gate_rows)
    gate_man_sha = _write_manifest(out_root / "local_gate_16k" / "manifest.jsonl", gate_rows, drop_keys=drop_big)

    fam_counts = dict(sorted(Counter(r["family"] for r in train_rows).items()))
    total_train_toks = sum(int(r["actual_prompt_tokens"]) for r in train_rows)
    max_train_toks = max(int(r["actual_prompt_tokens"]) for r in train_rows)
    min_train_toks = min(int(r["actual_prompt_tokens"]) for r in train_rows)

    summary = {
        "schema_version": "phase3_lora_data_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_v1": {
            "count": len(train_rows),
            "families": fam_counts,
            "total_prompt_tokens": total_train_toks,
            "min_prompt_tokens": min_train_toks,
            "max_prompt_tokens": max_train_toks,
            "train_jsonl_gz_sha256": train_gz_sha,
            "manifest_jsonl_sha256": train_man_sha,
        },
        "pilot_16k": {
            "count": len(pilot_rows),
            "max_prompt_tokens": max(int(r["actual_prompt_tokens"]) for r in pilot_rows),
            "pilot_jsonl_gz_sha256": pilot_gz_sha,
        },
        "local_gate_16k": {
            "count": len(gate_rows),
            "tasks": dict(sorted(Counter(r["task"] for r in gate_rows).items())),
            "min_prompt_tokens": min(int(r["actual_prompt_tokens"]) for r in gate_rows),
            "max_prompt_tokens": max(int(r["actual_prompt_tokens"]) for r in gate_rows),
            "gate_jsonl_gz_sha256": gate_gz_sha,
            "manifest_jsonl_sha256": gate_man_sha,
        },
        "isolation_audit": audit,
    }
    (out_root / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_root / "isolation_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
