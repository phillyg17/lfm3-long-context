#!/usr/bin/env python3
"""
Prepare fresh isolated 64K distance-vs-distractor datasets for Retrieval v3 Phase 2B:
  - Timing table (unscored): `data/retrieval_v3/phase2b/timing_64k` (seed 321000, 1 table x 5 conds x 2 queries = 10 items)
  - Dev tables (scored):     `data/retrieval_v3/phase2b/dev_64k` (seeds 321100–321103, 4 tables x 5 conds x 2 queries = 40 items)
  - Isolation audit:         `data/retrieval_v3/phase2b/phase2b_isolation_audit.json`
"""

from __future__ import annotations

import gzip
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lfm3_lc.phase2b import (  # noqa: E402
    collect_phase2b_forbidden,
    generate_phase2b_64k_dataset,
)
from lfm3_lc.provenance import write_new_json  # noqa: E402
from lfm3_lc.retrieval_v3 import UUID_RE  # noqa: E402


def _collect_split_uuids_and_hashes(prompts_gz: Path) -> tuple[set[str], set[str]]:
    uuids: set[str] = set()
    hashes: set[str] = set()
    with gzip.open(prompts_gz, "rt", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            r = json.loads(ln)
            hashes.add(r["prompt_sha256"])
            for u in UUID_RE.findall(r["prompt"]):
                uuids.add(u.lower())
    return uuids, hashes


def main() -> None:
    out_root = ROOT / "data/retrieval_v3/phase2b"
    audit_p = out_root / "phase2b_isolation_audit.json"
    if audit_p.exists():
        raise FileExistsError(f"Refusing to overwrite existing Phase 2B datasets/audit: {audit_p}")

    essays_p = ROOT / "third_party/RULER/scripts/data/synthetic/json/PaulGrahamEssays.json"
    if not essays_p.is_file():
        raise FileNotFoundError(f"Missing neutral filler corpus: {essays_p}")

    tok = AutoTokenizer.from_pretrained(str(ROOT / "models/LFM3-1.7B"), local_files_only=True)
    forb_hashes, forb_uuids, prior_counts = collect_phase2b_forbidden(ROOT)

    # 1. Separate unscored timing table (seed 321000, pool offset 0)
    timing_dir = out_root / "timing_64k"
    timing_meta = generate_phase2b_64k_dataset(
        tokenizer=tok,
        essays_json_path=essays_p,
        out_dir=timing_dir,
        split_name="phase2b_timing",
        seeds=[321000],
        run_seed=42,
        forbidden_uuids=forb_uuids,
        forbidden_prompt_hashes=forb_hashes,
        pool_base_offset=0,
    )
    t_uuids, t_hashes = _collect_split_uuids_and_hashes(timing_dir / "prompts.jsonl.gz")

    # 2. Four fresh scored development tables (seeds 321100–321103, disjoint filler offset 115,000+)
    dev_dir = out_root / "dev_64k"
    dev_meta = generate_phase2b_64k_dataset(
        tokenizer=tok,
        essays_json_path=essays_p,
        out_dir=dev_dir,
        split_name="phase2b_dev",
        seeds=[321100, 321101, 321102, 321103],
        run_seed=42,
        forbidden_uuids=forb_uuids | t_uuids,
        forbidden_prompt_hashes=forb_hashes | t_hashes,
        pool_base_offset=115_000,
    )
    d_uuids, d_hashes = _collect_split_uuids_and_hashes(dev_dir / "prompts.jsonl.gz")

    # Verify zero collisions with prior splits & between timing/dev & across dev tables
    col_prior = len((t_uuids | d_uuids) & forb_uuids) + len((t_hashes | d_hashes) & forb_hashes)
    col_cross = len(t_uuids & d_uuids) + len(t_hashes & d_hashes)
    if col_prior != 0 or col_cross != 0:
        raise ValueError(f"Isolation violation: prior={col_prior}, cross={col_cross}")

    audit = {
        "schema_version": "retrieval_v3_phase2b_isolation_audit_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "audit_passed": True,
        "prior_files_checked": prior_counts,
        "prior_forbidden_prompt_hashes": len(forb_hashes),
        "prior_forbidden_uuids": len(forb_uuids),
        "timing_unique_prompts": len(t_hashes),
        "timing_unique_uuids": len(t_uuids),
        "dev_unique_prompts": len(d_hashes),
        "dev_unique_uuids": len(d_uuids),
        "collisions_with_prior": col_prior,
        "collisions_timing_vs_dev": col_cross,
        "reserved_confirm_seeds_untouched": "320200-320299",
        "v2_confirm_and_transfer_untouched": True,
        "timing_meta": timing_meta,
        "dev_meta": dev_meta,
    }
    write_new_json(audit_p, audit)
    print(
        json.dumps(
            {
                "audit_passed": True,
                "timing_items": timing_meta["total_items"],
                "dev_items": dev_meta["total_items"],
                "dev_by_condition": dev_meta["by_condition"],
                "dev_span_audit": dev_meta["span_audit"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
