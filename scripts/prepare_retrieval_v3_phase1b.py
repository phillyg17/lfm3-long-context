#!/usr/bin/env python3
"""
Generate Phase 1B matched query-switch nested datasets (pilot + 4-table evaluation)
with strict isolation verification against all prior v1, v2, and v3 Phase 1 splits.

Preserves all existing Phase 1 datasets, protocols, raw logs, and reserved v2_confirm / v2_transfer.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lfm3_lc.phase1b import (  # noqa: E402
    LENGTH_SPECS,
    collect_all_prior_forbidden,
    generate_nested_query_switch_dataset,
    load_phase1b_dataset,
)
from lfm3_lc.provenance import write_new_json  # noqa: E402
from lfm3_lc.retrieval_v3 import UUID_RE  # noqa: E402


def main() -> None:
    tok = AutoTokenizer.from_pretrained(str(ROOT / "models/LFM3-1.7B"), local_files_only=True)
    forb_hashes, forb_uuids, prior_counts = collect_all_prior_forbidden(ROOT)
    print(
        f"[ISOLATION] Loaded {len(forb_hashes)} prior prompt hashes and {len(forb_uuids)} prior UUIDs "
        f"across {len(prior_counts)} prior files (v2_confirm & v2_transfer untouched).",
        flush=True,
    )

    base_dir = ROOT / "data/retrieval_v3/phase1b"
    base_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pilot nested table (seed 311000, inside pilot range 311000-311009) across 16K/32K/64K/128K
    pilot_dir = base_dir / "pilot_nested"
    pilot_meta = generate_nested_query_switch_dataset(
        tokenizer=tok,
        out_dir=pilot_dir,
        split_name="phase1b_pilot",
        seeds=[311000],
        lengths=("16k", "32k", "64k", "128k"),
        run_seed=42,
        forbidden_uuids=forb_uuids,
        forbidden_prompt_hashes=forb_hashes,
        overwrite=False,
    )
    pilot_items, pilot_prompts, _ = load_phase1b_dataset(pilot_dir)
    pilot_hashes = {it["prompt_sha256"] for it in pilot_items}
    pilot_uuids = {u.lower() for pr in pilot_prompts.values() for u in UUID_RE.findall(pr)}

    # 2. Evaluation split: 4 independent nested tables (seeds 311100-311103) across 16K/32K/64K/128K
    eval_dir = base_dir / "eval_nested"
    eval_meta = generate_nested_query_switch_dataset(
        tokenizer=tok,
        out_dir=eval_dir,
        split_name="phase1b_eval",
        seeds=[311100, 311101, 311102, 311103],
        lengths=("16k", "32k", "64k", "128k"),
        run_seed=42,
        forbidden_uuids=forb_uuids | pilot_uuids,
        forbidden_prompt_hashes=forb_hashes | pilot_hashes,
        overwrite=False,
    )
    eval_items, eval_prompts, _ = load_phase1b_dataset(eval_dir)
    eval_hashes = {it["prompt_sha256"] for it in eval_items}
    eval_uuids = {u.lower() for pr in eval_prompts.values() for u in UUID_RE.findall(pr)}

    # Cross-table UUID disjointness check across the 4 eval tables (using 128K superset of each table)
    table_uuid_sets: dict[str, set[str]] = {}
    for it in eval_items:
        if it["length_label"] == "128k" and it["query_tag"] == "q1":
            table_uuid_sets[it["table_id"]] = {
                u.lower() for u in UUID_RE.findall(eval_prompts[it["item_id"]])
            }
    t_ids = sorted(table_uuid_sets)
    cross_table_uuid_collisions = 0
    for i in range(len(t_ids)):
        for j in range(i + 1, len(t_ids)):
            cross_table_uuid_collisions += len(table_uuid_sets[t_ids[i]] & table_uuid_sets[t_ids[j]])

    assert len(pilot_hashes & forb_hashes) == 0
    assert len(eval_hashes & forb_hashes) == 0
    assert len(pilot_hashes & eval_hashes) == 0
    assert len(pilot_uuids & forb_uuids) == 0
    assert len(eval_uuids & forb_uuids) == 0
    assert len(pilot_uuids & eval_uuids) == 0
    assert cross_table_uuid_collisions == 0

    audit = {
        "schema_version": "retrieval_v3_phase1b_isolation_audit_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "audit_passed": True,
        "prior_files_checked": prior_counts,
        "prior_forbidden_prompt_hashes": len(forb_hashes),
        "prior_forbidden_uuids": len(forb_uuids),
        "pilot_unique_prompts": len(pilot_hashes),
        "pilot_unique_uuids": len(pilot_uuids),
        "eval_unique_prompts": len(eval_hashes),
        "eval_unique_uuids": len(eval_uuids),
        "collisions_with_prior": 0,
        "collisions_pilot_vs_eval": 0,
        "cross_table_uuid_collisions": cross_table_uuid_collisions,
        "v2_confirm_and_transfer_untouched": True,
        "pilot_meta": pilot_meta,
        "eval_meta": eval_meta,
    }
    write_new_json(base_dir / "phase1b_isolation_audit.json", audit)
    print(json.dumps({"pilot": pilot_meta["by_length"], "eval": eval_meta["by_length"]}, indent=2), flush=True)
    print(f"[DONE] Wrote {base_dir / 'phase1b_isolation_audit.json'}", flush=True)


if __name__ == "__main__":
    main()
