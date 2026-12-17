#!/usr/bin/env python3
"""
Generate Phase 2A isolated 32K (560-row) timing (seed 320000) and 4 development tables
(seeds 320100-320103), verifying zero collisions against v1, v2 (non-reserved),
v3 Phase 1, and Phase 1B pilot & evaluation datasets.
Reserves seeds 320200-320299 and leaves v2_confirm / v2_transfer completely untouched.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lfm3_lc.phase2a import (  # noqa: E402
    collect_phase2a_forbidden,
    generate_phase2a_32k_dataset,
    load_phase2a_dataset,
)
from lfm3_lc.provenance import write_new_json  # noqa: E402
from lfm3_lc.retrieval_v3 import UUID_RE  # noqa: E402


def main() -> None:
    tok = AutoTokenizer.from_pretrained(str(ROOT / "models/LFM3-1.7B"), local_files_only=True)
    forb_hashes, forb_uuids, prior_counts = collect_phase2a_forbidden(ROOT)
    print(
        f"[PHASE 2A ISOLATION] Loaded {len(forb_hashes)} prior prompt hashes and {len(forb_uuids)} prior UUIDs "
        f"across {len(prior_counts)} prior files (incl. Phase 1B pilot & eval; v2_confirm & v2_transfer untouched).",
        flush=True,
    )

    base_dir = ROOT / "data/retrieval_v3/phase2a"
    base_dir.mkdir(parents=True, exist_ok=True)

    # 1. Separate timing table (seed 320000)
    timing_dir = base_dir / "timing_32k"
    timing_meta = generate_phase2a_32k_dataset(
        tokenizer=tok,
        out_dir=timing_dir,
        split_name="phase2a_timing",
        seeds=[320000],
        run_seed=42,
        forbidden_uuids=forb_uuids,
        forbidden_prompt_hashes=forb_hashes,
        overwrite=False,
    )
    t_items, t_prompts, _ = load_phase2a_dataset(timing_dir)
    t_hashes = {it["prompt_sha256"] for it in t_items}
    t_uuids = {u.lower() for pr in t_prompts.values() for u in UUID_RE.findall(pr)}

    # 2. Four fresh 32K development tables (seeds 320100-320103)
    dev_dir = base_dir / "dev_32k"
    dev_meta = generate_phase2a_32k_dataset(
        tokenizer=tok,
        out_dir=dev_dir,
        split_name="phase2a_dev",
        seeds=[320100, 320101, 320102, 320103],
        run_seed=42,
        forbidden_uuids=forb_uuids | t_uuids,
        forbidden_prompt_hashes=forb_hashes | t_hashes,
        overwrite=False,
    )
    d_items, d_prompts, _ = load_phase2a_dataset(dev_dir)
    d_hashes = {it["prompt_sha256"] for it in d_items}
    d_uuids = {u.lower() for pr in d_prompts.values() for u in UUID_RE.findall(pr)}

    # Cross-table UUID disjointness across the 4 dev tables
    table_uuids: dict[str, set[str]] = {}
    for it in d_items:
        if it["query_tag"] == "q1":
            table_uuids[it["table_id"]] = {u.lower() for u in UUID_RE.findall(d_prompts[it["item_id"]])}
    tids = sorted(table_uuids)
    cross_table_collisions = sum(
        len(table_uuids[tids[i]] & table_uuids[tids[j]])
        for i in range(len(tids))
        for j in range(i + 1, len(tids))
    )

    assert len(t_hashes & forb_hashes) == 0
    assert len(d_hashes & forb_hashes) == 0
    assert len(t_hashes & d_hashes) == 0
    assert len(t_uuids & forb_uuids) == 0
    assert len(d_uuids & forb_uuids) == 0
    assert len(t_uuids & d_uuids) == 0
    assert cross_table_collisions == 0

    audit = {
        "schema_version": "retrieval_v3_phase2a_isolation_audit_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "audit_passed": True,
        "prior_files_checked": prior_counts,
        "prior_forbidden_prompt_hashes": len(forb_hashes),
        "prior_forbidden_uuids": len(forb_uuids),
        "timing_unique_prompts": len(t_hashes),
        "timing_unique_uuids": len(t_uuids),
        "dev_unique_prompts": len(d_hashes),
        "dev_unique_uuids": len(d_uuids),
        "collisions_with_prior": 0,
        "collisions_timing_vs_dev": 0,
        "cross_table_uuid_collisions": cross_table_collisions,
        "reserved_confirm_seeds_untouched": "320200-320299",
        "v2_confirm_and_transfer_untouched": True,
        "timing_meta": timing_meta,
        "dev_meta": dev_meta,
    }
    write_new_json(base_dir / "phase2a_isolation_audit.json", audit)
    print(json.dumps({"timing": timing_meta, "dev": dev_meta}, indent=2), flush=True)
    print(f"[DONE] Wrote {base_dir / 'phase2a_isolation_audit.json'}", flush=True)


if __name__ == "__main__":
    main()
