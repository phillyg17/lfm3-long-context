"""
Cross-split and v1-vs-v2 data isolation, source-concentration, and window-fit audit
(todo_benchmark_validation.md §2 & todo_compute_plan.md Mac-2a).
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lfm3_lc.provenance import sha256_file  # noqa: E402
from lfm3_lc.ruler_adapter import load_ruler_dataset  # noqa: E402


def _synthetic_binding_signature(it: dict[str, Any]) -> str | None:
    if it["task"] in {"qa_1", "qa_2"}:
        return None
    refs = "|".join(sorted(str(r).lower() for r in it["references"]))
    return f"{it['task']}::{refs}"


def audit_all_v2_splits(repo_root: Path = ROOT) -> dict[str, Any]:
    v2_root = repo_root / "data/validation_v2"
    alloc_path = v2_root / "qa_source_allocation.json"
    alloc = json.loads(alloc_path.read_text(encoding="utf-8"))

    v2_dirs = {
        "v2_timing": v2_root / "v2_timing_128k",
        "v2_cap_dev": v2_root / "v2_cap_dev_128k",
        "v2_screen": v2_root / "v2_screen_128k",
    }

    # Collect prior v1 fingerprints (prompt_sha256, synthetic bindings, item_ids) from all available local datasets & runs
    v1_prompt_hashes: set[str] = set()
    v1_synth_sigs: set[str] = set()
    v1_sources_checked: list[str] = []

    for ddir in (
        repo_root / "data/ruler/dev_16k",
        repo_root / "data/ruler/dev_32k_mk",
        v2_root / "modal_l4_pilot_128k",
    ):
        if (ddir / "items_manifest.jsonl").exists():
            v1_sources_checked.append(str(ddir.relative_to(repo_root)))
            for ln in (ddir / "items_manifest.jsonl").read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                v1_prompt_hashes.add(r["prompt_sha256"])
                sig = _synthetic_binding_signature(r)
                if sig:
                    v1_synth_sigs.add(sig)

    for run_dir in (
        repo_root / "results/dev/ruler_64k_think_off_cuda_v1",
        repo_root / "results/dev/ruler_128k_think_off_cuda_v1",
        repo_root / "results/confirm/ruler_64k_baseline_v1",
        repo_root / "results/confirm/ruler_128k_baseline_v1",
    ):
        resp_p = run_dir / "raw/responses.jsonl"
        grad_p = run_dir / "raw/graded.jsonl"
        if resp_p.exists() and grad_p.exists():
            v1_sources_checked.append(str(run_dir.relative_to(repo_root)))
            for ln in resp_p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    if r.get("prompt_sha256"):
                        v1_prompt_hashes.add(r["prompt_sha256"])
            for ln in grad_p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    g = json.loads(ln)
                    sig = _synthetic_binding_signature(g)
                    if sig:
                        v1_synth_sigs.add(sig)

    seen_item_ids: set[str] = set()
    seen_prompt_hashes: set[str] = set()
    seen_qids: set[str] = set()
    seen_source_groups: set[str] = set()
    seen_synth_sigs: set[str] = set()

    split_reports: dict[str, Any] = {}
    collisions: list[dict[str, Any]] = []

    for sname, sdir in v2_dirs.items():
        items, _, meta = load_ruler_dataset(sdir)
        max_in_tok = max(int(it["post_template_input_tokens"]) for it in items)
        min_in_tok = min(int(it["post_template_input_tokens"]) for it in items)
        max_window = int(meta.get("model_max_position_embeddings", 262144))

        s_qids: set[str] = set()
        s_groups: set[str] = set()
        qa1_groups: Counter[str] = Counter()
        qa2_groups: Counter[str] = Counter()

        for it in items:
            iid = it["item_id"]
            ph = it["prompt_sha256"]
            if iid in seen_item_ids:
                collisions.append({"type": "duplicate_item_id", "split": sname, "item_id": iid})
            seen_item_ids.add(iid)

            if ph in v1_prompt_hashes:
                collisions.append({"type": "v1_prompt_hash_overlap", "split": sname, "item_id": iid, "prompt_sha256": ph})
            if ph in seen_prompt_hashes:
                collisions.append({"type": "v2_cross_split_prompt_hash_overlap", "split": sname, "item_id": iid, "prompt_sha256": ph})
            seen_prompt_hashes.add(ph)

            sig = _synthetic_binding_signature(it)
            if sig:
                if sig in v1_synth_sigs:
                    collisions.append({"type": "v1_synthetic_binding_overlap", "split": sname, "item_id": iid, "sig": sig})
                if sig in seen_synth_sigs:
                    collisions.append({"type": "v2_synthetic_binding_overlap", "split": sname, "item_id": iid, "sig": sig})
                seen_synth_sigs.add(sig)

            if it.get("question_id"):
                qid = str(it["question_id"])
                if qid in seen_qids:
                    collisions.append({"type": "v2_question_id_overlap", "split": sname, "item_id": iid, "question_id": qid})
                s_qids.add(qid)
            if it.get("source_group"):
                sg = str(it["source_group"])
                if sg in seen_source_groups:
                    collisions.append({"type": "v2_source_group_overlap", "split": sname, "item_id": iid, "source_group": sg})
                s_groups.add(sg)
                if it["task"] == "qa_1":
                    qa1_groups[sg] += 1
                elif it["task"] == "qa_2":
                    qa2_groups[sg] += 1

        seen_qids |= s_qids
        seen_source_groups |= s_groups

        split_reports[sname] = {
            "dataset_dir": str(sdir.relative_to(repo_root)),
            "total_items": len(items),
            "tasks": sorted({it["task"] for it in items}),
            "items_manifest_sha256": meta["items_manifest_sha256"],
            "prompts_gz_sha256": meta["prompts_gz_sha256"],
            "min_post_template_input_tokens": min_in_tok,
            "max_post_template_input_tokens": max_in_tok,
            "fits_262144_with_4096_output": (max_in_tok + 4096) <= max_window,
            "qa_1_distinct_articles": len(qa1_groups),
            "qa_1_largest_article_share_pct": round(100.0 * max(qa1_groups.values()) / sum(qa1_groups.values()), 2) if qa1_groups else None,
            "qa_2_distinct_supporting_components": len(qa2_groups),
        }

    # Verify reserved v2_confirm & v2_transfer source groups are 100% untouched by generated splits
    reserved_groups = (
        {r["source_group"] for r in alloc["qa_1_squad"]["splits"]["v2_confirm"]}
        | {r["source_group"] for r in alloc["qa_2_hotpotqa"]["splits"]["v2_confirm"]}
        | {r["source_group"] for r in alloc["qa_2_hotpotqa"]["splits"]["v2_transfer"]}
    )
    reserved_overlap = sorted(reserved_groups & seen_source_groups)
    if reserved_overlap:
        collisions.append({"type": "reserved_confirm_or_transfer_overlap", "groups": reserved_overlap[:5]})

    report = {
        "schema_version": "v2_data_isolation_audit_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "qa_allocation_sha256": sha256_file(alloc_path),
        "v1_sources_checked": v1_sources_checked,
        "v1_prompt_hashes_checked_count": len(v1_prompt_hashes),
        "v1_synthetic_signatures_checked_count": len(v1_synth_sigs),
        "shared_background_corpora_disclosure": (
            "Paul Graham essays, English word lists, and SQuAD/HotpotQA distractor pools are shared "
            "background corpora across RULER splits by benchmark design; all target bindings, prompts, "
            "QA question IDs, SQuAD articles, and HotpotQA supporting-title components are strictly disjoint."
        ),
        "splits": split_reports,
        "reserved_v2_confirm_and_transfer_overlap_count": len(reserved_overlap),
        "collisions_found": collisions,
        "audit_passed": len(collisions) == 0,
    }
    out_p = v2_root / "data_isolation_audit.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if collisions:
        raise ValueError(f"Data isolation audit FAILED with {len(collisions)} collisions: {collisions[:3]}")
    return report


if __name__ == "__main__":
    print(json.dumps(audit_all_v2_splits(), indent=2), flush=True)
