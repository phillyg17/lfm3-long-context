#!/usr/bin/env python3
"""
Phase 1B Audit & Existing-Trace Analysis (Section A and Section B.1-B.2 of todo_retrieval_phase1b.md).

Read-only over all Phase 1 datasets, raw logs, scorers, probe v2 outputs, and prior summaries.
Writes derived audit outputs ONLY under `results/retrieval_v3/phase1b/audit/` and
`reports/retrieval_v3/phase1b/phase1_original_sha256.json`.
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_retrieval_v3_phase1 as p1_an
from lfm3_lc.provenance import checkpoint_manifest_hashes, sha256_file
from lfm3_lc.retrieval_v3 import (
    FROZEN_LAYER14_HEADS,
    UUID_RE,
    derive_group_seed,
    parse_prompt_rows,
)
from lfm3_lc.runner import GLOBAL_LAYERS

EXPECTED_FP = "877972c76376710f377f06b5"

# 14 artifact hashes listed in reports/retrieval_v3/phase1.md §8
PHASE1_REPORT_SECTION8_HASHES: list[tuple[str, str, str]] = [
    ("Locked Phase 1 protocol", "protocols/retrieval_v3_phase1_20261215.md", "6934d1560b9446d55bec94962444a1c291eedfcb458923a7d03640a467d468a0"),
    ("Probe v2 measurement addendum", "protocols/retrieval_v3_phase1_probe_v2.md", "a99c767c4ae59db4595601e42f1683773ce880e264c8e612568d116dfc5f5893"),
    ("Probe v2 span audit", "reports/retrieval_v3/probe_v2_span_audit.json", "614f6a3cc0904ce9d5b3556f915e9776fba03f8cfd51fd25afe0d78449cb5484"),
    ("Source-row CSV (204 scored rows)", "reports/retrieval_v3/phase1_source_rows.csv", "f5f19119325451f285df278101539641ccd50f7c309f4b9441ffb51d5676c48e"),
    ("Position & margin figure", "reports/retrieval_v3/figures/phase1_positions.png", "ad26e824d44b3a3dbc1004cf246343755b74fa3dd1d18ed03444601bed0c5669"),
    ("Phase 1 analysis summary JSON", "results/retrieval_v3/phase1_analysis_summary.json", "824a44d701fbe80fd684d4080de80834c5b6bede53d7f0fe3db06e5a17813095"),
    ("Per-head mechanistic diagnostics JSON", "results/retrieval_v3/phase1_mechanistic_diagnostics.json", "cbe4ed76d5f269e10bbac9286239aaa13f58558c814c4916458597f7d2263a3f"),
    ("Blinded raw-generation audit JSONL", "results/retrieval_v3/phase1_blinded_raw_audit.jsonl", "0a446e4ac28825b83be373e10932b101b9ea9c60e416e7234e72d1d10532583d"),
    ("Scheduled 6g Probe v2 medians CSV", "results/retrieval_v3/phase1_probe_v2/local/layer14_medians.csv", "3b1312659e33b85494d0efa5081a256d2415a72e4c872ecd191a3f94cfb7400f"),
    ("Full 16g Probe v2 medians CSV", "results/retrieval_v3/phase1_probe_v2_g16/local/layer14_medians.csv", "402953a198869b58e9ea50a9b7987a082e8675c1c6ab51b9a5ebfab4f5a08f6b"),
    ("Local 16K Batch 0 responses", "results/retrieval_v3/phase1_local_16k/batch_00_g00_07/raw/responses.jsonl", "75d6db43fecfac15ed8f565b79d48f38f04574857961a459be1268ce97be3cc4"),
    ("Local 16K Batch 1 responses", "results/retrieval_v3/phase1_local_16k/batch_01_g08_15_attempt02/raw/responses.jsonl", "76fc6b3b3b2fcdf7bcec7f2fa4cd3b527d2da99466f83d0c4eba643c3f1a47f6"),
    ("L4 128K shard_000 responses", "results/retrieval_v3/phase1_l4_128k/modal_l4/cap4096/shard_000/raw/responses.jsonl", "f96d15431c7679f3dde005fb74d7696f55c36966c5e68043704291d8dba05111"),
    ("L4 128K shard_001 responses", "results/retrieval_v3/phase1_l4_128k/modal_l4/cap4096/shard_001/raw/responses.jsonl", "ad4d4817e78ffeea185be147bfdb07ebb6476c5e9d1bc8fe22111980415ccdbe"),
]

# 11 frozen Phase 1 pins listed in protocols/retrieval_v3_phase1_20261215.md §4
PHASE1_PROTOCOL_SECTION4_PINS: list[tuple[str, str, str]] = [
    ("Local 16K items manifest", "data/retrieval_v3/phase1_local_16k/items_manifest.jsonl", "8e65d680702dc573cc3991749e820b7b5c4b15b66289a43ecf88d75725a0a80a"),
    ("Local 16K prompts", "data/retrieval_v3/phase1_local_16k/prompts.jsonl.gz", "6461d5bd9939ec4bfabd159dc64925f2d99fe477cc137376e5ff33df72b5b5a6"),
    ("L4 128K items manifest", "data/retrieval_v3/phase1_l4_128k/items_manifest.jsonl", "57698220ab43030be37763f0413fe4f1983318e9c75c9b898ab5149e0af110a7"),
    ("L4 128K prompts", "data/retrieval_v3/phase1_l4_128k/prompts.jsonl.gz", "468065106b79e00a647739461131bab92186d69e8263d23703d4e2e08b6fcb60"),
    ("L4 128K shards manifest", "data/retrieval_v3/shards_l4_128k/shards_manifest.json", "b04606901c592ff60284d2ce58a6a93e0e89298283eb828b7baad46134bfcd57"),
    ("Frozen scorer", "src/lfm3_lc/final_answer_scorer.py", "c799176e90043c4b0b0000d9c61c7b3cc867a9d2d0b3e20a90bb83ef32d69b23"),
    ("Phase 1 generator & classifier", "src/lfm3_lc/retrieval_v3.py", "35c0e4c5fe992e0fd8b957ae5e1207a7225dc3ff9e9df2cdda6aa2280efc615d"),
    ("v3 budget gate & ledger", "src/lfm3_lc/v3_budget.py", "1fd117aa4e96aa9b8952d831c2538e4ef881c050a8459ffd7d10c5bd7c892301"),
    ("Local & worker behavioral runner", "scripts/run_retrieval_v3_local.py", "9db537bf78301ab16a21f4f32070092614bed1ad3e21cea3d5500b65854c7867"),
    ("Modal L4 v3 shard runner", "scripts/modal_retrieval_v3.py", "3b4c324d0a19bc5d74f03a7c33876a91b7cc6021391760203b2a11fa51225794"),
    ("Streaming mechanistic probe runner", "scripts/run_retrieval_v3_probe.py", "44543206d6e46205153be64c5bfee98a2644a9b9c262d99a6bebbf8147849c16"),
]

PREDECESSOR_AND_EXTRA_PINS: list[tuple[str, str, str]] = [
    ("Predecessor confirmation_v1", "protocols/confirmation_v1.md", "741fd8a29534099a3615969b58da7095d843e43502e9186a82a239974032594c"),
    ("Predecessor output_budget_v2", "protocols/output_budget_v2.md", "fe08cea90a2a47d0592a7c19f2077a95e88a52916acb7d7fdc1185ed2273a1fb"),
    ("Predecessor benchmark_validation_v2", "protocols/benchmark_validation_v2.md", "9fa4dcb650608422ed299627cbb6807f9cd3e4da1ad83f93827e84795ffcd922"),
    ("Supplemental Probe v2 runner", "scripts/run_retrieval_v3_probe_v2.py", "0e7f400f201b13ec2599bd8390939230872095b9c0f3e30ad068347df23fdbbd"),
]


def verify_pin_list(entries: list[tuple[str, str, str]]) -> dict[str, Any]:
    rows = []
    mismatches = 0
    for label, rel, expected in entries:
        p = ROOT / rel
        actual = sha256_file(p) if p.is_file() else None
        ok = actual == expected
        if not ok:
            mismatches += 1
        rows.append({"label": label, "path": rel, "expected": expected, "actual": actual, "ok": ok})
    return {"n_total": len(rows), "n_ok": len(rows) - mismatches, "n_mismatches": mismatches, "items": rows}


def _round_opt(x: float | None, nd: int = 4) -> float | None:
    return None if x is None else round(float(x), nd)


def _median_opt(vals: list[float]) -> float | None:
    return round(float(statistics.median(vals)), 4) if vals else None


def main() -> None:
    out_dir = ROOT / "results/retrieval_v3/phase1b/audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir = ROOT / "reports/retrieval_v3/phase1b"
    rep_dir.mkdir(parents=True, exist_ok=True)

    # 1. Record original phase1.md SHA256
    orig_archive = rep_dir / "phase1_original_20261215.md"
    orig_sha = sha256_file(orig_archive)
    (rep_dir / "phase1_original_sha256.json").write_text(
        json.dumps(
            {
                "archived_path": "reports/retrieval_v3/phase1b/phase1_original_20261215.md",
                "source_path": "reports/retrieval_v3/phase1.md",
                "sha256": orig_sha,
                "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # 2. Verify all hashes & checkpoint fingerprint
    sec8_check = verify_pin_list(PHASE1_REPORT_SECTION8_HASHES)
    sec4_check = verify_pin_list(PHASE1_PROTOCOL_SECTION4_PINS)
    extra_check = verify_pin_list(PREDECESSOR_AND_EXTRA_PINS)
    ckpt = checkpoint_manifest_hashes(ROOT / "models/LFM3-1.7B")
    ckpt_ok = ckpt["checkpoint_fingerprint"] == EXPECTED_FP

    print(
        f"[HASH AUDIT] sec8={sec8_check['n_ok']}/{sec8_check['n_total']} "
        f"sec4={sec4_check['n_ok']}/{sec4_check['n_total']} "
        f"extra={extra_check['n_ok']}/{extra_check['n_total']} ckpt_ok={ckpt_ok}",
        flush=True,
    )
    if sec8_check["n_mismatches"] or sec4_check["n_mismatches"] or extra_check["n_mismatches"] or not ckpt_ok:
        raise RuntimeError("Hash/pin verification failed!")

    # 3. Load all 204 raw responses using verified loaders from analyze_retrieval_v3_phase1.py
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "models/LFM3-1.7B", local_files_only=True)
    raw_16k, items_16k, prompts_16k, meta_16k, info_16k = p1_an.load_verified_local_16k(
        ROOT / "data/retrieval_v3/phase1_local_16k",
        [
            ROOT / "results/retrieval_v3/phase1_local_16k/batch_00_g00_07",
            ROOT / "results/retrieval_v3/phase1_local_16k/batch_01_g08_15_attempt02",
        ],
    )
    raw_128k, items_128k, prompts_128k, meta_128k, info_128k = p1_an.load_verified_l4_128k(
        ROOT / "data/retrieval_v3/phase1_l4_128k",
        ROOT / "data/retrieval_v3/shards_l4_128k",
        ROOT / "results/retrieval_v3/phase1_l4_128k/modal_l4/cap4096",
    )

    # 4. Deep integrity check on seeds, prompt hashes, token IDs, decode consistency, and pairing
    integrity_errors: list[str] = []
    for split_name, raw_rows, items_by_id, prompts in (
        ("local_16k", raw_16k, items_16k, prompts_16k),
        ("l4_128k", raw_128k, items_128k, prompts_128k),
    ):
        for r in raw_rows:
            iid = r["item_id"]
            it = items_by_id[iid]
            exp_seed = derive_group_seed(it["base_group_id"], run_seed=42)
            if int(r["seed_used"]) != int(it["sampling_seed"]) or int(r["seed_used"]) != exp_seed:
                integrity_errors.append(f"{split_name}/{iid}/{r['arm']}: seed mismatch {r['seed_used']} vs {exp_seed}")
            if r["prompt_sha256"] != it["prompt_sha256"]:
                integrity_errors.append(f"{split_name}/{iid}/{r['arm']}: prompt hash mismatch")
            toks = r["generated_token_ids"]
            if len(toks) != int(r["output_tokens"]):
                integrity_errors.append(f"{split_name}/{iid}/{r['arm']}: token count {len(toks)} != {r['output_tokens']}")
            # Check rendered prompt input length matches recorded input_tokens
            if int(r["input_tokens"]) != int(it["spans"]["input_tokens"]):
                integrity_errors.append(f"{split_name}/{iid}/{r['arm']}: input_tokens {r['input_tokens']} != {it['spans']['input_tokens']}")
            dec = tokenizer.decode(toks, skip_special_tokens=True)
            if dec != r["raw_generation"]:
                # Also check with skip_special_tokens=False or trailing eos stripped
                dec_raw = tokenizer.decode(toks, skip_special_tokens=False)
                if r["raw_generation"] not in dec_raw and dec.strip() != r["raw_generation"].strip():
                    integrity_errors.append(f"{split_name}/{iid}/{r['arm']}: decode mismatch")

    print(f"[INTEGRITY] 204 rows checked, errors={len(integrity_errors)}", flush=True)
    if integrity_errors:
        print("Integrity errors:", integrity_errors[:10])

    # 5. Reproduce all 204 grades passing original prompt_text and compare against phase1_source_rows.csv
    scored_16k = p1_an.grade_split_rows(
        raw_rows=raw_16k,
        items_by_id=items_16k,
        prompts=prompts_16k,
        tokenizer=tokenizer,
        split_label="phase1_local_16k",
        device_label="mps",
    )
    scored_128k = p1_an.grade_split_rows(
        raw_rows=raw_128k,
        items_by_id=items_128k,
        prompts=prompts_128k,
        tokenizer=tokenizer,
        split_label="phase1_l4_128k",
        device_label="cuda",
    )
    all_scored = scored_16k + scored_128k
    assert len(all_scored) == 204

    # Compare against existing reports/retrieval_v3/phase1_source_rows.csv
    saved_csv_rows: dict[tuple[str, str], dict[str, str]] = {}
    with (ROOT / "reports/retrieval_v3/phase1_source_rows.csv").open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            saved_csv_rows[(row["item_id"], row["arm"])] = row

    csv_diffs: list[dict[str, Any]] = []
    check_cols = [
        "split", "device", "base_group_id", "variant", "sampling_seed",
        "input_tokens", "output_tokens", "hit_cap", "stop_reason",
        "final_answer_correct", "official_score", "strict_completion_score",
        "scorer_reason", "response_mode", "extracted_uuid",
        "uuid_source_kind", "uuid_source_row_1based", "uuid_base_identity",
        "matches_current_first_value", "matches_current_row75_value",
    ]
    for r in all_scored:
        saved = saved_csv_rows[(r["item_id"], r["arm"])]
        for col in check_cols:
            v_new = "" if r[col] is None else str(r[col])
            v_old = saved[col]
            if v_new != v_old:
                csv_diffs.append({"item_id": r["item_id"], "arm": r["arm"], "col": col, "new": v_new, "old": v_old})

    print(f"[GRADE REPRO] reproduced={len(all_scored)}/204, csv_diffs={len(csv_diffs)}", flush=True)

    # 6. Tabulate exact key & value mentions separately from final_answer_correct
    mention_rows: list[dict[str, Any]] = []
    for r in all_scored:
        items_map = items_16k if r["split"] == "phase1_local_16k" else items_128k
        prompts_map = prompts_16k if r["split"] == "phase1_local_16k" else prompts_128k
        it = items_map[r["item_id"]]
        raw_gen = r["_raw_generation"]
        raw_lo = raw_gen.lower()
        t_key = it["target_key"].lower()
        t_val = it["references"][0].lower()
        quotes_key = t_key in raw_lo
        quotes_val = t_val in raw_lo

        # Also check all UUIDs and UUID-like prefixes in 128K generations
        pairs, _ = parse_prompt_rows(prompts_map[r["item_id"]])
        mention_rows.append(
            {
                "split": r["split"],
                "item_id": r["item_id"],
                "base_group_id": r["base_group_id"],
                "variant": r["variant"],
                "arm": r["arm"],
                "final_answer_correct": r["final_answer_correct"],
                "response_mode": r["response_mode"],
                "hit_cap": r["hit_cap"],
                "uuid_source_kind": r["uuid_source_kind"],
                "uuid_source_row_1based": r["uuid_source_row_1based"],
                "quotes_target_key": quotes_key,
                "quotes_target_val": quotes_val,
                "n_uuids_mentioned": r["n_uuids_mentioned"],
                "target_key": t_key,
                "target_val": t_val,
                "target_row_1based": r["target_row_1based"],
                "output_tokens": r["output_tokens"],
            }
        )

    # Summarize mentions
    def _mention_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        n_corr = sum(x["final_answer_correct"] for x in rows)
        n_qkey = sum(1 for x in rows if x["quotes_target_key"])
        n_qval = sum(1 for x in rows if x["quotes_target_val"])
        corr_omit_key = sum(1 for x in rows if x["final_answer_correct"] == 1 and not x["quotes_target_key"])
        corr_with_key = sum(1 for x in rows if x["final_answer_correct"] == 1 and x["quotes_target_key"])
        wrong_with_key = sum(1 for x in rows if x["final_answer_correct"] == 0 and x["quotes_target_key"])
        wrong_with_val = sum(1 for x in rows if x["final_answer_correct"] == 0 and x["quotes_target_val"])
        return {
            "n": n,
            "n_correct": n_corr,
            "quotes_target_key": n_qkey,
            "quotes_target_val": n_qval,
            "correct_with_target_key": corr_with_key,
            "correct_omitting_target_key": corr_omit_key,
            "incorrect_with_target_key": wrong_with_key,
            "incorrect_with_target_val": wrong_with_val,
        }

    mention_audit = {
        "local_16k_all": _mention_summary([x for x in mention_rows if x["split"] == "phase1_local_16k"]),
        "local_16k_baseline": _mention_summary([x for x in mention_rows if x["split"] == "phase1_local_16k" and x["arm"] == "baseline"]),
        "local_16k_scaled": _mention_summary([x for x in mention_rows if x["split"] == "phase1_local_16k" and x["arm"] == "scaled"]),
        "l4_128k_all": _mention_summary([x for x in mention_rows if x["split"] == "phase1_l4_128k"]),
        "l4_128k_baseline": _mention_summary([x for x in mention_rows if x["split"] == "phase1_l4_128k" and x["arm"] == "baseline"]),
        "l4_128k_scaled": _mention_summary([x for x in mention_rows if x["split"] == "phase1_l4_128k" and x["arm"] == "scaled"]),
        "by_split_arm_variant": {},
    }
    for sp in ("phase1_local_16k", "phase1_l4_128k"):
        for arm in ("baseline", "scaled"):
            vars_in = sorted({x["variant"] for x in mention_rows if x["split"] == sp and x["arm"] == arm})
            for v in vars_in:
                sub = [x for x in mention_rows if x["split"] == sp and x["arm"] == arm and x["variant"] == v]
                mention_audit["by_split_arm_variant"][f"{sp}_{arm}_{v}"] = _mention_summary(sub)

    # Specific check: scaled phase1_l4_128k_g001_A
    g001_a_scaled = next(r for r in scored_128k if r["item_id"] == "phase1_l4_128k_g001_A" and r["arm"] == "scaled")
    g001_a_pairs, g001_a_qkey = parse_prompt_rows(prompts_128k["phase1_l4_128k_g001_A"])
    row1141 = g001_a_pairs[1140]
    row1929 = g001_a_pairs[1928]
    g001_a_raw = g001_a_scaled["_raw_generation"]
    g001_a_check = {
        "item_id": "phase1_l4_128k_g001_A",
        "arm": "scaled",
        "query_key": g001_a_qkey,
        "row_1141_1based": {"key": row1141[0], "value": row1141[1]},
        "row_1929_1based": {"key": row1929[0], "value": row1929[1]},
        "quotes_exact_requested_key": g001_a_qkey in g001_a_raw.lower(),
        "quotes_row1929_key": row1929[0] in g001_a_raw.lower(),
        "quotes_row1929_value": row1929[1] in g001_a_raw.lower(),
        "response_mode": g001_a_scaled["response_mode"],
        "final_answer_correct": g001_a_scaled["final_answer_correct"],
        "extracted_uuid": g001_a_scaled["extracted_uuid"],
        "output_tokens": g001_a_scaled["output_tokens"],
        "hit_cap": g001_a_scaled["hit_cap"],
        "raw_generation": g001_a_raw,
    }
    print(
        f"[128K g001_A scaled] quotes_key={g001_a_check['quotes_exact_requested_key']} "
        f"key={g001_a_qkey} row1929_key_in={g001_a_check['quotes_row1929_key']} "
        f"row1929_val_in={g001_a_check['quotes_row1929_value']}",
        flush=True,
    )
    print(
        f"[16K MENTIONS] correct_total={mention_audit['local_16k_all']['n_correct']} "
        f"omit_key={mention_audit['local_16k_all']['correct_omitting_target_key']} "
        f"(base={mention_audit['local_16k_baseline']['correct_omitting_target_key']}/{mention_audit['local_16k_baseline']['n_correct']}, "
        f"scaled={mention_audit['local_16k_scaled']['correct_omitting_target_key']}/{mention_audit['local_16k_scaled']['n_correct']})",
        flush=True,
    )

    # 7. Section B.1 & B.2: Load single 16-group Probe v2 source (`results/retrieval_v3/phase1_probe_v2_g16/local/`)
    probe_dir = ROOT / "results/retrieval_v3/phase1_probe_v2_g16/local"
    probe_records: dict[tuple[str, str], dict[str, Any]] = {}
    with (probe_dir / "probe_records.jsonl").open("r", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            rec = json.loads(ln)
            probe_records[(rec["item_id"], rec["arm"])] = rec

    # Also verify exact match with layer14_medians.csv
    medians_csv: dict[tuple[str, str, str], dict[str, float]] = {}
    with (probe_dir / "layer14_medians.csv").open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            medians_csv[(row["item_id"], row["arm"], row["role"])] = {
                k: float(row[k])
                for k in ("legacy_margin", "uuid_margin", "key_margin", "value_margin", "first_value_mass", "position75_value_mass")
            }

    scored_16k_by_key = {(r["item_id"], r["arm"]): r for r in scored_16k}
    groups_16k = sorted({r["base_group_id"] for r in scored_16k})
    span_audit = json.loads((ROOT / "reports/retrieval_v3/probe_v2_span_audit.json").read_text(encoding="utf-8"))
    b_shifts = span_audit["splits"]["phase1_local_16k"]["target_key_shift_tokens_vs_A"]["B"]

    # Helper: extract frozen Layer-14 medians and per-head competitor info for one pass & role
    def _extract_pass_role_stats(rec: dict[str, Any], role: str) -> dict[str, Any]:
        l14 = rec["telemetry_by_role"][role]["14"]
        f_heads = [l14[h] for h in FROZEN_LAYER14_HEADS]
        leg = [x["legacy"]["margin_target_vs_strongest_comp"]["total"] for x in f_heads]
        u_any = [x["uuid"]["comparisons"]["any"]["margin"]["total"] for x in f_heads]
        u_key = [x["uuid"]["comparisons"]["key"]["margin"]["total"] for x in f_heads]
        u_val = [x["uuid"]["comparisons"]["value"]["margin"]["total"] for x in f_heads]
        u_any_rot = [x["uuid"]["comparisons"]["any"]["margin"]["rot"] for x in f_heads]
        u_any_nope = [x["uuid"]["comparisons"]["any"]["margin"]["nope"] for x in f_heads]
        u_val_rot = [x["uuid"]["comparisons"]["value"]["margin"]["rot"] for x in f_heads]
        u_val_nope = [x["uuid"]["comparisons"]["value"]["margin"]["nope"] for x in f_heads]
        r1_vm = [x["uuid"]["landmarks"]["first"]["value"]["mass"] for x in f_heads]
        p75_vm = [x["uuid"]["landmarks"]["position75"]["value"]["mass"] for x in f_heads]
        tgt_vm = [x["uuid"]["landmarks"]["target"]["value"]["mass"] for x in f_heads]
        tgt_km = [x["uuid"]["landmarks"]["target"]["key"]["mass"] for x in f_heads]

        # Top competitor rows per head across frozen heads and all 16 heads
        frozen_comp = {}
        all16_comp = {}
        for pool in ("any", "key", "value"):
            frozen_comp[pool] = {
                str(x["head"]): {
                    "comp_row": int(x["uuid"]["comparisons"][pool]["competitor"]["row"]),
                    "comp_field": x["uuid"]["comparisons"][pool]["competitor"]["field"],
                    "margin_total": round(float(x["uuid"]["comparisons"][pool]["margin"]["total"]), 4),
                    "target_rank": int(x["uuid"]["comparisons"][pool]["target_rank"]),
                }
                for x in f_heads
            }
            all16_comp[pool] = {
                str(x["head"]): {
                    "comp_row": int(x["uuid"]["comparisons"][pool]["competitor"]["row"]),
                    "comp_field": x["uuid"]["comparisons"][pool]["competitor"]["field"],
                    "margin_total": round(float(x["uuid"]["comparisons"][pool]["margin"]["total"]), 4),
                    "target_rank": int(x["uuid"]["comparisons"][pool]["target_rank"]),
                }
                for x in l14
            }

        # Check all 6 global layers for strongest competitor row matches too
        all_layers_comp: dict[str, dict[str, dict[str, int]]] = {}
        for lyr in GLOBAL_LAYERS:
            ls = str(lyr)
            all_layers_comp[ls] = {}
            for pool in ("any", "key", "value"):
                all_layers_comp[ls][pool] = {
                    str(x["head"]): int(x["uuid"]["comparisons"][pool]["competitor"]["row"])
                    for x in rec["telemetry_by_role"][role][ls]
                }

        return {
            "legacy_margin": round(float(np.median(leg)), 6),
            "uuid_margin": round(float(np.median(u_any)), 6),
            "key_margin": round(float(np.median(u_key)), 6),
            "value_margin": round(float(np.median(u_val)), 6),
            "uuid_rot_margin": round(float(np.median(u_any_rot)), 6),
            "uuid_nope_margin": round(float(np.median(u_any_nope)), 6),
            "value_rot_margin": round(float(np.median(u_val_rot)), 6),
            "value_nope_margin": round(float(np.median(u_val_nope)), 6),
            "first_value_mass": round(float(np.median(r1_vm)), 8),
            "position75_value_mass": round(float(np.median(p75_vm)), 8),
            "target_value_mass": round(float(np.median(tgt_vm)), 8),
            "target_key_mass": round(float(np.median(tgt_km)), 8),
            "frozen_competitors": frozen_comp,
            "all16_competitors": all16_comp,
            "all_layers_comp_rows": all_layers_comp,
        }

    # Detailed 64-pass table joining behavioral outcome + Probe v2 metrics
    pass_rows: list[dict[str, Any]] = []
    sign_disagree_count = 0
    for arm in ("baseline", "scaled"):
        for g_idx, g in enumerate(groups_16k):
            for var in ("A", "B"):
                iid = f"{g}_{var}"
                sr = scored_16k_by_key[(iid, arm)]
                rec = probe_records[(iid, arm)]
                lq = _extract_pass_role_stats(rec, "last_question_pos")
                fa = _extract_pass_role_stats(rec, "first_answer_pred_pos")

                # Verify against layer14_medians.csv
                for role, st in (("last_question_pos", lq), ("first_answer_pred_pos", fa)):
                    csv_m = medians_csv[(iid, arm, role)]
                    for k in ("legacy_margin", "uuid_margin", "key_margin", "value_margin", "first_value_mass", "position75_value_mass"):
                        if abs(st[k] - csv_m[k]) > 1e-6:
                            raise RuntimeError(f"Median mismatch on {iid}/{arm}/{role}/{k}: {st[k]} vs {csv_m[k]}")

                if (lq["legacy_margin"] <= 0.0) != (lq["uuid_margin"] <= 0.0):
                    sign_disagree_count += 1

                # Join answer source row with per-head strongest competitor row
                ans_row = sr["uuid_source_row_1based"]
                ans_kind = sr["uuid_source_kind"]
                is_wrong_other_val = ans_kind in ("other_value", "first_value", "swap75_value")
                is_wrong_explicit_val = sr["response_mode"] == "explicit_answer" and is_wrong_other_val
                is_wrong_explicit_any = sr["response_mode"] == "explicit_answer" and sr["final_answer_correct"] == 0

                def _match_counts(stats: dict[str, Any], target_row: int | None) -> dict[str, Any]:
                    if target_row is None:
                        return {
                            "available": False,
                            "reason": "no_traceable_source_row",
                            "frozen_any_matches": None,
                            "frozen_value_matches": None,
                            "frozen_key_matches": None,
                            "all16_any_matches": None,
                            "all16_value_matches": None,
                            "all16_key_matches": None,
                            "frozen_any_matching_heads": [],
                            "frozen_value_matching_heads": [],
                            "all16_value_matching_heads": [],
                            "per_row_score_available": False,
                        }
                    # Note: Probe v2 only stores the top-1 competitor per head (and landmarks first/pos75/target/orig).
                    # For non-landmark rows that were NOT the top-1 competitor on a head, per-row score is unavailable!
                    f_any_h = [int(h) for h, d in stats["frozen_competitors"]["any"].items() if d["comp_row"] == target_row]
                    f_val_h = [int(h) for h, d in stats["frozen_competitors"]["value"].items() if d["comp_row"] == target_row]
                    f_key_h = [int(h) for h, d in stats["frozen_competitors"]["key"].items() if d["comp_row"] == target_row]
                    a_any_h = [int(h) for h, d in stats["all16_competitors"]["any"].items() if d["comp_row"] == target_row]
                    a_val_h = [int(h) for h, d in stats["all16_competitors"]["value"].items() if d["comp_row"] == target_row]
                    a_key_h = [int(h) for h, d in stats["all16_competitors"]["key"].items() if d["comp_row"] == target_row]
                    # Also check if any global layer had this row as top-1 competitor
                    layers_val_match = {
                        ls: [int(h) for h, rnum in d["value"].items() if rnum == target_row]
                        for ls, d in stats["all_layers_comp_rows"].items()
                    }
                    layers_any_match = {
                        ls: [int(h) for h, rnum in d["any"].items() if rnum == target_row]
                        for ls, d in stats["all_layers_comp_rows"].items()
                    }
                    # For non-matched heads, per-row logit/mass is unavailable unless target_row is a stored landmark
                    is_landmark = target_row in (1, 141, 210)
                    return {
                        "available": True,
                        "is_stored_landmark": is_landmark,
                        "frozen_any_matches": len(f_any_h),
                        "frozen_value_matches": len(f_val_h),
                        "frozen_key_matches": len(f_key_h),
                        "all16_any_matches": len(a_any_h),
                        "all16_value_matches": len(a_val_h),
                        "all16_key_matches": len(a_key_h),
                        "frozen_any_matching_heads": f_any_h,
                        "frozen_value_matching_heads": f_val_h,
                        "all16_value_matching_heads": a_val_h,
                        "all_layers_value_matching_heads": {k: v for k, v in layers_val_match.items() if v},
                        "all_layers_any_matching_heads": {k: v for k, v in layers_any_match.items() if v},
                        "unmatched_heads_per_row_score": "landmark_only" if is_landmark else "unavailable",
                    }

                pass_rows.append(
                    {
                        "item_id": iid,
                        "base_group_id": g,
                        "group_index": g_idx,
                        "variant": var,
                        "arm": arm,
                        "target_key_shift_vs_A": int(b_shifts[g_idx]) if var == "B" else 0,
                        "final_answer_correct": sr["final_answer_correct"],
                        "response_mode": sr["response_mode"],
                        "hit_cap": sr["hit_cap"],
                        "output_tokens": sr["output_tokens"],
                        "extracted_uuid": sr["extracted_uuid"],
                        "uuid_source_kind": ans_kind,
                        "uuid_source_row_1based": ans_row,
                        "is_wrong_explicit_any": is_wrong_explicit_any,
                        "is_wrong_explicit_other_val": is_wrong_explicit_val,
                        "lq_legacy_margin": lq["legacy_margin"],
                        "lq_uuid_margin": lq["uuid_margin"],
                        "lq_key_margin": lq["key_margin"],
                        "lq_value_margin": lq["value_margin"],
                        "lq_first_value_mass": lq["first_value_mass"],
                        "lq_pos75_value_mass": lq["position75_value_mass"],
                        "lq_target_value_mass": lq["target_value_mass"],
                        "fa_legacy_margin": fa["legacy_margin"],
                        "fa_uuid_margin": fa["uuid_margin"],
                        "fa_key_margin": fa["key_margin"],
                        "fa_value_margin": fa["value_margin"],
                        "fa_first_value_mass": fa["first_value_mass"],
                        "fa_pos75_value_mass": fa["position75_value_mass"],
                        "fa_target_value_mass": fa["target_value_mass"],
                        "lq_comp_match": _match_counts(lq, ans_row if ans_kind != "target_value" else None),
                        "fa_comp_match": _match_counts(fa, ans_row if ans_kind != "target_value" else None),
                        "lq_frozen_top_comp_rows_any": {h: d["comp_row"] for h, d in lq["frozen_competitors"]["any"].items()},
                        "lq_frozen_top_comp_rows_val": {h: d["comp_row"] for h, d in lq["frozen_competitors"]["value"].items()},
                    }
                )

    print(f"[PROBE V2] 64 passes verified against layer14_medians.csv; legacy vs uuid_any sign disagreements = {sign_disagree_count}/64", flush=True)

    # 8. Group-level A -> B comparison separately for baseline and scaled
    by_agv = {(r["arm"], r["base_group_id"], r["variant"]): r for r in pass_rows}
    ab_transitions: dict[str, list[dict[str, Any]]] = {"baseline": [], "scaled": []}
    for arm in ("baseline", "scaled"):
        for g_idx, g in enumerate(groups_16k):
            ra = by_agv[(arm, g, "A")]
            rb = by_agv[(arm, g, "B")]
            ca, cb = ra["final_answer_correct"], rb["final_answer_correct"]
            if ca == 1 and cb == 1:
                trans = "both_correct"
            elif ca == 1 and cb == 0:
                trans = "loss_A1_to_B0"
            elif ca == 0 and cb == 1:
                trans = "gain_A0_to_B1"
            else:
                trans = "both_incorrect"
            ab_transitions[arm].append(
                {
                    "base_group_id": g,
                    "group_index": g_idx,
                    "transition": trans,
                    "target_key_shift_B_vs_A": rb["target_key_shift_vs_A"],
                    "A_correct": ca,
                    "B_correct": cb,
                    "A_mode": ra["response_mode"],
                    "B_mode": rb["response_mode"],
                    "A_source_kind": ra["uuid_source_kind"],
                    "B_source_kind": rb["uuid_source_kind"],
                    "A_source_row": ra["uuid_source_row_1based"],
                    "B_source_row": rb["uuid_source_row_1based"],
                    "A_hit_cap": ra["hit_cap"],
                    "B_hit_cap": rb["hit_cap"],
                    "lq_uuid_margin_A": ra["lq_uuid_margin"],
                    "lq_uuid_margin_B": rb["lq_uuid_margin"],
                    "lq_uuid_margin_diff": round(rb["lq_uuid_margin"] - ra["lq_uuid_margin"], 6),
                    "lq_key_margin_A": ra["lq_key_margin"],
                    "lq_key_margin_B": rb["lq_key_margin"],
                    "lq_key_margin_diff": round(rb["lq_key_margin"] - ra["lq_key_margin"], 6),
                    "lq_value_margin_A": ra["lq_value_margin"],
                    "lq_value_margin_B": rb["lq_value_margin"],
                    "lq_value_margin_diff": round(rb["lq_value_margin"] - ra["lq_value_margin"], 6),
                    "lq_value_sign_flip_pos_to_nonpos": bool(ra["lq_value_margin"] > 0 and rb["lq_value_margin"] <= 0),
                    "lq_value_sign_flip_any": bool((ra["lq_value_margin"] > 0) != (rb["lq_value_margin"] > 0)),
                    "fa_uuid_margin_A": ra["fa_uuid_margin"],
                    "fa_uuid_margin_B": rb["fa_uuid_margin"],
                    "fa_key_margin_A": ra["fa_key_margin"],
                    "fa_key_margin_B": rb["fa_key_margin"],
                    "fa_value_margin_A": ra["fa_value_margin"],
                    "fa_value_margin_B": rb["fa_value_margin"],
                    "fa_first_val_mass_A": ra["fa_first_value_mass"],
                    "fa_first_val_mass_B": rb["fa_first_value_mass"],
                    "fa_first_val_mass_diff": round(rb["fa_first_value_mass"] - ra["fa_first_value_mass"], 8),
                    "lq_first_val_mass_A": ra["lq_first_value_mass"],
                    "lq_first_val_mass_B": rb["lq_first_value_mass"],
                    "lq_first_val_mass_diff": round(rb["lq_first_value_mass"] - ra["lq_first_value_mass"], 8),
                }
            )

    # 9. Detailed breakdown of explicit wrong answers: separate wrong OTHER VALUES vs key echoes vs other keys vs fabricated vs ambiguous vs cap
    def _categorize_ab_errors(arm: str) -> dict[str, Any]:
        sub = [r for r in pass_rows if r["arm"] == arm]
        incorrect = [r for r in sub if r["final_answer_correct"] == 0]
        by_cat = defaultdict(list)
        for r in incorrect:
            mode = r["response_mode"]
            sk = r["uuid_source_kind"]
            if mode == "cap_hit_unclosed":
                cat = "cap_hit"
            elif mode == "ambiguous_conflict":
                cat = "ambiguous_conflict"
            elif mode == "explicit_answer":
                if sk in ("other_value", "first_value", "swap75_value"):
                    cat = "explicit_wrong_value_other_row"
                elif sk == "query_key":
                    cat = "explicit_query_key_echo"
                elif sk in ("other_key", "first_key", "swap75_key"):
                    cat = "explicit_other_key"
                elif sk == "absent_uuid":
                    cat = "explicit_fabricated_uuid"
                else:
                    cat = f"explicit_{sk}"
            else:
                cat = f"other_mode_{mode}"
            by_cat[cat].append(r)

        def _summ(rows: list[dict[str, Any]]) -> dict[str, Any]:
            grps = sorted({x["base_group_id"] for x in rows})
            # Group-level: a group is nonpositive if ANY of its error passes in this subset is nonpositive,
            # and also report group-mean / worst-pass so both conventions are transparent.
            by_g = defaultdict(list)
            for x in rows:
                by_g[x["base_group_id"]].append(x)
            return {
                "n_passes": len(rows),
                "n_groups": len(grps),
                "items": [x["item_id"] for x in rows],
                "groups": grps,
                "lq_legacy_nonpos_passes": sum(1 for x in rows if x["lq_legacy_margin"] <= 0),
                "lq_uuid_any_nonpos_passes": sum(1 for x in rows if x["lq_uuid_margin"] <= 0),
                "lq_key_nonpos_passes": sum(1 for x in rows if x["lq_key_margin"] <= 0),
                "lq_val_nonpos_passes": sum(1 for x in rows if x["lq_value_margin"] <= 0),
                "lq_legacy_nonpos_groups_anypass": sum(1 for g, xs in by_g.items() if any(x["lq_legacy_margin"] <= 0 for x in xs)),
                "lq_uuid_any_nonpos_groups_anypass": sum(1 for g, xs in by_g.items() if any(x["lq_uuid_margin"] <= 0 for x in xs)),
                "lq_key_nonpos_groups_anypass": sum(1 for g, xs in by_g.items() if any(x["lq_key_margin"] <= 0 for x in xs)),
                "lq_val_nonpos_groups_anypass": sum(1 for g, xs in by_g.items() if any(x["lq_value_margin"] <= 0 for x in xs)),
                "lq_uuid_any_median": _median_opt([x["lq_uuid_margin"] for x in rows]),
                "lq_key_median": _median_opt([x["lq_key_margin"] for x in rows]),
                "lq_val_median": _median_opt([x["lq_value_margin"] for x in rows]),
                "fa_uuid_any_median": _median_opt([x["fa_uuid_margin"] for x in rows]),
                "fa_key_median": _median_opt([x["fa_key_margin"] for x in rows]),
                "fa_val_median": _median_opt([x["fa_value_margin"] for x in rows]),
            }

        res = {
            "all_incorrect": _summ(incorrect),
            "all_explicit_wrong": _summ([x for x in incorrect if x["response_mode"] == "explicit_answer"]),
            "by_category": {k: _summ(v) for k, v in sorted(by_cat.items())},
        }
        return res

    # Summarize transition subsets (7 baseline losses, 7 baseline both_correct, 2 baseline both_incorrect, etc.)
    def _transition_summary(arm: str) -> dict[str, Any]:
        trs = ab_transitions[arm]
        by_t = defaultdict(list)
        for t in trs:
            by_t[t["transition"]].append(t)
        out = {}
        for tname, rows in sorted(by_t.items()):
            out[tname] = {
                "n_groups": len(rows),
                "groups": [r["base_group_id"] for r in rows],
                "B_cap_hits": sum(1 for r in rows if r["B_hit_cap"]),
                "B_modes": dict(Counter(r["B_mode"] for r in rows)),
                "B_source_kinds": dict(Counter(r["B_source_kind"] for r in rows)),
                "lq_key_margin_A_med": _median_opt([r["lq_key_margin_A"] for r in rows]),
                "lq_key_margin_B_med": _median_opt([r["lq_key_margin_B"] for r in rows]),
                "lq_val_margin_A_med": _median_opt([r["lq_value_margin_A"] for r in rows]),
                "lq_val_margin_B_med": _median_opt([r["lq_value_margin_B"] for r in rows]),
                "lq_uuid_margin_A_med": _median_opt([r["lq_uuid_margin_A"] for r in rows]),
                "lq_uuid_margin_B_med": _median_opt([r["lq_uuid_margin_B"] for r in rows]),
                "lq_val_pos_to_nonpos_flips": sum(1 for r in rows if r["lq_value_sign_flip_pos_to_nonpos"]),
                "lq_val_any_sign_flips": sum(1 for r in rows if r["lq_value_sign_flip_any"]),
                "fa_key_margin_A_med": _median_opt([r["fa_key_margin_A"] for r in rows]),
                "fa_key_margin_B_med": _median_opt([r["fa_key_margin_B"] for r in rows]),
                "fa_val_margin_A_med": _median_opt([r["fa_value_margin_A"] for r in rows]),
                "fa_val_margin_B_med": _median_opt([r["fa_value_margin_B"] for r in rows]),
                "fa_uuid_margin_A_med": _median_opt([r["fa_uuid_margin_A"] for r in rows]),
                "fa_uuid_margin_B_med": _median_opt([r["fa_uuid_margin_B"] for r in rows]),
                "fa_first_val_mass_A_med": _median_opt([r["fa_first_val_mass_A"] for r in rows]),
                "fa_first_val_mass_B_med": _median_opt([r["fa_first_val_mass_B"] for r in rows]),
                "fa_first_val_mass_increased_count": sum(1 for r in rows if r["fa_first_val_mass_B"] > r["fa_first_val_mass_A"]),
                "lq_first_val_mass_A_med": _median_opt([r["lq_first_val_mass_A"] for r in rows]),
                "lq_first_val_mass_B_med": _median_opt([r["lq_first_val_mass_B"] for r in rows]),
                "lq_first_val_mass_increased_count": sum(1 for r in rows if r["lq_first_val_mass_B"] > r["lq_first_val_mass_A"]),
            }
        return out

    # Also summarize first_value_mass on CORRECT vs INCORRECT passes at last_question_pos and first_answer_pred_pos
    first_mass_by_outcome = {}
    for arm in ("baseline", "scaled"):
        corr = [r for r in pass_rows if r["arm"] == arm and r["final_answer_correct"] == 1]
        inc = [r for r in pass_rows if r["arm"] == arm and r["final_answer_correct"] == 0]
        first_mass_by_outcome[arm] = {
            "correct_n": len(corr),
            "incorrect_n": len(inc),
            "correct_lq_first_val_mass_med": _median_opt([r["lq_first_value_mass"] for r in corr]),
            "incorrect_lq_first_val_mass_med": _median_opt([r["lq_first_value_mass"] for r in inc]),
            "correct_fa_first_val_mass_med": _median_opt([r["fa_first_value_mass"] for r in corr]),
            "incorrect_fa_first_val_mass_med": _median_opt([r["fa_first_value_mass"] for r in inc]),
            "correct_fa_first_gt_lq_first_count": sum(1 for r in corr if r["fa_first_value_mass"] > r["lq_first_value_mass"]),
            "incorrect_fa_first_gt_lq_first_count": sum(1 for r in inc if r["fa_first_value_mass"] > r["lq_first_value_mass"]),
            "correct_lq_val_margin_med": _median_opt([r["lq_value_margin"] for r in corr]),
            "incorrect_lq_val_margin_med": _median_opt([r["lq_value_margin"] for r in inc]),
            "correct_fa_val_margin_med": _median_opt([r["fa_value_margin"] for r in corr]),
            "incorrect_fa_val_margin_med": _median_opt([r["fa_value_margin"] for r in inc]),
        }

    # Summarize top-competitor vs actual wrong value returned
    comp_match_summary = {}
    for arm in ("baseline", "scaled"):
        wrong_vals = [r for r in pass_rows if r["arm"] == arm and r["is_wrong_explicit_other_val"]]
        wrong_all_exp = [r for r in pass_rows if r["arm"] == arm and r["is_wrong_explicit_any"]]
        comp_match_summary[arm] = {
            "n_explicit_wrong_other_val_passes": len(wrong_vals),
            "n_explicit_wrong_other_val_groups": len({r["base_group_id"] for r in wrong_vals}),
            "lq_any_frozen_hit_passes": sum(1 for r in wrong_vals if (r["lq_comp_match"]["frozen_any_matches"] or 0) > 0),
            "lq_val_frozen_hit_passes": sum(1 for r in wrong_vals if (r["lq_comp_match"]["frozen_value_matches"] or 0) > 0),
            "lq_val_all16_hit_passes": sum(1 for r in wrong_vals if (r["lq_comp_match"]["all16_value_matches"] or 0) > 0),
            "fa_val_frozen_hit_passes": sum(1 for r in wrong_vals if (r["fa_comp_match"]["frozen_value_matches"] or 0) > 0),
            "fa_val_all16_hit_passes": sum(1 for r in wrong_vals if (r["fa_comp_match"]["all16_value_matches"] or 0) > 0),
            "wrong_other_val_details": [
                {
                    "item_id": r["item_id"],
                    "returned_row": r["uuid_source_row_1based"],
                    "uuid_source_kind": r["uuid_source_kind"],
                    "lq_uuid_margin": r["lq_uuid_margin"],
                    "lq_key_margin": r["lq_key_margin"],
                    "lq_value_margin": r["lq_value_margin"],
                    "lq_comp_match": r["lq_comp_match"],
                    "fa_comp_match": r["fa_comp_match"],
                }
                for r in wrong_vals
            ],
            "all_explicit_wrong_details": [
                {
                    "item_id": r["item_id"],
                    "returned_row": r["uuid_source_row_1based"],
                    "uuid_source_kind": r["uuid_source_kind"],
                    "lq_uuid_margin": r["lq_uuid_margin"],
                    "lq_key_margin": r["lq_key_margin"],
                    "lq_value_margin": r["lq_value_margin"],
                    "lq_comp_match": r["lq_comp_match"],
                }
                for r in wrong_all_exp
            ],
        }

    # Check ledger vs billing snapshot
    ledger = json.loads((ROOT / "results/retrieval_v3/ledger.json").read_text(encoding="utf-8"))
    last_sync = ledger["billing_reconciliations"][-1]
    v3_billed_apps = {k: v for k, v in last_sync["apps"].items() if "lfm3-retrieval-v3" in k}
    ledger_audit = {
        "estimated_wall_total_usd": ledger["cumulative_v3_estimated_usd"],
        "estimated_completed_usd": ledger["spend_breakdown_usd"]["completed_usd"],
        "estimated_failed_usd": ledger["spend_breakdown_usd"]["failed_or_interrupted_usd"],
        "last_billing_snapshot_utc": last_sync["synced_at_utc"],
        "last_billing_snapshot_stage": last_sync["stage"],
        "last_billing_snapshot_monthly_total_usd": last_sync["monthly_total_billed_usd"],
        "last_billing_snapshot_remaining_promo_usd": last_sync["verified_remaining_promo_usd"],
        "last_billing_snapshot_v3_apps_sum_usd": round(sum(v3_billed_apps.values()), 6),
        "last_billing_snapshot_v3_apps": v3_billed_apps,
    }

    report_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "original_phase1_report_sha256": orig_sha,
        "hash_verification": {
            "section8_14_artifacts": sec8_check,
            "protocol_section4_11_pins": sec4_check,
            "predecessor_and_probe_v2": extra_check,
            "checkpoint_fingerprint": ckpt["checkpoint_fingerprint"],
            "checkpoint_ok": ckpt_ok,
        },
        "integrity_errors": integrity_errors,
        "grade_reproduction": {
            "n_reproduced": len(all_scored),
            "n_csv_diffs": len(csv_diffs),
            "csv_diffs": csv_diffs[:20],
        },
        "mention_audit": mention_audit,
        "l4_128k_g001_A_scaled_audit": g001_a_check,
        "probe_v2_sign_disagreements_of_64": sign_disagree_count,
        "error_category_breakdown": {
            "baseline": _categorize_ab_errors("baseline"),
            "scaled": _categorize_ab_errors("scaled"),
        },
        "ab_transitions_summary": {
            "baseline": _transition_summary("baseline"),
            "scaled": _transition_summary("scaled"),
        },
        "ab_transitions_per_group": ab_transitions,
        "first_mass_by_outcome": first_mass_by_outcome,
        "competitor_match_summary": comp_match_summary,
        "ledger_audit": ledger_audit,
    }

    (out_dir / "phase1_audit_and_traces.json").write_text(
        json.dumps(report_payload, indent=2) + "\n", encoding="utf-8"
    )

    # Save CSV of all 204 mentions & 64 A/B trace passes
    with (out_dir / "phase1_mentions_204.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(mention_rows[0].keys()))
        w.writeheader()
        w.writerows(mention_rows)

    flat_pass_fields = [
        "item_id", "base_group_id", "group_index", "variant", "arm", "target_key_shift_vs_A",
        "final_answer_correct", "response_mode", "hit_cap", "output_tokens",
        "extracted_uuid", "uuid_source_kind", "uuid_source_row_1based",
        "is_wrong_explicit_any", "is_wrong_explicit_other_val",
        "lq_legacy_margin", "lq_uuid_margin", "lq_key_margin", "lq_value_margin",
        "lq_first_value_mass", "lq_pos75_value_mass", "lq_target_value_mass",
        "fa_legacy_margin", "fa_uuid_margin", "fa_key_margin", "fa_value_margin",
        "fa_first_value_mass", "fa_pos75_value_mass", "fa_target_value_mass",
    ]
    with (out_dir / "phase1_ab_traces_64.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=flat_pass_fields)
        w.writeheader()
        for r in pass_rows:
            w.writerow({k: r[k] for k in flat_pass_fields})

    print(f"[DONE] Wrote {out_dir / 'phase1_audit_and_traces.json'}", flush=True)


if __name__ == "__main__":
    main()
