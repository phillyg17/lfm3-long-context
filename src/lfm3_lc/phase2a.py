"""
Retrieval v3 Phase 2A: Paired 2x2 Decoding & Prefix Diagnostic at 32K.

Implements all core invariants of `todo_retrieval_phase2.md`:
  - Fresh isolated 32K (560-row) timing (seed 320000) and 4 development tables
    (seeds 320100-320103), reserving 320200-320299 for later confirmation.
  - Identical 560-row layout to Phase 1B 32K (two token-length-matched middle bindings
    at 0-based rows 276 and 284, 7 rows apart, counterbalanced across tables).
  - Strict collision rejection across v1, v2 (non-reserved), v3 Phase 1, and Phase 1B
    pilot & evaluation splits; reserved splits untouched.
  - Four arms:
      * A (baseline): temp=0.6, top_p=0.95, empty prefix
      * B: greedy argmax (do_sample=False), empty prefix
      * C: temp=0.6, top_p=0.95, literal 7-byte ASCII prefix `Answer:`
      * D: greedy argmax (do_sample=False), literal 7-byte ASCII prefix `Answer:`
  - Exact Latin-square arm rotation (ABCD, BCDA, CDAB, DABC), alternating first query
    across tables, reversed arm order on second query.
  - Hard RunPod $0.75 all-in budget cutoff gate.
  - Predeclared screening decision rule & sensitivity check (continuation-only vs
    full displayed answer).
"""

from __future__ import annotations

import gzip
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lfm3_lc.phase1b import (
    CORE_PAIR_SLOTS,
    CORE_ROWS,
    _draw_token_matched_uuid,
    _draw_unique_uuid,
    _verify_response_boundary,
    build_phase1b_span_layout,
    collect_all_prior_forbidden,
    first_distinguishing_token_index,
)
from lfm3_lc.provenance import sha256_file, sha256_text, write_new_json
from lfm3_lc.retrieval_v3 import (
    HEADER_TEXT,
    UUID_RE,
    _question_text,
    _row_text,
    derive_group_seed,
)

PHASE2A_N_ROWS = 560
PHASE2A_PAD_EACH_SIDE = (PHASE2A_N_ROWS - CORE_ROWS) // 2  # 140
PHASE2A_MIDDLE_SLOTS = (
    PHASE2A_PAD_EACH_SIDE + CORE_PAIR_SLOTS[0],
    PHASE2A_PAD_EACH_SIDE + CORE_PAIR_SLOTS[1],
)  # (276, 284) 0-based -> rows 277 and 285 1-based

PHASE2A_PREFIX_STR = "Answer:"
PHASE2A_PREFIX_BYTES = b"Answer:"
assert PHASE2A_PREFIX_STR.encode("ascii") == PHASE2A_PREFIX_BYTES and len(PHASE2A_PREFIX_BYTES) == 7

PHASE2A_ARMS: dict[str, dict[str, Any]] = {
    "A": {"arm": "A", "do_sample": True, "temperature": 0.6, "top_p": 0.95, "assistant_prefix": ""},
    "B": {"arm": "B", "do_sample": False, "temperature": 0.0, "top_p": 1.0, "assistant_prefix": ""},
    "C": {"arm": "C", "do_sample": True, "temperature": 0.6, "top_p": 0.95, "assistant_prefix": PHASE2A_PREFIX_STR},
    "D": {"arm": "D", "do_sample": False, "temperature": 0.0, "top_p": 1.0, "assistant_prefix": PHASE2A_PREFIX_STR},
}
ARM_ROTATIONS: tuple[tuple[str, str, str, str], ...] = (
    ("A", "B", "C", "D"),
    ("B", "C", "D", "A"),
    ("C", "D", "A", "B"),
    ("D", "A", "B", "C"),
)

RESERVED_CONFIRM_SEED_RANGE = range(320200, 320300)


def collect_phase2a_forbidden(root: Path) -> tuple[set[str], set[str], dict[str, int]]:
    """
    Collect ALL prior prompt hashes and UUIDs including v1, v2 (non-reserved),
    v3 Phase 1, AND Phase 1B pilot & evaluation splits. Never reads v2_confirm/v2_transfer.
    """
    forb_hashes, forb_uuids, counts = collect_all_prior_forbidden(root)
    p1b_files = [
        root / "data/retrieval_v3/phase1b/pilot_nested/prompts.jsonl.gz",
        root / "data/retrieval_v3/phase1b/eval_nested/prompts.jsonl.gz",
    ]
    for p in p1b_files:
        if not p.exists():
            raise FileNotFoundError(f"Expected Phase 1B isolation file missing: {p}")
        n_p = 0
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                forb_hashes.add(r["prompt_sha256"])
                n_p += 1
                for u in UUID_RE.findall(r["prompt"]):
                    forb_uuids.add(u.lower())
        counts[str(p.relative_to(root))] = n_p
    return forb_hashes, forb_uuids, counts


def build_phase2a_table_arm_schedule(table_index: int) -> dict[str, Any]:
    """
    Deterministic Latin-square arm rotation (ABCD, BCDA, CDAB, DABC), alternating first
    query across tables (`q1` on even tables, `q2` on odd tables), with reversed arm order
    on the second query.
    """
    first_arms = list(ARM_ROTATIONS[int(table_index) % 4])
    second_arms = list(reversed(first_arms))
    query_order = ["q1", "q2"] if (int(table_index) % 2 == 0) else ["q2", "q1"]
    arm_order_by_query = {
        query_order[0]: first_arms,
        query_order[1]: second_arms,
    }
    ordered_cells = [(q, arm) for q in query_order for arm in arm_order_by_query[q]]
    return {
        "table_index": int(table_index),
        "query_order": query_order,
        "arm_order_by_query": arm_order_by_query,
        "ordered_cells": ordered_cells,
    }


def build_rendered_arm_prompt(
    tokenizer: Any,
    raw_prompt: str,
    arm: str,
) -> dict[str, Any]:
    """
    Render `raw_prompt` with LFM3 chat template (`enable_thinking=False`) and append
    the exact 7 ASCII bytes `Answer:` immediately after `</think>` for arms C and D,
    without modifying the user message or reapplying the template.
    Strictly asserts rendered base tokens before the prefix are completely unchanged.
    """
    if arm not in PHASE2A_ARMS:
        raise ValueError(f"Unknown Phase 2A arm: {arm!r}")
    cfg = PHASE2A_ARMS[arm]
    prefix = cfg["assistant_prefix"]

    base_rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": raw_prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    expected_suffix = "<|im_start|>assistant\n<think></think>"
    if not base_rendered.endswith(expected_suffix):
        raise ValueError(f"Unexpected chat template suffix: {base_rendered[-50:]!r}")

    base_ids = [int(x) for x in tokenizer.encode(base_rendered, add_special_tokens=False)]
    prefix_ids = [int(x) for x in tokenizer.encode(prefix, add_special_tokens=False)] if prefix else []
    final_rendered = base_rendered + prefix
    final_ids = [int(x) for x in tokenizer.encode(final_rendered, add_special_tokens=False)]

    if final_ids[: len(base_ids)] != base_ids:
        raise ValueError(f"Prefix {prefix!r} mutated rendered input tokens before the prefix!")
    if final_ids[len(base_ids) :] != prefix_ids:
        raise ValueError(
            f"Prefix {prefix!r} boundary merge detected: tail {final_ids[len(base_ids):]} != {prefix_ids}"
        )

    return {
        "arm": arm,
        "base_rendered": base_rendered,
        "assistant_prefix": prefix,
        "assistant_prefix_ascii_bytes": list(prefix.encode("ascii")),
        "assistant_prefix_token_ids": prefix_ids,
        "rendered_with_prefix": final_rendered,
        "base_input_tokens": len(base_ids),
        "total_input_tokens": len(final_ids),
        "base_rendered_sha256": sha256_text(base_rendered),
        "rendered_with_prefix_sha256": sha256_text(final_rendered),
    }


def generate_phase2a_32k_dataset(
    *,
    tokenizer: Any,
    out_dir: Path,
    split_name: str,
    seeds: list[int],
    run_seed: int = 42,
    forbidden_uuids: set[str] | None = None,
    forbidden_prompt_hashes: set[str] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Generate fresh 32K (560-row) matched query-switch tables for Phase 2A."""
    for s in seeds:
        if int(s) in RESERVED_CONFIRM_SEED_RANGE:
            raise ValueError(f"Refusing to use reserved confirmation seed: {s}")
    if (out_dir / "dataset_meta.json").exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing Phase 2A dataset: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    used_uuids: set[str] = set(forbidden_uuids or set())
    forb_hashes: set[str] = set(forbidden_prompt_hashes or set())
    seen_prompt_hashes: set[str] = set()

    q_pre = "What is the special magic uuid for "
    q_suf = " mentioned in the provided text?"
    slot_a, slot_b = PHASE2A_MIDDLE_SLOTS

    items: list[dict[str, Any]] = []
    prompts: list[dict[str, Any]] = []

    for t_idx, gen_seed in enumerate(seeds):
        rng = random.Random(int(gen_seed))
        table_id = f"{split_name}_t{t_idx:03d}"
        base_group_id = f"{table_id}_32k"
        sampling_seed = derive_group_seed(base_group_id, run_seed=run_seed)
        sched = build_phase2a_table_arm_schedule(t_idx)

        # Draw matched key1/key2 and val1/val2
        key1 = _draw_unique_uuid(rng, used_uuids)
        key1_len = len(tokenizer.encode(key1, add_special_tokens=False))
        while len(tokenizer.encode(q_pre + key1 + q_suf, add_special_tokens=False)) != (
            len(tokenizer.encode(q_pre, add_special_tokens=False))
            + key1_len
            + len(tokenizer.encode(q_suf, add_special_tokens=False))
        ):
            key1 = _draw_unique_uuid(rng, used_uuids)
            key1_len = len(tokenizer.encode(key1, add_special_tokens=False))
        key2 = _draw_token_matched_uuid(
            rng, used_uuids, tokenizer, key1_len, context_prefix=q_pre, context_suffix=q_suf
        )

        val1 = _draw_unique_uuid(rng, used_uuids)
        val1_len = len(tokenizer.encode(val1, add_special_tokens=False))
        pref_tok_ids = tokenizer.encode(PHASE2A_PREFIX_STR, add_special_tokens=False)
        while tokenizer.encode(PHASE2A_PREFIX_STR + val1, add_special_tokens=False) != (
            pref_tok_ids + tokenizer.encode(val1, add_special_tokens=False)
        ):
            val1 = _draw_unique_uuid(rng, used_uuids)
            val1_len = len(tokenizer.encode(val1, add_special_tokens=False))
        val2 = _draw_token_matched_uuid(
            rng, used_uuids, tokenizer, val1_len, context_prefix=PHASE2A_PREFIX_STR
        )

        val1_ids = [int(x) for x in tokenizer.encode(val1, add_special_tokens=False)]
        val2_ids = [int(x) for x in tokenizer.encode(val2, add_special_tokens=False)]
        dist_idx = first_distinguishing_token_index(val1_ids, val2_ids)

        pair1_first = (t_idx % 2 == 0)
        rows: list[tuple[str, str]] = []
        for r in range(PHASE2A_N_ROWS):
            if r == slot_a:
                rows.append((key1, val1) if pair1_first else (key2, val2))
            elif r == slot_b:
                rows.append((key2, val2) if pair1_first else (key1, val1))
            else:
                rows.append((_draw_unique_uuid(rng, used_uuids), _draw_unique_uuid(rng, used_uuids)))

        all_u = [u for kv in rows for u in kv]
        if len(set(all_u)) != 2 * PHASE2A_N_ROWS:
            raise ValueError(f"Duplicate UUID inside {table_id}")

        p1_row_1based = (slot_a if pair1_first else slot_b) + 1
        p2_row_1based = (slot_b if pair1_first else slot_a) + 1
        body_text = HEADER_TEXT + "".join(_row_text(k, v) for k, v in rows)
        body_sha = sha256_text(body_text)

        built_pair: dict[str, dict[str, Any]] = {}
        for q_tag in ("q1", "q2"):
            if q_tag == "q1":
                q_key, gold_val, alt_key, alt_val = key1, val1, key2, val2
                req_row, alt_row = p1_row_1based, p2_row_1based
            else:
                q_key, gold_val, alt_key, alt_val = key2, val2, key1, val1
                req_row, alt_row = p2_row_1based, p1_row_1based

            raw_prompt = body_text + _question_text(q_key, variant="A")
            if raw_prompt.count(q_key) != 2 or raw_prompt.count(gold_val) != 1 or raw_prompt.count(alt_val) != 1:
                raise ValueError(f"Occurrence invariant failed on {base_group_id}_{q_tag}")

            p_hash = sha256_text(raw_prompt)
            if p_hash in forb_hashes or p_hash in seen_prompt_hashes:
                raise ValueError(f"Prompt hash collision on {base_group_id}_{q_tag}")
            seen_prompt_hashes.add(p_hash)

            # Verify both empty-prefix and `Answer:` prefix rendering and boundaries
            arm_a_rend = build_rendered_arm_prompt(tokenizer, raw_prompt, "A")
            arm_c_rend = build_rendered_arm_prompt(tokenizer, raw_prompt, "C")

            # Verify response boundary tokenization for both values under both prefixes
            _verify_response_boundary(tokenizer, arm_a_rend["rendered_with_prefix"], val1)
            _verify_response_boundary(tokenizer, arm_a_rend["rendered_with_prefix"], val2)
            _verify_response_boundary(tokenizer, arm_c_rend["rendered_with_prefix"], val1)
            _verify_response_boundary(tokenizer, arm_c_rend["rendered_with_prefix"], val2)

            layout = build_phase1b_span_layout(
                tokenizer=tokenizer,
                rendered_prompt=arm_a_rend["base_rendered"],
                rows=rows,
                requested_row_1based=req_row,
                alternate_row_1based=alt_row,
                query_key=q_key,
            )
            assert layout["input_tokens"] == arm_a_rend["base_input_tokens"]
            if arm_c_rend["total_input_tokens"] + 4096 > 262144:
                raise ValueError("Exceeds max context length")

            compact_spans = {k: v for k, v in layout.items() if k != "rows"}
            compact_spans["prefixed_input_tokens"] = arm_c_rend["total_input_tokens"]
            compact_spans["prefix_token_ids"] = arm_c_rend["assistant_prefix_token_ids"]
            compact_spans["distance_requested_to_query_tokens"] = int(
                layout["last_question_pos"] - layout["requested_value_span"][0]
            )
            item_id = f"{base_group_id}_{q_tag}"
            built_pair[q_tag] = {
                "item": {
                    "item_id": item_id,
                    "table_id": table_id,
                    "table_index": t_idx,
                    "length_label": "32k",
                    "base_group_id": base_group_id,
                    "query_tag": q_tag,
                    "query_order": sched["query_order"],
                    "arm_order": sched["arm_order_by_query"][q_tag],
                    "pair1_first_in_body": pair1_first,
                    "split": split_name,
                    "task": "niah_multikey_3",
                    "generator_seed": int(gen_seed),
                    "sampling_seed": int(sampling_seed),
                    "n_rows": PHASE2A_N_ROWS,
                    "pair1_row_1based": p1_row_1based,
                    "pair2_row_1based": p2_row_1based,
                    "requested_row_1based": req_row,
                    "alternate_row_1based": alt_row,
                    "target_row_1based": req_row,
                    "key1": key1,
                    "value1": val1,
                    "key2": key2,
                    "value2": val2,
                    "target_key": q_key,
                    "references": [gold_val],
                    "alternate_key": alt_key,
                    "alternate_value": alt_val,
                    "key_token_len": key1_len,
                    "value_token_len": val1_len,
                    "value1_token_ids": val1_ids,
                    "value2_token_ids": val2_ids,
                    "first_distinguishing_token_idx": dist_idx,
                    "first_row_1based": 1,
                    "current_first_key": rows[0][0],
                    "current_first_value": rows[0][1],
                    "orig_row1_key": rows[0][0],
                    "orig_row1_value": rows[0][1],
                    "orig_row75_key": rows[round(0.75 * (PHASE2A_N_ROWS - 1))][0],
                    "orig_row75_value": rows[round(0.75 * (PHASE2A_N_ROWS - 1))][1],
                    "body_sha256": body_sha,
                    "prompt_sha256": p_hash,
                    "base_rendered_sha256": arm_a_rend["base_rendered_sha256"],
                    "prefixed_rendered_sha256": arm_c_rend["rendered_with_prefix_sha256"],
                    "spans": compact_spans,
                },
                "prompt": {"item_id": item_id, "prompt_sha256": p_hash, "prompt": raw_prompt},
            }

        # Strict matched-pair invariant across q1 & q2 AND across both prefix conditions
        s1 = built_pair["q1"]["item"]["spans"]
        s2 = built_pair["q2"]["item"]["spans"]
        for field in (
            "input_tokens",
            "prefixed_input_tokens",
            "prefix_token_ids",
            "bos_header_span",
            "final_question_span",
            "query_key_span",
            "question_start",
            "last_question_pos",
            "last_prompt_pos",
        ):
            if s1[field] != s2[field]:
                raise ValueError(f"Matched q1/q2 mismatch on {base_group_id}.{field}: {s1[field]} != {s2[field]}")
        assert built_pair["q1"]["item"]["body_sha256"] == built_pair["q2"]["item"]["body_sha256"]

        for q_tag in ("q1", "q2"):
            items.append(built_pair[q_tag]["item"])
            prompts.append(built_pair[q_tag]["prompt"])

    man_p = out_dir / "items_manifest.jsonl"
    prm_p = out_dir / "prompts.jsonl.gz"
    meta_p = out_dir / "dataset_meta.json"
    with man_p.open("w", encoding="utf-8") as mf:
        for it in items:
            mf.write(json.dumps(it, ensure_ascii=False) + "\n")
    with gzip.open(prm_p, "wt", encoding="utf-8") as pf:
        for pr in prompts:
            pf.write(json.dumps(pr, ensure_ascii=False) + "\n")

    in_lens = [it["spans"]["input_tokens"] for it in items]
    pref_lens = [it["spans"]["prefixed_input_tokens"] for it in items]
    meta = {
        "schema_version": "retrieval_v3_phase2a_32k_dataset_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": split_name,
        "seeds": [int(s) for s in seeds],
        "n_tables": len(seeds),
        "n_rows": PHASE2A_N_ROWS,
        "middle_slots_0based": list(PHASE2A_MIDDLE_SLOTS),
        "run_seed": int(run_seed),
        "prefix_str": PHASE2A_PREFIX_STR,
        "prefix_ascii_bytes": list(PHASE2A_PREFIX_BYTES),
        "prefix_token_ids": items[0]["spans"]["prefix_token_ids"],
        "total_items": len(items),
        "total_cells_4arms": 4 * len(items),
        "base_input_tokens_min": min(in_lens),
        "base_input_tokens_max": max(in_lens),
        "base_input_tokens_mean": round(sum(in_lens) / len(in_lens), 1),
        "prefixed_input_tokens_min": min(pref_lens),
        "prefixed_input_tokens_max": max(pref_lens),
        "items_manifest_sha256": sha256_file(man_p),
        "prompts_gz_sha256": sha256_file(prm_p),
    }
    if overwrite and meta_p.exists():
        meta_p.unlink()
    write_new_json(meta_p, meta)
    return meta


def load_phase2a_dataset(dataset_dir: Path) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, Any]]:
    meta = json.loads((dataset_dir / "dataset_meta.json").read_text(encoding="utf-8"))
    man_p = dataset_dir / "items_manifest.jsonl"
    prm_p = dataset_dir / "prompts.jsonl.gz"
    if sha256_file(man_p) != meta["items_manifest_sha256"]:
        raise ValueError(f"items_manifest.jsonl SHA256 mismatch in {dataset_dir}")
    if sha256_file(prm_p) != meta["prompts_gz_sha256"]:
        raise ValueError(f"prompts.jsonl.gz SHA256 mismatch in {dataset_dir}")
    items = [json.loads(ln) for ln in man_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    prompts: dict[str, str] = {}
    with gzip.open(prm_p, "rt", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if sha256_text(r["prompt"]) != r["prompt_sha256"]:
                raise ValueError(f"Corrupt prompt hash on {r['item_id']}")
            prompts[r["item_id"]] = r["prompt"]
    for it in items:
        if it["item_id"] not in prompts or sha256_text(prompts[it["item_id"]]) != it["prompt_sha256"]:
            raise ValueError(f"Manifest/prompt mismatch on {it['item_id']}")
    return items, prompts, meta


# ---------------------------------------------------------------------------
# Hard $0.75 Phase 2A Budget & Cutoff Safeguard (Section 3)
# ---------------------------------------------------------------------------

def check_phase2a_budget_cutoff(
    *,
    authorized_limit_usd: float,
    all_in_usd_per_hr: float,
    elapsed_pod_seconds: float,
    projected_next_batch_seconds: float,
    export_buffer_seconds: float = 180.0,
    contingency_factor: float = 1.0,
) -> dict[str, Any]:
    """
    Fail-closed budget cutoff for Phase 2A RunPod execution under an owner-authorized ceiling
    (e.g. $0.75). Rejects launching a batch if elapsed + projected*contingency + export_buffer
    exceeds the authorized dollar limit.
    """
    if authorized_limit_usd <= 0.0 or all_in_usd_per_hr <= 0.0:
        raise ValueError("Budget limit and hourly rate must be positive")
    rate_per_sec = float(all_in_usd_per_hr) / 3600.0
    max_total_seconds = float(authorized_limit_usd) / rate_per_sec
    elapsed_usd = float(elapsed_pod_seconds) * rate_per_sec
    needed_seconds = float(projected_next_batch_seconds) * float(contingency_factor) + float(export_buffer_seconds)
    total_projected_seconds = float(elapsed_pod_seconds) + needed_seconds
    projected_total_usd = total_projected_seconds * rate_per_sec
    remaining_seconds_before_export = max(0.0, max_total_seconds - float(elapsed_pod_seconds) - float(export_buffer_seconds))
    allowed = projected_total_usd <= float(authorized_limit_usd) + 1e-9
    return {
        "allowed": bool(allowed),
        "authorized_limit_usd": round(float(authorized_limit_usd), 4),
        "all_in_usd_per_hr": round(float(all_in_usd_per_hr), 4),
        "elapsed_pod_seconds": round(float(elapsed_pod_seconds), 1),
        "elapsed_usd": round(elapsed_usd, 4),
        "projected_next_batch_seconds": round(float(projected_next_batch_seconds), 1),
        "export_buffer_seconds": round(float(export_buffer_seconds), 1),
        "contingency_factor": round(float(contingency_factor), 3),
        "projected_total_usd": round(projected_total_usd, 4),
        "remaining_usd": round(max(0.0, float(authorized_limit_usd) - elapsed_usd), 4),
        "max_total_seconds": round(max_total_seconds, 1),
        "remaining_work_seconds_before_export": round(remaining_seconds_before_export, 1),
    }


# ---------------------------------------------------------------------------
# Frozen Phase 2A Screening Rule (Section 4)
# ---------------------------------------------------------------------------

def evaluate_phase2a_screening_decision(
    *,
    arm_metrics: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """
    Evaluate the predeclared Phase 2A screening rule (todo_retrieval_phase2.md §4):
      An alternative in {B, C, D} qualifies for fresh confirmation iff:
        1. net_gain_over_A >= +2 (on primary continuation-only final_answer_correct_v1)
        2. n_tables_improved_over_A >= 2 (strictly more correct on >= 2 different tables)
        3. cap_hits <= A.cap_hits (no increase in cap hits)
        4. displayed_net_gain_over_A > 0 (positive gain persists on full displayed answer)
      Rank qualifying arms by:
        (1) higher net_gain_over_A
        (2) fewer item-level losses vs A
        (3) lower median latency
        (4) tie-break order B, C, D.
      Always report primary D - A contrast regardless of winner.
    """
    if not {"A", "B", "C", "D"}.issubset(arm_metrics.keys()):
        raise ValueError("arm_metrics must contain A, B, C, D")
    base = arm_metrics["A"]
    base_caps = int(base["cap_hits"])
    tie_rank = {"B": 0, "C": 1, "D": 2}

    checks: dict[str, dict[str, Any]] = {}
    qualifying: list[str] = []
    for arm in ("B", "C", "D"):
        m = arm_metrics[arm]
        c_gain = int(m["net_gain_vs_A"]) >= 2
        c_tables = int(m["tables_improved_vs_A"]) >= 2
        c_caps = int(m["cap_hits"]) <= base_caps
        c_disp = int(m["displayed_net_gain_vs_A"]) > 0
        ok = bool(c_gain and c_tables and c_caps and c_disp)
        checks[arm] = {
            "net_gain_vs_A": int(m["net_gain_vs_A"]),
            "tables_improved_vs_A": int(m["tables_improved_vs_A"]),
            "item_losses_vs_A": int(m["item_losses_vs_A"]),
            "cap_hits": int(m["cap_hits"]),
            "baseline_cap_hits": base_caps,
            "displayed_net_gain_vs_A": int(m["displayed_net_gain_vs_A"]),
            "median_latency_s": float(m["median_latency_s"]),
            "passes_net_gain_ge_2": c_gain,
            "passes_tables_ge_2": c_tables,
            "passes_no_cap_increase": c_caps,
            "passes_displayed_positive": c_disp,
            "qualifies": ok,
        }
        if ok:
            qualifying.append(arm)

    qualifying.sort(
        key=lambda a: (
            -checks[a]["net_gain_vs_A"],
            checks[a]["item_losses_vs_A"],
            checks[a]["median_latency_s"],
            tie_rank[a],
        )
    )
    winner = qualifying[0] if qualifying else None
    return {
        "primary_D_minus_A_net": int(arm_metrics["D"]["net_gain_vs_A"]),
        "primary_D_minus_A_displayed_net": int(arm_metrics["D"]["displayed_net_gain_vs_A"]),
        "qualifying_arms_ranked": qualifying,
        "selected_arm": winner,
        "decision": f"QUALIFY_ARM_{winner}_FOR_CONFIRMATION" if winner else "RETAIN_BASELINE_A",
        "per_arm_checks": checks,
    }
