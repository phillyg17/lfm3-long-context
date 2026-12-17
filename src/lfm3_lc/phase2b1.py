"""
Retrieval v3 Phase 2B.1: Background Replication, Competing-Record Density Curve,
Structured Non-Hex Control, and Optional Layer-14 Streaming Attention Probe.

Implements all design, scoring, probing, budget, and decision invariants of
`todo_retrieval_phase2b1.md`:
  - 8 conditions at matched 64K budget:
      `mid_0`, `mid_140`, `mid_280`, `mid_560`, `mid_1118`, `mid_structured`, `far_0`, `far_1118`
  - Uses exact manifest order (never regroups by condition) with 4 crossed
    `(pair1_first_in_body, first_query)` combinations and group-shared `derive_group_seed(..., 42)`.
  - Priority-aware offline grading using frozen `final_answer_correct_v1` (never modifying it):
      * Correct target takes strict priority over first-row labels (critical when
        `requested_row_1based == 1` in `mid_0`/`far_0`/`mid_structured`).
      * Exact lookup of structured non-hex identifier copies against saved prompt records.
      * Distinguishes gold mentions followed by explicit wrong answer vs. cap hit vs. absent final.
  - All-record-value token span mapping (valid hex UUIDs AND 1,118 non-hex structured records)
    and zero-perturbation Layer-14 streaming attention probe on frozen heads `(15, 12, 9, 2, 5, 14)`
    with full causal softmax normalization and full-vocab logit parity check (`<= 1e-4`, identical top-1).
  - Pre-table + pre-scoring budget gate with 25% contingency on remaining work + export + shutdown buffer.
  - Predeclared Phase 2B.1 replication & middle density trend decision rule.
"""

from __future__ import annotations

import contextlib
import re
from bisect import bisect_left, bisect_right
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lfm3_lc.final_answer_scorer import score_final_answer_item
from lfm3_lc.mechanistic import chunked_prefill_with_cache, decompose_qk_logits
from lfm3_lc.phase2b import compute_candidate_prefix_gaps, evaluate_phase2b_table_prefixes
from lfm3_lc.retrieval_v3 import (
    FROZEN_LAYER14_HEADS,
    HEADER_TEXT,
    UUID_RE,
    _question_text,
    derive_group_seed,
)
from lfm3_lc.runner import get_global_attention_layer_indices

PHASE2B1_CONDITIONS: tuple[str, ...] = (
    "mid_0",
    "mid_140",
    "mid_280",
    "mid_560",
    "mid_1118",
    "mid_structured",
    "far_0",
    "far_1118",
)
PHASE2B1_MIDDLE_CONDITIONS: tuple[str, ...] = (
    "mid_0",
    "mid_140",
    "mid_280",
    "mid_560",
    "mid_1118",
    "mid_structured",
)
PHASE2B1_DENSITY_ORDER: tuple[str, ...] = (
    "mid_0",
    "mid_140",
    "mid_280",
    "mid_560",
    "mid_1118",
)

# Matches BOTH valid hex UUID rows AND structured non-hex rows (exact 8-4-4-4-12 lowercase alnum shape)
RECORD_LINE_RE = re.compile(
    r"One of the special magic uuids for ([0-9a-z]{8}-[0-9a-z]{4}-[0-9a-z]{4}-[0-9a-z]{4}-[0-9a-z]{12}) "
    r"is: ([0-9a-z]{8}-[0-9a-z]{4}-[0-9a-z]{4}-[0-9a-z]{4}-[0-9a-z]{12})\.",
    re.IGNORECASE,
)
UUID_SHAPED_RE = re.compile(
    r"\b[0-9a-z]{8}-[0-9a-z]{4}-[0-9a-z]{4}-[0-9a-z]{4}-[0-9a-z]{12}\b",
    re.IGNORECASE,
)


def parse_all_prompt_records(prompt_text: str) -> list[dict[str, Any]]:
    """
    Parse every `One of the special magic uuids for <K> is: <V>.` line in `prompt_text`,
    distinguishing valid hex UUID rows from structured non-hex rows.
    """
    records: list[dict[str, Any]] = []
    valid_idx = 0
    for slot_1based, m in enumerate(RECORD_LINE_RE.finditer(prompt_text), 1):
        k_str, v_str = m.group(1), m.group(2)
        is_hex = bool(UUID_RE.fullmatch(k_str) and UUID_RE.fullmatch(v_str))
        if is_hex:
            valid_idx += 1
        records.append(
            {
                "record_index_1based": slot_1based,
                "valid_uuid_row_1based": valid_idx if is_hex else None,
                "is_valid_hex_uuid": is_hex,
                "key": k_str,
                "value": v_str,
                "key_span_char": [m.start(1), m.end(1)],
                "value_span_char": [m.start(2), m.end(2)],
                "line_span_char": [m.start(0), m.end(0)],
            }
        )
    return records


def build_phase2b1_manifest_schedule(
    items: list[dict[str, Any]],
    *,
    require_four_crossed_combos: bool = True,
) -> list[tuple[str, list[dict[str, Any]]]]:
    """
    Validate and group Phase 2B.1 items strictly in manifest order by table (never regrouping
    by condition!). Verifies:
      - Exact 16 items per table (8 conditions x 2 queries), preserving exact manifest order.
      - Group-shared sampling seed equals `derive_group_seed(base_group_id, 42)` on every item.
      - Reversed condition order on second query.
      - When `require_four_crossed_combos=True` (dev_64k), all 4 `(pair1_first_in_body, first_query)`
        combinations occur exactly once across the 4 tables.
    """
    by_table: dict[str, list[dict[str, Any]]] = {}
    table_order: list[str] = []
    for it in items:
        tid = it["table_id"]
        if tid not in by_table:
            by_table[tid] = []
            table_order.append(tid)
        by_table[tid].append(it)

    combos: set[tuple[bool, str]] = set()
    schedule: list[tuple[str, list[dict[str, Any]]]] = []
    for tid in table_order:
        grp = by_table[tid]
        if len(grp) != 16:
            raise ValueError(f"Expected 16 items for table {tid}, got {len(grp)}")
        expected_seed = derive_group_seed(grp[0]["base_group_id"], run_seed=42)
        q_ord = list(grp[0]["query_order"])
        if set(q_ord) != {"q1", "q2"}:
            raise ValueError(f"Invalid query_order on {tid}: {q_ord}")
        combos.add((bool(grp[0]["pair1_first_in_body"]), q_ord[0]))

        first_half = grp[:8]
        second_half = grp[8:]
        if [x["query_tag"] for x in first_half] != [q_ord[0]] * 8:
            raise ValueError(f"Manifest order does not match first query on {tid}")
        if [x["query_tag"] for x in second_half] != [q_ord[1]] * 8:
            raise ValueError(f"Manifest order does not match second query on {tid}")
        c1 = [x["condition"] for x in first_half]
        c2 = [x["condition"] for x in second_half]
        if set(c1) != set(PHASE2B1_CONDITIONS) or c2 != list(reversed(c1)):
            raise ValueError(f"Condition order invalid or not reversed on second query for {tid}")

        for it in grp:
            if int(it["sampling_seed"]) != expected_seed:
                raise ValueError(
                    f"Sampling seed mismatch on {it['item_id']}: {it['sampling_seed']} != {expected_seed}"
                )
            if it["condition_order"] != (c1 if it["query_tag"] == q_ord[0] else c2):
                raise ValueError(f"condition_order field mismatch on {it['item_id']}")

        schedule.append((tid, grp))

    if require_four_crossed_combos:
        if len(schedule) != 4 or len(combos) != 4:
            raise ValueError(
                f"Expected 4 tables with all 4 crossed (pair1_first, first_query) combos, got {len(schedule)} tables / {combos}"
            )
    return schedule


# ---------------------------------------------------------------------------
# Priority-Aware Offline Grading & Structured Non-Hex Detection (§2 & §4)
# ---------------------------------------------------------------------------

def _detect_response_mode(raw_generation: str, hit_cap: bool, extracted_uuid: str | None, nonhex_id: str | None) -> str:
    if hit_cap:
        return "cap_hit_unclosed"
    final_part = raw_generation.rsplit("</think>", 1)[-1].strip() if "</think>" in raw_generation else raw_generation.strip()
    lo = final_part.lower()
    clar_re = re.compile(
        r"\b(clarify|clarification|which uuid|provide more|please specify|don't have enough|not able to spot|"
        r"not seeing|couldn't find|could not find|cannot find|not mentioned|missing from|please share)\b",
        re.IGNORECASE,
    )
    if extracted_uuid is not None:
        if clar_re.search(lo):
            return "clarification_with_guess"
        return "explicit_answer"
    if nonhex_id is not None:
        return "structured_nonhex_copy"
    if clar_re.search(lo):
        return "clarification_request"
    return "no_uuid_prose"


def grade_phase2b1_item_offline(
    *,
    raw_generation: str,
    hit_cap: bool,
    stop_reason: str,
    item_meta: dict[str, Any],
    prompt_text: str,
) -> dict[str, Any]:
    """
    Grade one Phase 2B.1 continuation strictly offline with frozen `final_answer_correct_v1`
    (extracting before accessing references, never modifying `final_answer_scorer.py`).

    Implements all §2 critical scoring rules:
      - Correct target takes strict priority over first-row labels (critical when the
        first valid UUID in `mid_0`/`far_0`/`mid_structured` IS the target!).
      - Detects exact copies of structured non-hex record keys/values separately.
      - Validates `mid_structured` body contains exactly 4 valid hex UUIDs & 1,120 record lines.
      - Separates gold mentions followed by explicit wrong answer vs. cap hit vs. absent final.
    """
    body_text = prompt_text.removesuffix(_question_text(item_meta["target_key"], variant="A"))
    records = parse_all_prompt_records(body_text)
    if item_meta["condition"] == "mid_structured":
        if len(UUID_RE.findall(body_text)) != 4 or len(records) != 1120:
            raise ValueError(
                f"Structured control invariant failed on {item_meta['item_id']}: "
                f"uuids={len(UUID_RE.findall(body_text))}, records={len(records)}"
            )

    valid_val_to_row: dict[str, int] = {}
    valid_key_to_row: dict[str, int] = {}
    nonhex_val_to_slot: dict[str, int] = {}
    nonhex_key_to_slot: dict[str, int] = {}
    for rec in records:
        k_lo, v_lo = rec["key"].lower(), rec["value"].lower()
        if rec["is_valid_hex_uuid"]:
            assert rec["valid_uuid_row_1based"] is not None
            valid_key_to_row[k_lo] = int(rec["valid_uuid_row_1based"])
            valid_val_to_row[v_lo] = int(rec["valid_uuid_row_1based"])
        else:
            nonhex_key_to_slot[k_lo] = int(rec["record_index_1based"])
            nonhex_val_to_slot[v_lo] = int(rec["record_index_1based"])

    # Frozen reference-blind scorer
    g = score_final_answer_item(
        raw_generation=raw_generation,
        task="niah_multikey_3",
        references=item_meta["references"],
        hit_cap=bool(hit_cap),
        thinking_requested=False,
        template_opened_think=False,
        prompt_text=prompt_text,
    )
    fac = int(g["final_answer_correct"])
    raw_norm = g.get("normalized_answer")
    conflict_list: list[str] | None = None
    if isinstance(raw_norm, str) and raw_norm.strip():
        extracted_uuid: str | None = raw_norm.strip()
    elif isinstance(raw_norm, list):
        strs = [str(x).strip() for x in raw_norm if isinstance(x, str) and x.strip()]
        if len(strs) == 1:
            extracted_uuid = strs[0]
        else:
            extracted_uuid = None
            conflict_list = strs
    else:
        extracted_uuid = None
    reason = str(g["reason"])

    # Check for structured non-hex copies or malformed UUID-shaped IDs in final answer text
    final_part = (
        raw_generation.rsplit("</think>", 1)[-1].strip()
        if "</think>" in raw_generation
        else raw_generation.strip()
    )
    shaped_matches = UUID_SHAPED_RE.findall(final_part)
    nonhex_matches = [m for m in shaped_matches if not UUID_RE.fullmatch(m)]
    nonhex_extracted_id: str | None = None
    nonhex_kind: str | None = None
    nonhex_slot: int | None = None
    if not hit_cap and nonhex_matches:
        # Prefer the LAST non-hex UUID-shaped token in final_part matching a prompt structured record
        for cand in reversed(nonhex_matches):
            c_lo = cand.lower()
            if c_lo in nonhex_val_to_slot:
                nonhex_extracted_id = cand
                nonhex_kind = "structured_nonhex_value"
                nonhex_slot = nonhex_val_to_slot[c_lo]
                break
            if c_lo in nonhex_key_to_slot:
                nonhex_extracted_id = cand
                nonhex_kind = "structured_nonhex_key"
                nonhex_slot = nonhex_key_to_slot[c_lo]
                break
        if nonhex_extracted_id is None:
            nonhex_extracted_id = nonhex_matches[-1]
            nonhex_kind = "malformed_nonhex_id"
            nonhex_slot = None

    target_val = item_meta["references"][0].lower()
    target_key = item_meta["target_key"].lower()
    alt_val = item_meta["alternate_value"].lower()
    alt_key = item_meta["alternate_key"].lower()
    first_val = item_meta["current_first_value"].lower()
    first_key = item_meta["current_first_key"].lower()

    source_kind: str
    source_row_1based: int | None = None
    is_first_valid_row_target = bool(int(item_meta["requested_row_1based"]) == 1)

    if hit_cap:
        source_kind = "cap_hit"
    elif extracted_uuid is not None:
        ext_lo = extracted_uuid.lower()
        # STRICT PRIORITY: target_value ALWAYS precedes first_value!
        if ext_lo == target_val:
            source_kind = "target_value"
            source_row_1based = int(item_meta["requested_row_1based"])
        elif ext_lo == alt_val:
            source_kind = "alternate_value"
            source_row_1based = int(item_meta["alternate_row_1based"])
        elif ext_lo == target_key:
            source_kind = "query_key"
            source_row_1based = int(item_meta["requested_row_1based"])
        elif ext_lo == alt_key:
            source_kind = "alternate_key"
            source_row_1based = int(item_meta["alternate_row_1based"])
        elif ext_lo == first_val:
            source_kind = "first_value"
            source_row_1based = 1
        elif ext_lo == first_key:
            source_kind = "first_key"
            source_row_1based = 1
        elif ext_lo in valid_val_to_row:
            source_kind = "other_value"
            source_row_1based = valid_val_to_row[ext_lo]
        elif ext_lo in valid_key_to_row:
            source_kind = "other_key"
            source_row_1based = valid_key_to_row[ext_lo]
        else:
            source_kind = "absent_uuid"
            source_row_1based = None
    elif nonhex_kind is not None:
        source_kind = nonhex_kind
        source_row_1based = nonhex_slot
    elif conflict_list is not None:
        source_kind = "unresolved_conflict_multi_uuid"
        source_row_1based = None
    else:
        source_kind = "none"
        source_row_1based = None

    raw_lo = raw_generation.lower()
    mentions_gold_val = target_val in raw_lo
    mentions_gold_key = target_key in raw_lo
    mentions_alt_val = alt_val in raw_lo

    # Mutually exclusive failure categories when gold value was mentioned in raw_generation (§4)
    has_explicit_final_wrong = bool(
        (not hit_cap) and (fac == 0) and (extracted_uuid is not None or nonhex_extracted_id is not None)
    )
    gold_mention_then_explicit_wrong = bool(mentions_gold_val and has_explicit_final_wrong)
    gold_mention_then_cap = bool(mentions_gold_val and hit_cap)
    gold_mention_then_absent_final = bool(
        mentions_gold_val and (not hit_cap) and (fac == 0) and (extracted_uuid is None) and (nonhex_extracted_id is None)
    )

    response_mode = (
        "unresolved_conflict"
        if (not hit_cap and conflict_list is not None and extracted_uuid is None)
        else _detect_response_mode(raw_generation, hit_cap, extracted_uuid, nonhex_extracted_id)
    )

    return {
        "final_answer_correct": fac,
        "official_score": float(g["official_score"]),
        "strict_completion_score": float(g["strict_completion_score"]),
        "scorer_reason": reason,
        "response_mode": response_mode,
        "extracted_uuid": extracted_uuid,
        "nonhex_extracted_id": nonhex_extracted_id,
        "source_kind": source_kind,
        "source_row_1based": source_row_1based,
        "is_first_valid_row_target": is_first_valid_row_target,
        "first_value_error": bool(source_kind == "first_value"),
        "alternate_value_error": bool(source_kind == "alternate_value"),
        "key_echo_error": bool(source_kind == "query_key"),
        "structured_nonhex_copy_error": bool(source_kind in ("structured_nonhex_value", "structured_nonhex_key")),
        "malformed_or_absent_id_error": bool(source_kind in ("absent_uuid", "malformed_nonhex_id")),
        "mentions_gold_val": mentions_gold_val,
        "mentions_gold_key": mentions_gold_key,
        "mentions_alt_val": mentions_alt_val,
        "gold_mention_then_explicit_wrong": gold_mention_then_explicit_wrong,
        "gold_mention_then_cap": gold_mention_then_cap,
        "gold_mention_then_absent_final": gold_mention_then_absent_final,
    }


# ---------------------------------------------------------------------------
# All-Record-Value Span Mapping & Layer-14 Streaming Attention Probe (§3.4)
# ---------------------------------------------------------------------------

def build_phase2b1_all_record_layout(
    *,
    tokenizer: Any,
    rendered_prompt: str,
    item_meta: dict[str, Any],
) -> dict[str, Any]:
    """
    Map EVERY record line's key & value in `rendered_prompt` strictly preceding `question_start`
    — including BOTH valid hex UUID rows AND structured non-hex rows in `mid_structured` —
    to exact half-open token spans for Layer-14 attention probing.
    """
    enc = tokenizer(rendered_prompt, add_special_tokens=False, return_offsets_mapping=True)
    input_ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    starts, ends = zip(*offsets)
    n_tok = len(input_ids)
    if any(x > y for x, y in zip(ends, starts[1:])):
        raise ValueError("Non-monotonic tokenizer offsets in rendered prompt")

    def _id_interval(a: int, b: int) -> list[int]:
        lo, hi = bisect_right(ends, a), bisect_left(starts, b)
        if (
            lo >= hi
            or starts[lo] > a
            or ends[hi - 1] < b
            or rendered_prompt[starts[lo] : a].strip()
            or rendered_prompt[b : ends[hi - 1]].strip()
            or any(x < y for x, y in zip(ends[lo : hi - 1], starts[lo + 1 : hi]))
        ):
            raise ValueError(f"Cannot cleanly isolate identifier span [{a}, {b})")
        return [int(lo), int(hi)]

    header_start = rendered_prompt.index(HEADER_TEXT)
    body_start = header_start + len(HEADER_TEXT)
    q_text = _question_text(item_meta["target_key"], variant="A")
    q_char_start = rendered_prompt.index(q_text, body_start)

    body_slice = rendered_prompt[body_start:q_char_start]
    raw_records = parse_all_prompt_records(body_slice)
    expected_records = int(item_meta["n_total_uuid_rows"]) + int(item_meta.get("n_structured_rows", 0))
    if len(raw_records) != expected_records:
        raise ValueError(
            f"Record count mismatch on {item_meta['item_id']}: parsed {len(raw_records)} != expected {expected_records}"
        )

    sp = item_meta["spans"]
    if n_tok != int(sp["input_tokens"]):
        raise ValueError(f"Rendered token mismatch on {item_meta['item_id']}: {n_tok} != {sp['input_tokens']}")

    req_key_lo = item_meta["target_key"].lower()
    req_val_lo = item_meta["references"][0].lower()
    alt_key_lo = item_meta["alternate_key"].lower()
    alt_val_lo = item_meta["alternate_value"].lower()

    mapped_records: list[dict[str, Any]] = []
    req_rec_idx = None
    alt_rec_idx = None
    for rec in raw_records:
        k_tok = _id_interval(body_start + rec["key_span_char"][0], body_start + rec["key_span_char"][1])
        v_tok = _id_interval(body_start + rec["value_span_char"][0], body_start + rec["value_span_char"][1])
        is_req = rec["key"].lower() == req_key_lo and rec["value"].lower() == req_val_lo
        is_alt = rec["key"].lower() == alt_key_lo and rec["value"].lower() == alt_val_lo
        if is_req:
            req_rec_idx = rec["record_index_1based"]
            if k_tok != sp["requested_key_span"] or v_tok != sp["requested_value_span"]:
                raise ValueError(f"Requested span mismatch on {item_meta['item_id']}")
        if is_alt:
            alt_rec_idx = rec["record_index_1based"]
            if k_tok != sp["alternate_key_span"] or v_tok != sp["alternate_value_span"]:
                raise ValueError(f"Alternate span mismatch on {item_meta['item_id']}")
        mapped_records.append(
            {
                "record_index_1based": int(rec["record_index_1based"]),
                "is_valid_hex_uuid": bool(rec["is_valid_hex_uuid"]),
                "key_span": k_tok,
                "value_span": v_tok,
            }
        )

    if req_rec_idx is None or alt_rec_idx is None:
        raise ValueError(f"Could not locate requested/alternate records on {item_meta['item_id']}")

    return {
        "item_id": item_meta["item_id"],
        "input_tokens": n_tok,
        "bos_header_span": list(sp["bos_header_span"]),
        "final_question_span": list(sp["final_question_span"]),
        "query_key_span": list(sp["query_key_span"]),
        "question_start": int(sp["question_start"]),
        "last_question_pos": int(sp["last_question_pos"]),
        "last_prompt_pos": int(sp["last_prompt_pos"]),
        "requested_record_index": int(req_rec_idx),
        "alternate_record_index": int(alt_rec_idx),
        "n_records": len(mapped_records),
        "n_competitor_records": len(mapped_records) - 1,
        "records": mapped_records,
    }


def measure_phase2b1_layer14_row(
    *,
    logits_total: torch.Tensor,
    logits_rot: torch.Tensor,
    logits_nope: torch.Tensor,
    layout: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Compute full-causal-softmax Layer-14 attention metrics over ALL record values
    (including non-hex fields in `mid_structured`) at one query position.
    """
    a = logits_total.detach().float().cpu().numpy()
    rot = logits_rot.detach().float().cpu().numpy()
    nope = logits_nope.detach().float().cpu().numpy()
    if (
        a.ndim != 2
        or rot.shape != a.shape
        or nope.shape != a.shape
        or not np.isfinite(a).all()
        or not np.allclose(rot + nope, a, atol=1e-4)
    ):
        raise ValueError("Inconsistent Layer-14 QK decomposition")

    H, K = a.shape
    q_start = int(layout["question_start"])
    val_labels = np.zeros(K, dtype=np.int32)
    key_labels = np.zeros(K, dtype=np.int32)
    is_hex_by_rec: dict[int, bool] = {}

    for rec in layout["records"]:
        r_idx = int(rec["record_index_1based"])
        is_hex_by_rec[r_idx] = bool(rec["is_valid_hex_uuid"])
        k_lo, k_hi = rec["key_span"]
        v_lo, v_hi = rec["value_span"]
        if not (0 <= k_lo < k_hi <= q_start <= K) or not (0 <= v_lo < v_hi <= q_start <= K):
            raise ValueError(f"Out-of-bounds record span at rec {r_idx}")
        if key_labels[k_lo:k_hi].any() or val_labels[v_lo:v_hi].any():
            raise ValueError(f"Overlapping record spans at rec {r_idx}")
        key_labels[k_lo:k_hi] = r_idx
        val_labels[v_lo:v_hi] = r_idx

    req_idx = int(layout["requested_record_index"])
    alt_idx = int(layout["alternate_record_index"])

    req_val_toks = np.flatnonzero(val_labels == req_idx)
    alt_val_toks = np.flatnonzero(val_labels == alt_idx)
    comp_val_toks = np.flatnonzero((val_labels > 0) & (val_labels != req_idx))
    req_key_toks = np.flatnonzero(key_labels == req_idx)
    alt_key_toks = np.flatnonzero(key_labels == alt_idx)
    comp_key_toks = np.flatnonzero((key_labels > 0) & (key_labels != req_idx))
    if not (len(req_val_toks) and len(alt_val_toks) and len(comp_val_toks) and len(req_key_toks) and len(alt_key_toks)):
        raise ValueError("Missing required token pools in Layer-14 measurement")

    # Full causal softmax across ALL K keys [0..K-1]
    shifted = a - a.max(axis=1, keepdims=True)
    probs = np.exp(shifted)
    probs /= probs.sum(axis=1, keepdims=True)

    bos_lo, bos_hi = layout["bos_header_span"]
    fq_lo, fq_hi = layout["final_question_span"]
    qk_lo, qk_hi = layout["query_key_span"]

    def _span_mass(p_h: np.ndarray, lo: int, hi: int) -> float:
        lo_c, hi_c = max(0, lo), min(K, hi)
        return float(p_h[lo_c:hi_c].sum()) if hi_c > lo_c else 0.0

    per_head: list[dict[str, Any]] = []
    for h in range(H):
        sc = a[h]
        ph = probs[h]

        def _peak(idx: np.ndarray) -> int:
            return int(idx[int(np.argmax(sc[idx]))])

        def _margin(i: int, j: int) -> dict[str, float]:
            return {
                "total": round(float(a[h, i] - a[h, j]), 6),
                "rot": round(float(rot[h, i] - rot[h, j]), 6),
                "nope": round(float(nope[h, i] - nope[h, j]), 6),
            }

        rv_p = _peak(req_val_toks)
        av_p = _peak(alt_val_toks)
        cv_p = _peak(comp_val_toks)
        rk_p = _peak(req_key_toks)
        ak_p = _peak(alt_key_toks)
        ck_p = _peak(comp_key_toks)
        comp_v_rec = int(val_labels[cv_p])

        per_head.append(
            {
                "head": int(h),
                "regions": {
                    "bos_header_mass": round(_span_mass(ph, bos_lo, bos_hi), 8),
                    "final_question_mass": round(_span_mass(ph, fq_lo, fq_hi), 8),
                    "query_key_mass": round(_span_mass(ph, qk_lo, qk_hi), 8),
                },
                "req_val_mass": round(float(ph[req_val_toks].sum()), 8),
                "alt_val_mass": round(float(ph[alt_val_toks].sum()), 8),
                "req_key_mass": round(float(ph[req_key_toks].sum()), 8),
                "alt_key_mass": round(float(ph[alt_key_toks].sum()), 8),
                "comp_val_pool_mass": round(float(ph[comp_val_toks].sum()), 8),
                "req_minus_alt_val": _margin(rv_p, av_p),
                "req_minus_alt_key": _margin(rk_p, ak_p),
                "req_minus_max_comp_val": {
                    **_margin(rv_p, cv_p),
                    "target_rank_all_vals": 1 + int(np.count_nonzero(sc[comp_val_toks] > sc[rv_p])),
                    "competitor_record_index": comp_v_rec,
                    "competitor_is_valid_hex": bool(is_hex_by_rec[comp_v_rec]),
                },
                "req_minus_max_comp_key": _margin(rk_p, ck_p),
            }
        )
    return per_head


@contextlib.contextmanager
def phase2b1_layer14_probe_context(
    model: Any,
    *,
    capture_positions: list[int],
    layout: dict[str, Any],
    target_layer: int = 14,
):
    """
    Zero-perturbation Layer-14-only streaming attention probe at `capture_positions`.
    Guarantees hook cleanup in `finally` and raises if Layer 14 never fired.
    """
    layer_types = list(getattr(model.config, "layer_types", []))
    if len(layer_types) == 24:
        global_idxs = get_global_attention_layer_indices(model.config)
    else:
        global_idxs = [i for i, lt in enumerate(layer_types) if lt == "full_attention"]
    if target_layer not in global_idxs:
        raise ValueError(f"Layer {target_layer} is not a full-attention global layer: {global_idxs}")
    capture_set = {int(p) for p in capture_positions}
    partial_rope = float(
        getattr(model.config, "rope_parameters", {}).get("full_attention", {}).get("partial_rotary_factor", 0.5)
    )
    state: dict[str, Any] = {"layer": int(target_layer), "call_count": 0, "telemetry": {}}

    mod = model.model.layers[target_layer].self_attn
    mod_globals = mod.forward.__globals__
    apply_rotary = mod_globals["apply_rotary_pos_emb"]
    all_attn_fns = mod_globals["ALL_ATTENTION_FUNCTIONS"]
    eager_fn = mod_globals["eager_attention_forward"]
    had_inst = "forward" in mod.__dict__
    orig_fwd = mod.__dict__.get("forward")

    def _wrapped_forward(
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values=None,
        **kwargs,
    ):
        state["call_count"] += 1
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, mod.head_dim)

        query_states = mod.q_norm(mod.q_proj(hidden_states).view(*hidden_shape)).transpose(1, 2)
        key_states = mod.k_norm(mod.k_proj(hidden_states).view(*hidden_shape)).transpose(1, 2)
        value_states = mod.v_proj(hidden_states).view(*hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary(query_states, key_states, cos, sin)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, mod.layer_idx)

        q_len = int(query_states.shape[2])
        k_len = int(key_states.shape[2])
        cache_position = kwargs.get("cache_position")
        position_ids = kwargs.get("position_ids")
        if cache_position is not None and len(cache_position) == q_len:
            abs_positions = [int(x) for x in cache_position.tolist()]
        elif position_ids is not None and position_ids.shape[-1] == q_len:
            abs_positions = [int(x) for x in position_ids[0].tolist()]
        else:
            abs_positions = list(range(k_len - q_len, k_len))

        for q_local, abs_pos in enumerate(abs_positions):
            if abs_pos in capture_set:
                q_vec = query_states[0, :, q_local, :]
                k_causal = key_states[0, :, : abs_pos + 1, :]
                lt, lr, ln = decompose_qk_logits(
                    q_vec, k_causal, mod.scaling, partial_rotary_factor=partial_rope
                )
                state["telemetry"][int(abs_pos)] = measure_phase2b1_layer14_row(
                    logits_total=lt, logits_rot=lr, logits_nope=ln, layout=layout
                )

        attention_interface = all_attn_fns.get_interface(mod.config._attn_implementation, eager_fn)
        attn_output, attn_weights = attention_interface(
            mod,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0,
            scaling=mod.scaling,
            sliding_window=mod.sliding_window,
            **kwargs,
        )
        gate = torch.sigmoid(mod.gate_proj(hidden_states)).unsqueeze(-1)
        gated_out = (attn_output * gate).reshape(*input_shape, -1).contiguous()
        return mod.o_proj(gated_out), attn_weights

    mod.forward = _wrapped_forward
    try:
        yield state
    finally:
        if had_inst:
            mod.forward = orig_fwd
        else:
            mod.__dict__.pop("forward", None)

    if state["call_count"] == 0:
        raise RuntimeError(f"Layer-{target_layer} probe hook never fired")


@torch.no_grad()
def verify_phase2b1_layer14_parity(
    *,
    model: Any,
    input_ids: torch.Tensor,
    layout: dict[str, Any],
    capture_positions: list[int],
    prefill_chunk_size: int = 4096,
    max_abs_tol: float = 1e-4,
    target_layer: int = 14,
) -> dict[str, Any]:
    """Verify full-vocabulary logit parity (max_abs <= 1e-4, identical top-1) & hook teardown."""
    mod = model.model.layers[target_layer].self_attn
    had_before = "forward" in mod.__dict__
    pkv_u, logits_u = chunked_prefill_with_cache(model, input_ids, prefill_chunk_size=prefill_chunk_size)
    del pkv_u
    with phase2b1_layer14_probe_context(
        model, capture_positions=capture_positions, layout=layout, target_layer=target_layer
    ) as st:
        pkv_h, logits_h = chunked_prefill_with_cache(model, input_ids, prefill_chunk_size=prefill_chunk_size)
    del pkv_h
    had_after = "forward" in mod.__dict__

    diff = (logits_u[0].float() - logits_h[0].float()).abs()
    max_abs = float(diff.max().item())
    top1_u = int(logits_u[0].argmax().item())
    top1_h = int(logits_h[0].argmax().item())
    hooks_clean = had_before == had_after
    passed = bool(max_abs <= max_abs_tol and top1_u == top1_h and hooks_clean and len(st["telemetry"]) == len(capture_positions))
    return {
        "max_abs_diff": max_abs,
        "top1_agree": bool(top1_u == top1_h),
        "hooks_restored": hooks_clean,
        "n_captured_positions": len(st["telemetry"]),
        "passed": passed,
    }


def summarize_frozen_layer14_heads(per_head: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute frozen Layer-14 head `(15, 12, 9, 2, 5, 14)` medians for one captured query position."""
    fh = [per_head[h] for h in FROZEN_LAYER14_HEADS]

    def _med(vals: list[float]) -> float:
        return round(float(np.median(vals)), 6)

    return {
        "bos_header_mass": _med([x["regions"]["bos_header_mass"] for x in fh]),
        "final_question_mass": _med([x["regions"]["final_question_mass"] for x in fh]),
        "query_key_mass": _med([x["regions"]["query_key_mass"] for x in fh]),
        "req_val_mass": _med([x["req_val_mass"] for x in fh]),
        "alt_val_mass": _med([x["alt_val_mass"] for x in fh]),
        "req_key_mass": _med([x["req_key_mass"] for x in fh]),
        "comp_val_pool_mass": _med([x["comp_val_pool_mass"] for x in fh]),
        "req_minus_alt_val_total": _med([x["req_minus_alt_val"]["total"] for x in fh]),
        "req_minus_alt_val_rot": _med([x["req_minus_alt_val"]["rot"] for x in fh]),
        "req_minus_alt_val_nope": _med([x["req_minus_alt_val"]["nope"] for x in fh]),
        "req_minus_alt_key_total": _med([x["req_minus_alt_key"]["total"] for x in fh]),
        "req_minus_max_comp_val_total": _med([x["req_minus_max_comp_val"]["total"] for x in fh]),
        "req_minus_max_comp_val_rot": _med([x["req_minus_max_comp_val"]["rot"] for x in fh]),
        "req_minus_max_comp_val_nope": _med([x["req_minus_max_comp_val"]["nope"] for x in fh]),
        "median_target_rank_all_vals": _med([float(x["req_minus_max_comp_val"]["target_rank_all_vals"]) for x in fh]),
        "n_frozen_heads_comp_nonhex": sum(
            1 for x in fh if not x["req_minus_max_comp_val"]["competitor_is_valid_hex"]
        ),
    }


# ---------------------------------------------------------------------------
# 25% Contingency Remaining-Work Budget Gate (§3) & Decision Rule (§4)
# ---------------------------------------------------------------------------

def check_phase2b1_budget_gate(
    *,
    authorized_limit_usd: float,
    all_in_usd_per_hr: float,
    elapsed_pod_seconds: float,
    projected_remaining_work_seconds: float,
    export_buffer_seconds: float = 180.0,
    shutdown_buffer_seconds: float = 60.0,
    contingency_factor: float = 1.25,
    unposted_charges_usd: float = 0.0,
) -> dict[str, Any]:
    """
    Fail-closed budget gate per `todo_retrieval_phase2b1.md` §3:
      total_projected = unposted + rate * (elapsed + remaining_work * 1.25 + export_buffer + shutdown_buffer)
      allowed iff total_projected <= authorized_limit_usd.
    """
    if authorized_limit_usd <= 0.0 or all_in_usd_per_hr <= 0.0:
        raise ValueError("Budget limit and rate must be positive")
    rate_per_sec = float(all_in_usd_per_hr) / 3600.0
    elapsed_usd = float(elapsed_pod_seconds) * rate_per_sec + float(unposted_charges_usd)
    buffered_rem_s = (
        float(projected_remaining_work_seconds) * float(contingency_factor)
        + float(export_buffer_seconds)
        + float(shutdown_buffer_seconds)
    )
    projected_total_usd = elapsed_usd + buffered_rem_s * rate_per_sec
    allowed = projected_total_usd <= float(authorized_limit_usd) + 1e-9
    return {
        "allowed": bool(allowed),
        "authorized_limit_usd": round(float(authorized_limit_usd), 4),
        "all_in_usd_per_hr": round(float(all_in_usd_per_hr), 4),
        "unposted_charges_usd": round(float(unposted_charges_usd), 4),
        "elapsed_pod_seconds": round(float(elapsed_pod_seconds), 1),
        "elapsed_usd": round(elapsed_usd, 4),
        "projected_remaining_work_seconds": round(float(projected_remaining_work_seconds), 1),
        "contingency_factor": round(float(contingency_factor), 3),
        "export_buffer_seconds": round(float(export_buffer_seconds), 1),
        "shutdown_buffer_seconds": round(float(shutdown_buffer_seconds), 1),
        "projected_total_usd": round(projected_total_usd, 4),
        "headroom_usd": round(float(authorized_limit_usd) - projected_total_usd, 4),
    }


def evaluate_phase2b1_decision(
    *,
    correct_by_cond: dict[str, int],
    mid_tables_improved: int,
    far_tables_improved: int,
) -> dict[str, Any]:
    """
    Predeclared Phase 2B.1 decision rule (`todo_retrieval_phase2b1.md` §4):
      - Original contrast replicated iff BOTH:
          (mid_0 - mid_1118 >= 4 AND mid_tables_improved >= 3) AND
          (far_0 - far_1118 >= 4 AND far_tables_improved >= 3)
      - Middle density trend supportive iff across the 4 adjacent density steps
        (mid_0->140, 140->280, 280->560, 560->1118):
          at least 3 are decreases (< 0) AND no increase exceeds +1 answer.
      - Report all reversals, largest loss step, and structured control proximity.
    """
    mid_gain = int(correct_by_cond["mid_0"]) - int(correct_by_cond["mid_1118"])
    far_gain = int(correct_by_cond["far_0"]) - int(correct_by_cond["far_1118"])
    mid_rep = bool(mid_gain >= 4 and int(mid_tables_improved) >= 3)
    far_rep = bool(far_gain >= 4 and int(far_tables_improved) >= 3)
    replicated = bool(mid_rep and far_rep)

    adj_steps: list[dict[str, Any]] = []
    reversals: list[dict[str, Any]] = []
    for lo_c, hi_c in zip(PHASE2B1_DENSITY_ORDER[:-1], PHASE2B1_DENSITY_ORDER[1:]):
        delta = int(correct_by_cond[hi_c]) - int(correct_by_cond[lo_c])
        step = {
            "step": f"{hi_c} - {lo_c}",
            "from_correct": int(correct_by_cond[lo_c]),
            "to_correct": int(correct_by_cond[hi_c]),
            "delta": delta,
        }
        adj_steps.append(step)
        if delta > 0:
            reversals.append(step)

    n_decreases = sum(1 for s in adj_steps if s["delta"] < 0)
    max_increase = max([0] + [s["delta"] for s in adj_steps if s["delta"] > 0])
    trend_supportive = bool(n_decreases >= 3 and max_increase <= 1)
    largest_loss = min(adj_steps, key=lambda s: s["delta"])

    struct_c = int(correct_by_cond["mid_structured"])
    d_struct_vs_dense = struct_c - int(correct_by_cond["mid_1118"])
    d_prose_vs_struct = int(correct_by_cond["mid_0"]) - struct_c
    if abs(d_prose_vs_struct) < abs(d_struct_vs_dense):
        struct_profile = "closer_to_prose_mid_0"
    elif abs(d_struct_vs_dense) < abs(d_prose_vs_struct):
        struct_profile = "closer_to_dense_mid_1118"
    else:
        struct_profile = "intermediate_equidistant"

    if not replicated:
        outcome = "REPLICATION_FAILED_RETAIN_BASELINE"
    elif trend_supportive:
        outcome = "REPLICATED_WITH_SUPPORTIVE_DENSITY_TREND"
    else:
        outcome = "REPLICATED_WITHOUT_SUPPORTIVE_DENSITY_TREND"

    return {
        "mid_0_minus_mid_1118": mid_gain,
        "mid_tables_improved": int(mid_tables_improved),
        "mid_replicated": mid_rep,
        "far_0_minus_far_1118": far_gain,
        "far_tables_improved": int(far_tables_improved),
        "far_replicated": far_rep,
        "contrast_replicated": replicated,
        "adjacent_density_steps": adj_steps,
        "n_adjacent_decreases": n_decreases,
        "max_adjacent_increase": max_increase,
        "reversals": reversals,
        "density_trend_supportive": trend_supportive,
        "largest_loss_step": largest_loss,
        "mid_structured_correct": struct_c,
        "mid_structured_minus_mid_1118": d_struct_vs_dense,
        "mid_0_minus_mid_structured": d_prose_vs_struct,
        "structured_control_profile": struct_profile,
        "decision": outcome,
    }
