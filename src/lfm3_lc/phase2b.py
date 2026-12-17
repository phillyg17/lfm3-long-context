"""
Retrieval v3 Phase 2B: Separating Target Distance vs. Competing UUID Distractors at Matched 64K Budget.

Implements all design controls in `todo_retrieval_phase2.md` §5 and `todo_retrieval_followup.md`:
  - Matched total rendered token budget (~64K tokens, 1,120 row-equivalents) across all 5 conditions:
      1. `dense_far`   (~10% depth, dist ~57.6K tok, 1,118 competing UUID rows, 0 filler)
      2. `dense_mid`   (~50% depth, dist ~32.0K tok, 1,118 competing UUID rows, 0 filler)
      3. `dense_near`  (~90% depth, dist ~6.4K tok,  1,118 competing UUID rows, 0 filler)
      4. `filler_mid`  (~50% depth, dist ~32.0K tok, 0 extra UUID rows, token-matched neutral prose)
      5. `filler_far`  (~10% depth, dist ~57.6K tok, 0 extra UUID rows, token-matched neutral prose)
  - Exact same 1,118 distractor UUID rows and same 2 middle-spaced target bindings (7 slots apart)
    across `dense_far`, `dense_mid`, and `dense_near` (varying ONLY target-to-query distance).
  - Exact token-matched neutral prose (`PaulGrahamEssays.json`, UUID-free, counterbalanced across
    tables and pre/post positions) replacing all 1,118 distractor rows in `filler_mid` and `filler_far`
    so target-to-query distance and total prompt token budget match `dense_mid` and `dense_far` within
    <= 2 tokens (and q1/q2 match to exact 0 tokens).
  - Strict collision rejection across v1, v2 (non-reserved), Phase 1, Phase 1B, and Phase 2A;
    reserved `v2_confirm`, `v2_transfer`, and Phase 2 confirmation seeds 320200–320299 untouched.
  - Tracks unrestricted free-answer accuracy (`final_answer_correct_v1`) AND cache-safe two-candidate
    likelihood gaps D_k(q) = sum_{t<k} [log P(v1_t|q) - log P(v2_t|q)] at k in {1, 2, 5, all}.
"""

from __future__ import annotations

import gzip
import json
import random
import re
from bisect import bisect_left, bisect_right
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lfm3_lc.phase1b import (
    _draw_token_matched_uuid,
    _draw_unique_uuid,
    _verify_response_boundary,
    evaluate_query_switch_table,
    first_distinguishing_token_index,
)
from lfm3_lc.phase2a import RESERVED_CONFIRM_SEED_RANGE, collect_phase2a_forbidden
from lfm3_lc.provenance import sha256_file, sha256_text, write_new_json
from lfm3_lc.retrieval_v3 import (
    HEADER_TEXT,
    UUID_RE,
    _question_text,
    _row_text,
    derive_group_seed,
)

PHASE2B_N_ROWS = 1120
PHASE2B_PAIR_GAP_ROWS = 7  # 7 slots strictly between pair_first and pair_second (block = 9 rows)

# 0-based start index of the 9-row pair block inside 1,120 rows:
#   far  (~10% depth): rows 109 & 117 (1-based) -> ~57.6K tokens before final question
#   mid  (~50% depth): rows 557 & 565 (1-based) -> ~32.0K tokens before final question (exact Phase 1B 64K center)
#   near (~90% depth): rows 1005 & 1013 (1-based) -> ~6.4K tokens before final question
PHASE2B_BLOCK_STARTS: dict[str, int] = {
    "far": 108,
    "mid": 556,
    "near": 1004,
}

PHASE2B_CONDITIONS: tuple[str, ...] = (
    "dense_far",
    "dense_mid",
    "dense_near",
    "filler_mid",
    "filler_far",
)

PHASE2B_PREFIX_KS: tuple[int | str, ...] = (1, 2, 5, "all")
MAX_FILLER_TOKEN_DRIFT = 2

_MAGIC_OR_HEX_RE = re.compile(r"\b(?:uuid|magic)\b|[0-9a-f]{8}-[0-9a-f]{4}", re.IGNORECASE)


def collect_phase2b_forbidden(root: Path) -> tuple[set[str], set[str], dict[str, int]]:
    """
    Collect ALL prior prompt hashes and UUIDs including v1, v2 (non-reserved), Phase 1,
    Phase 1B, AND Phase 2A timing & dev splits. Never reads v2_confirm/v2_transfer.
    """
    forb_hashes, forb_uuids, counts = collect_phase2a_forbidden(root)
    p2a_files = [
        root / "data/retrieval_v3/phase2a/timing_32k/prompts.jsonl.gz",
        root / "data/retrieval_v3/phase2a/dev_32k/prompts.jsonl.gz",
    ]
    for p in p2a_files:
        if not p.exists():
            raise FileNotFoundError(f"Expected Phase 2A isolation file missing: {p}")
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


def build_phase2b_condition_schedule(table_index: int) -> dict[str, Any]:
    """
    Deterministic Latin-square rotation of the 5 Phase 2B conditions across tables,
    alternating first query (`q1` on even tables, `q2` on odd tables) and reversing
    condition order on the second query.
    """
    n = len(PHASE2B_CONDITIONS)
    shift = int(table_index) % n
    first_conds = [PHASE2B_CONDITIONS[(shift + i) % n] for i in range(n)]
    second_conds = list(reversed(first_conds))
    query_order = ["q1", "q2"] if (int(table_index) % 2 == 0) else ["q2", "q1"]
    cond_order_by_query = {
        query_order[0]: first_conds,
        query_order[1]: second_conds,
    }
    ordered_cells = [(q, c) for q in query_order for c in cond_order_by_query[q]]
    return {
        "table_index": int(table_index),
        "query_order": query_order,
        "cond_order_by_query": cond_order_by_query,
        "ordered_cells": ordered_cells,
    }


def load_neutral_filler_token_pool(
    essays_json_path: Path,
    tokenizer: Any,
) -> list[int]:
    """
    Load clean pure-ASCII neutral English prose from `PaulGrahamEssays.json`, strip any UUID-like
    or keyword strings, verify zero UUID matches, and tokenize once into a deterministic pool.
    """
    raw = json.loads(essays_json_path.read_text(encoding="utf-8"))
    text = raw["text"] if isinstance(raw, dict) else str(raw)
    # Normalize common typographic punctuation to ASCII and strip any remaining non-ASCII chars
    # so byte-level BPE offset_mapping stays strictly monotonic with zero split-codepoint overlaps.
    text = (
        text.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2026", "...")
        .replace("\u00a0", " ")
    )
    text = text.encode("ascii", errors="ignore").decode("ascii")
    cleaned = re.sub(r"\s+", " ", text).strip()
    cleaned = _MAGIC_OR_HEX_RE.sub("note", cleaned)
    if UUID_RE.search(cleaned):
        raise ValueError("Neutral filler corpus contains UUID pattern after cleaning")
    ids = [int(x) for x in tokenizer.encode(cleaned, add_special_tokens=False)]
    if len(ids) < 600_000:
        raise ValueError(f"Neutral filler pool too small: {len(ids)} tokens")
    return ids


def slice_exact_token_filler(
    *,
    tokenizer: Any,
    token_pool: list[int],
    start_offset: int,
    target_tokens: int,
    prefix_context: str,
    suffix_context: str,
) -> str:
    """
    Decode a neutral prose slice starting at `start_offset` and tune its token count so that
    `len(tok(prefix_context + filler_text + suffix_context)) - len(tok(prefix_context)) - len(tok(suffix_context))`
    matches `target_tokens` within <= 1 token (exact whenever BPE permits), ending with a newline
    so adjacent UUID rows start cleanly on a new line.
    """
    if target_tokens <= 4:
        raise ValueError(f"target_tokens too small for neutral filler: {target_tokens}")
    base_len = len(tokenizer.encode(prefix_context, add_special_tokens=False)) + len(
        tokenizer.encode(suffix_context, add_special_tokens=False)
    )
    desired_total = base_len + int(target_tokens)

    def _render_for_k(k: int) -> tuple[str, int]:
        chunk_ids = token_pool[start_offset : start_offset + k]
        txt = tokenizer.decode(chunk_ids, skip_special_tokens=True).strip()
        # Keep clean trailing newline so following row / question sits on its own line
        block = txt + "\n"
        tot = len(tokenizer.encode(prefix_context + block + suffix_context, add_special_tokens=False))
        return block, tot

    # Narrow bracket around target_tokens (accounts for trailing newline & BPE boundary)
    lo = max(1, target_tokens - 25)
    hi = target_tokens + 25
    best_block = ""
    best_err = 10**9

    # Binary search monotonic total token count
    while lo <= hi:
        mid = (lo + hi) // 2
        blk, tot = _render_for_k(mid)
        err = abs(tot - desired_total)
        if err < best_err:
            best_err = err
            best_block = blk
        if tot == desired_total:
            break
        elif tot < desired_total:
            lo = mid + 1
        else:
            hi = mid - 1

    # Local +/- 3 neighborhood polish in case BPE merge causes 1-token non-monotonicity
    if best_err > 0:
        center = max(1, (lo + hi) // 2)
        for cand_k in range(max(1, center - 4), center + 5):
            blk, tot = _render_for_k(cand_k)
            err = abs(tot - desired_total)
            if err < best_err:
                best_err = err
                best_block = blk
                if err == 0:
                    break

    if best_err > MAX_FILLER_TOKEN_DRIFT:
        raise RuntimeError(
            f"Could not match neutral filler token count within {MAX_FILLER_TOKEN_DRIFT}: best_err={best_err}"
        )
    if UUID_RE.search(best_block):
        raise ValueError("UUID accidentally present in sliced neutral filler")
    return best_block


def build_phase2b_span_layout(
    *,
    tokenizer: Any,
    rendered_prompt: str,
    requested_key: str,
    requested_value: str,
    alternate_key: str,
    alternate_value: str,
    first_key: str | None = None,
    first_value: str | None = None,
) -> dict[str, Any]:
    """
    Map header, requested key/value, alternate key/value, optional first-row key/value,
    final question, and query key to exact half-open token spans on ANY dense or filler prompt.
    """
    enc = tokenizer(rendered_prompt, add_special_tokens=False, return_offsets_mapping=True)
    input_ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    starts, ends = zip(*offsets)
    n_tok = len(input_ids)
    if any(x > y for x, y in zip(ends, starts[1:])):
        raise ValueError("Non-monotonic tokenizer offsets")

    def _uuid_interval(a: int, b: int) -> list[int]:
        lo, hi = bisect_right(ends, a), bisect_left(starts, b)
        if (
            lo >= hi
            or starts[lo] > a
            or ends[hi - 1] < b
            or rendered_prompt[starts[lo] : a].strip()
            or rendered_prompt[b : ends[hi - 1]].strip()
            or any(x < y for x, y in zip(ends[lo : hi - 1], starts[lo + 1 : hi]))
        ):
            raise ValueError(f"Cannot isolate UUID span [{a}, {b})")
        return [int(lo), int(hi)]

    def _char_interval(a: int, b: int) -> list[int]:
        lo, hi = bisect_right(ends, a), bisect_left(starts, b)
        if lo >= hi:
            raise ValueError(f"Empty token span for chars [{a}, {b})")
        return [int(lo), int(hi)]

    header_start = rendered_prompt.index(HEADER_TEXT)
    body_start = header_start + len(HEADER_TEXT)
    q_text = _question_text(requested_key, variant="A")
    q_char_start = rendered_prompt.index(q_text, body_start)
    q_char_end = q_char_start + len(q_text)

    def _locate_body_uuid(u: str) -> list[int]:
        pos = rendered_prompt.index(u, body_start, q_char_start)
        # Ensure unique in body
        if rendered_prompt.find(u, pos + len(u), q_char_start) != -1:
            raise ValueError(f"UUID {u} appeared multiple times in body")
        return _uuid_interval(pos, pos + len(u))

    req_key_span = _locate_body_uuid(requested_key)
    req_val_span = _locate_body_uuid(requested_value)
    alt_key_span = _locate_body_uuid(alternate_key)
    alt_val_span = _locate_body_uuid(alternate_value)

    first_key_span = _locate_body_uuid(first_key) if first_key else None
    first_val_span = _locate_body_uuid(first_value) if first_value else None

    body_tok_start = int(_char_interval(body_start, body_start + 1)[0])
    bos_header_span = [0, body_tok_start]

    q_key_char_s = rendered_prompt.index(requested_key, q_char_start, q_char_end)
    q_key_char_e = q_key_char_s + len(requested_key)
    query_key_span = _uuid_interval(q_key_char_s, q_key_char_e)
    q_mark_char = rendered_prompt.index("?", q_key_char_e)
    last_question_pos = int(bisect_right(ends, q_mark_char))
    if rendered_prompt[starts[last_question_pos] : ends[last_question_pos]].find("?") < 0:
        last_question_pos = int(_char_interval(q_mark_char, q_mark_char + 1)[1] - 1)
    question_start = int(bisect_right(ends, q_char_start))
    final_question_span = [question_start, last_question_pos + 1]
    last_prompt_pos = n_tok - 1

    return {
        "input_tokens": n_tok,
        "bos_header_span": bos_header_span,
        "final_question_span": final_question_span,
        "query_key_span": query_key_span,
        "question_start": question_start,
        "last_question_pos": last_question_pos,
        "last_prompt_pos": last_prompt_pos,
        "requested_key_span": req_key_span,
        "requested_value_span": req_val_span,
        "alternate_key_span": alt_key_span,
        "alternate_value_span": alt_val_span,
        "first_key_span": first_key_span,
        "first_value_span": first_val_span,
        "distance_requested_to_query_tokens": int(last_question_pos - req_val_span[0]),
        "distance_alternate_to_query_tokens": int(last_question_pos - alt_val_span[0]),
    }


def generate_phase2b_64k_dataset(
    *,
    tokenizer: Any,
    essays_json_path: Path,
    out_dir: Path,
    split_name: str,
    seeds: list[int],
    run_seed: int = 42,
    forbidden_uuids: set[str] | None = None,
    forbidden_prompt_hashes: set[str] | None = None,
    overwrite: bool = False,
    pool_base_offset: int = 0,
) -> dict[str, Any]:
    """
    Generate matched 64K distance-vs-distractor tables (`5` conditions × `2` queries per table).
    """
    for s in seeds:
        if int(s) in RESERVED_CONFIRM_SEED_RANGE:
            raise ValueError(f"Refusing to use reserved confirmation seed: {s}")
    if (out_dir / "dataset_meta.json").exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing Phase 2B dataset: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    token_pool = load_neutral_filler_token_pool(essays_json_path, tokenizer)
    used_uuids: set[str] = set(forbidden_uuids or set())
    forb_hashes: set[str] = set(forbidden_prompt_hashes or set())
    seen_prompt_hashes: set[str] = set()

    q_pre = "What is the special magic uuid for "
    q_suf = " mentioned in the provided text?"

    items: list[dict[str, Any]] = []
    prompts: list[dict[str, Any]] = []
    span_audit_rows: list[dict[str, Any]] = []

    # Allocate 110,000 disjoint filler tokens per table (55k essay_A + 55k essay_B; total <= 550k < 600k pool)
    table_stride = 105_000

    for t_idx, gen_seed in enumerate(seeds):
        rng = random.Random(int(gen_seed))
        table_id = f"{split_name}_t{t_idx:03d}"
        base_group_id = f"{table_id}_64k"
        sampling_seed = derive_group_seed(base_group_id, run_seed=run_seed)
        sched = build_phase2b_condition_schedule(t_idx)

        # Draw matched key1/key2 (exact non-merging boundaries in question!) and val1/val2 (dist_idx == 0)
        q_pre_ids = tokenizer.encode(q_pre, add_special_tokens=False)
        q_suf_ids = tokenizer.encode(q_suf, add_special_tokens=False)

        def _key_clean(k_str: str) -> bool:
            k_ids = tokenizer.encode(k_str, add_special_tokens=False)
            return tokenizer.encode(q_pre + k_str + q_suf, add_special_tokens=False) == q_pre_ids + k_ids + q_suf_ids

        key1 = _draw_unique_uuid(rng, used_uuids)
        while not _key_clean(key1):
            key1 = _draw_unique_uuid(rng, used_uuids)
        key1_len = len(tokenizer.encode(key1, add_special_tokens=False))
        key2 = _draw_token_matched_uuid(
            rng, used_uuids, tokenizer, key1_len, context_prefix=q_pre, context_suffix=q_suf
        )
        while not _key_clean(key2):
            key2 = _draw_token_matched_uuid(
                rng, used_uuids, tokenizer, key1_len, context_prefix=q_pre, context_suffix=q_suf
            )

        val1 = _draw_unique_uuid(rng, used_uuids)
        val1_ids = [int(x) for x in tokenizer.encode(val1, add_special_tokens=False)]
        val1_len = len(val1_ids)
        val2 = _draw_token_matched_uuid(rng, used_uuids, tokenizer, val1_len)
        val2_ids = [int(x) for x in tokenizer.encode(val2, add_special_tokens=False)]
        while first_distinguishing_token_index(val1_ids, val2_ids) != 0:
            val2 = _draw_token_matched_uuid(rng, used_uuids, tokenizer, val1_len)
            val2_ids = [int(x) for x in tokenizer.encode(val2, add_special_tokens=False)]
        dist_idx = first_distinguishing_token_index(val1_ids, val2_ids)
        assert dist_idx == 0

        pair1_first = (t_idx % 2 == 0)
        pair_first_kv = (key1, val1) if pair1_first else (key2, val2)
        pair_second_kv = (key2, val2) if pair1_first else (key1, val1)

        # Draw 1,118 unique distractor rows: 7 gap rows between pair_first and pair_second + 1,111 outer rows
        gap_rows = [(_draw_unique_uuid(rng, used_uuids), _draw_unique_uuid(rng, used_uuids)) for _ in range(PHASE2B_PAIR_GAP_ROWS)]
        outer_rows = [
            (_draw_unique_uuid(rng, used_uuids), _draw_unique_uuid(rng, used_uuids))
            for _ in range(PHASE2B_N_ROWS - 2 - PHASE2B_PAIR_GAP_ROWS)
        ]
        assert len(gap_rows) + len(outer_rows) + 2 == PHASE2B_N_ROWS
        pair_block_rows = [pair_first_kv] + gap_rows + [pair_second_kv]

        # Build the 3 dense row sequences using the EXACT SAME 1,118 distractor rows and 2 target pairs
        dense_rows_by_pos: dict[str, list[tuple[str, str]]] = {}
        for pos_name, start_slot in PHASE2B_BLOCK_STARTS.items():
            rows_pos = outer_rows[:start_slot] + pair_block_rows + outer_rows[start_slot:]
            assert len(rows_pos) == PHASE2B_N_ROWS
            dense_rows_by_pos[pos_name] = rows_pos

        # Counterbalance disjoint neutral filler regions (essay_A vs essay_B) across tables
        reg_base = pool_base_offset + t_idx * table_stride
        reg_a_start = reg_base
        reg_b_start = reg_base + 52_000
        if t_idx % 2 == 0:
            pre_pool_offset, post_pool_offset = reg_a_start, reg_b_start
            filler_order_label = "regionA_pre__regionB_post"
        else:
            pre_pool_offset, post_pool_offset = reg_b_start, reg_a_start
            filler_order_label = "regionB_pre__regionA_post"
        gap_pool_offset = reg_base + 102_000  # 3,000-token sub-region for the 7-row gap (~400 tok)

        # Measure exact token counts of dense_mid and dense_far segments to match neutral filler precisely
        row_pair_first_txt = _row_text(*pair_first_kv)
        row_pair_second_txt = _row_text(*pair_second_kv)
        gap_dense_txt = "".join(_row_text(k, v) for k, v in gap_rows)
        gap_tok_target = len(tokenizer.encode(gap_dense_txt, add_special_tokens=False))
        gap_filler_txt = slice_exact_token_filler(
            tokenizer=tokenizer,
            token_pool=token_pool,
            start_offset=gap_pool_offset,
            target_tokens=gap_tok_target,
            prefix_context=row_pair_first_txt,
            suffix_context=row_pair_second_txt,
        )

        # Build body text and metadata for all 5 conditions
        cond_bodies: dict[str, dict[str, Any]] = {}
        for pos_name in ("far", "mid", "near"):
            c_name = f"dense_{pos_name}"
            rows = dense_rows_by_pos[pos_name]
            start_slot = PHASE2B_BLOCK_STARTS[pos_name]
            p1_r = (start_slot if pair1_first else start_slot + PHASE2B_PAIR_GAP_ROWS + 1) + 1
            p2_r = (start_slot + PHASE2B_PAIR_GAP_ROWS + 1 if pair1_first else start_slot) + 1
            body_text = HEADER_TEXT + "".join(_row_text(k, v) for k, v in rows)
            cond_bodies[c_name] = {
                "condition": c_name,
                "position_bucket": pos_name,
                "background_kind": "dense_uuid",
                "n_distractor_uuid_rows": PHASE2B_N_ROWS - 2,
                "n_total_uuid_rows": PHASE2B_N_ROWS,
                "filler_order_label": "none",
                "pair1_row_1based": p1_r,
                "pair2_row_1based": p2_r,
                "current_first_key": rows[0][0],
                "current_first_value": rows[0][1],
                "orig_row1_key": rows[0][0],
                "orig_row1_value": rows[0][1],
                "orig_row75_key": rows[round(0.75 * (PHASE2B_N_ROWS - 1))][0],
                "orig_row75_value": rows[round(0.75 * (PHASE2B_N_ROWS - 1))][1],
                "body_text": body_text,
            }

        # Build token-matched neutral filler bodies matching `dense_mid` and `dense_far`
        for pos_name in ("mid", "far"):
            c_name = f"filler_{pos_name}"
            ref_rows = dense_rows_by_pos[pos_name]
            start_slot = PHASE2B_BLOCK_STARTS[pos_name]
            pre_dense_txt = "".join(_row_text(k, v) for k, v in ref_rows[:start_slot])
            post_dense_txt = "".join(_row_text(k, v) for k, v in ref_rows[start_slot + len(pair_block_rows) :])
            pre_tok_target = len(tokenizer.encode(pre_dense_txt, add_special_tokens=False))
            post_tok_target = len(tokenizer.encode(post_dense_txt, add_special_tokens=False))

            # Use distinct offset nudge for filler_far vs filler_mid within the table's disjoint essay regions
            nudge = 0 if pos_name == "mid" else 2000
            pre_filler = slice_exact_token_filler(
                tokenizer=tokenizer,
                token_pool=token_pool,
                start_offset=pre_pool_offset + nudge,
                target_tokens=pre_tok_target,
                prefix_context=HEADER_TEXT,
                suffix_context=row_pair_first_txt,
            )
            post_filler = slice_exact_token_filler(
                tokenizer=tokenizer,
                token_pool=token_pool,
                start_offset=post_pool_offset + nudge,
                target_tokens=post_tok_target,
                prefix_context=row_pair_second_txt,
                suffix_context=_question_text(key1, variant="A"),
            )
            body_text = (
                HEADER_TEXT
                + pre_filler
                + row_pair_first_txt
                + gap_filler_txt
                + row_pair_second_txt
                + post_filler
            )
            # Confirm ONLY the 4 target UUIDs exist in body_text!
            found_body_uuids = UUID_RE.findall(body_text)
            if len(found_body_uuids) != 4:
                raise ValueError(f"Filler body {table_id}/{c_name} expected 4 UUIDs, found {len(found_body_uuids)}")
            cond_bodies[c_name] = {
                "condition": c_name,
                "position_bucket": pos_name,
                "background_kind": "neutral_filler",
                "n_distractor_uuid_rows": 0,
                "n_total_uuid_rows": 2,
                "filler_order_label": filler_order_label,
                "pair1_row_1based": 1 if pair1_first else 2,
                "pair2_row_1based": 2 if pair1_first else 1,
                "current_first_key": pair_first_kv[0],
                "current_first_value": pair_first_kv[1],
                "orig_row1_key": pair_first_kv[0],
                "orig_row1_value": pair_first_kv[1],
                "orig_row75_key": pair_second_kv[0],
                "orig_row75_value": pair_second_kv[1],
                "body_text": body_text,
            }

        # Render q1 & q2 for all 5 conditions and enforce strict span/budget matching
        table_cond_spans: dict[str, dict[str, Any]] = {}
        for cond_name in PHASE2B_CONDITIONS:
            cb = cond_bodies[cond_name]
            body_text = cb["body_text"]
            body_sha = sha256_text(body_text)
            built_pair: dict[str, dict[str, Any]] = {}
            for q_tag in ("q1", "q2"):
                if q_tag == "q1":
                    q_key, gold_val, alt_key, alt_val = key1, val1, key2, val2
                    req_row, alt_row = cb["pair1_row_1based"], cb["pair2_row_1based"]
                else:
                    q_key, gold_val, alt_key, alt_val = key2, val2, key1, val1
                    req_row, alt_row = cb["pair2_row_1based"], cb["pair1_row_1based"]

                raw_prompt = body_text + _question_text(q_key, variant="A")
                if raw_prompt.count(q_key) != 2 or raw_prompt.count(gold_val) != 1 or raw_prompt.count(alt_val) != 1:
                    raise ValueError(f"Occurrence invariant failed on {table_id}_{cond_name}_{q_tag}")

                p_hash = sha256_text(raw_prompt)
                if p_hash in forb_hashes or p_hash in seen_prompt_hashes:
                    raise ValueError(f"Prompt hash collision on {table_id}_{cond_name}_{q_tag}")
                seen_prompt_hashes.add(p_hash)

                rendered = tokenizer.apply_chat_template(
                    [{"role": "user", "content": raw_prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                _verify_response_boundary(tokenizer, rendered, val1)
                _verify_response_boundary(tokenizer, rendered, val2)

                layout = build_phase2b_span_layout(
                    tokenizer=tokenizer,
                    rendered_prompt=rendered,
                    requested_key=q_key,
                    requested_value=gold_val,
                    alternate_key=alt_key,
                    alternate_value=alt_val,
                    first_key=cb["current_first_key"] if cb["background_kind"] == "dense_uuid" else None,
                    first_value=cb["current_first_value"] if cb["background_kind"] == "dense_uuid" else None,
                )
                if layout["input_tokens"] + 4096 > 262144:
                    raise ValueError("Exceeds max context length")

                item_id = f"{table_id}_{cond_name}_{q_tag}"
                # Counterbalance candidate scoring order across items
                cand_order = ["v1", "v2"] if ((t_idx + PHASE2B_CONDITIONS.index(cond_name) + (0 if q_tag == "q1" else 1)) % 2 == 0) else ["v2", "v1"]
                built_pair[q_tag] = {
                    "item": {
                        "item_id": item_id,
                        "table_id": table_id,
                        "table_index": t_idx,
                        "condition": cond_name,
                        "position_bucket": cb["position_bucket"],
                        "background_kind": cb["background_kind"],
                        "n_distractor_uuid_rows": cb["n_distractor_uuid_rows"],
                        "n_total_uuid_rows": cb["n_total_uuid_rows"],
                        "filler_order_label": cb["filler_order_label"],
                        "length_label": "64k",
                        "base_group_id": base_group_id,
                        "query_tag": q_tag,
                        "query_order": sched["query_order"],
                        "condition_order": sched["cond_order_by_query"][q_tag],
                        "candidate_score_order": cand_order,
                        "pair1_first_in_body": pair1_first,
                        "split": split_name,
                        "task": "niah_multikey_3",
                        "generator_seed": int(gen_seed),
                        "sampling_seed": int(sampling_seed),
                        "n_rows": cb["n_total_uuid_rows"],
                        "pair1_row_1based": cb["pair1_row_1based"],
                        "pair2_row_1based": cb["pair2_row_1based"],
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
                        "current_first_key": cb["current_first_key"],
                        "current_first_value": cb["current_first_value"],
                        "orig_row1_key": cb["orig_row1_key"],
                        "orig_row1_value": cb["orig_row1_value"],
                        "orig_row75_key": cb["orig_row75_key"],
                        "orig_row75_value": cb["orig_row75_value"],
                        "body_sha256": body_sha,
                        "prompt_sha256": p_hash,
                        "rendered_sha256": sha256_text(rendered),
                        "spans": layout,
                    },
                    "prompt": {"item_id": item_id, "prompt_sha256": p_hash, "prompt": raw_prompt},
                }

            # Strict exact q1/q2 invariant within each condition
            s1 = built_pair["q1"]["item"]["spans"]
            s2 = built_pair["q2"]["item"]["spans"]
            for field in (
                "input_tokens",
                "bos_header_span",
                "final_question_span",
                "query_key_span",
                "question_start",
                "last_question_pos",
                "last_prompt_pos",
            ):
                if s1[field] != s2[field]:
                    raise ValueError(f"q1/q2 span mismatch on {table_id}/{cond_name}.{field}: {s1[field]} != {s2[field]}")
            assert built_pair["q1"]["item"]["body_sha256"] == built_pair["q2"]["item"]["body_sha256"]
            table_cond_spans[cond_name] = s1

            for q_tag in ("q1", "q2"):
                items.append(built_pair[q_tag]["item"])
                prompts.append(built_pair[q_tag]["prompt"])

        # Strict cross-condition total-token and distance matching checks
        d_mid_in = table_cond_spans["dense_mid"]["input_tokens"]
        d_far_in = table_cond_spans["dense_far"]["input_tokens"]
        d_near_in = table_cond_spans["dense_near"]["input_tokens"]
        if not (d_mid_in == d_far_in == d_near_in):
            raise ValueError(f"Dense total token mismatch on {table_id}: {d_far_in}, {d_mid_in}, {d_near_in}")
        for pos_name in ("mid", "far"):
            d_sp = table_cond_spans[f"dense_{pos_name}"]
            f_sp = table_cond_spans[f"filler_{pos_name}"]
            in_diff = abs(f_sp["input_tokens"] - d_sp["input_tokens"])
            dist_diff = abs(
                f_sp["distance_requested_to_query_tokens"] - d_sp["distance_requested_to_query_tokens"]
            )
            if in_diff > 2 * MAX_FILLER_TOKEN_DRIFT or dist_diff > 2 * MAX_FILLER_TOKEN_DRIFT:
                raise ValueError(
                    f"Filler/dense budget mismatch on {table_id}/{pos_name}: in_diff={in_diff}, dist_diff={dist_diff}"
                )
        span_audit_rows.append(
            {
                "table_id": table_id,
                "filler_order_label": filler_order_label,
                "dense_total_tokens": d_mid_in,
                "filler_mid_total_tokens": table_cond_spans["filler_mid"]["input_tokens"],
                "filler_far_total_tokens": table_cond_spans["filler_far"]["input_tokens"],
                "dist_dense_near_q1": table_cond_spans["dense_near"]["distance_requested_to_query_tokens"],
                "dist_dense_mid_q1": table_cond_spans["dense_mid"]["distance_requested_to_query_tokens"],
                "dist_filler_mid_q1": table_cond_spans["filler_mid"]["distance_requested_to_query_tokens"],
                "dist_dense_far_q1": table_cond_spans["dense_far"]["distance_requested_to_query_tokens"],
                "dist_filler_far_q1": table_cond_spans["filler_far"]["distance_requested_to_query_tokens"],
            }
        )

    man_p = out_dir / "items_manifest.jsonl"
    prm_p = out_dir / "prompts.jsonl.gz"
    meta_p = out_dir / "dataset_meta.json"
    with man_p.open("w", encoding="utf-8") as mf:
        for it in items:
            mf.write(json.dumps(it, ensure_ascii=False) + "\n")
    with gzip.open(prm_p, "wt", encoding="utf-8") as pf:
        for pr in prompts:
            pf.write(json.dumps(pr, ensure_ascii=False) + "\n")

    by_cond_stats: dict[str, Any] = {}
    for c in PHASE2B_CONDITIONS:
        sub = [it for it in items if it["condition"] == c]
        ins = [it["spans"]["input_tokens"] for it in sub]
        dists = [it["spans"]["distance_requested_to_query_tokens"] for it in sub]
        by_cond_stats[c] = {
            "n_items": len(sub),
            "n_distractor_uuid_rows": sub[0]["n_distractor_uuid_rows"],
            "input_tokens_min": min(ins),
            "input_tokens_max": max(ins),
            "input_tokens_mean": round(sum(ins) / len(ins), 1),
            "dist_to_query_min": min(dists),
            "dist_to_query_max": max(dists),
            "dist_to_query_mean": round(sum(dists) / len(dists), 1),
        }

    meta = {
        "schema_version": "retrieval_v3_phase2b_64k_dataset_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": split_name,
        "seeds": [int(s) for s in seeds],
        "n_tables": len(seeds),
        "conditions": list(PHASE2B_CONDITIONS),
        "n_rows_dense": PHASE2B_N_ROWS,
        "block_starts_0based": PHASE2B_BLOCK_STARTS,
        "run_seed": int(run_seed),
        "total_items": len(items),
        "by_condition": by_cond_stats,
        "span_audit": span_audit_rows,
        "items_manifest_sha256": sha256_file(man_p),
        "prompts_gz_sha256": sha256_file(prm_p),
    }
    if overwrite and meta_p.exists():
        meta_p.unlink()
    write_new_json(meta_p, meta)
    return meta


def load_phase2b_dataset(dataset_dir: Path) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, Any]]:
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


def compute_candidate_prefix_gaps(
    *,
    v1_token_logps: list[float],
    v2_token_logps: list[float],
    ks: tuple[int | str, ...] = PHASE2B_PREFIX_KS,
) -> dict[str, dict[str, float]]:
    """
    Compute exact cumulative candidate log-prob sums and gaps D_k(q) = sum_{t<k} log P(v1_t) - log P(v2_t)
    after 1, 2, 5, and all value tokens (todo_retrieval_phase2.md §5).
    """
    if len(v1_token_logps) != len(v2_token_logps) or len(v1_token_logps) < 5:
        raise ValueError(
            f"Candidate token_logps must match in length (>=5): {len(v1_token_logps)} vs {len(v2_token_logps)}"
        )
    out: dict[str, dict[str, float]] = {}
    for k in ks:
        if k == "all":
            n = len(v1_token_logps)
            lbl = "all"
        else:
            n = int(k)
            lbl = f"k{n}"
        s1 = float(sum(v1_token_logps[:n]))
        s2 = float(sum(v2_token_logps[:n]))
        out[lbl] = {
            "n_tokens": n,
            "v1_sum_logp": round(s1, 8),
            "v2_sum_logp": round(s2, 8),
            "D_v1_minus_v2": round(s1 - s2, 8),
            "mean_D_per_tok": round((s1 - s2) / n, 8),
        }
    return out


def evaluate_phase2b_table_prefixes(
    *,
    q1_v1_logps: list[float],
    q1_v2_logps: list[float],
    q2_v1_logps: list[float],
    q2_v2_logps: list[float],
) -> dict[str, dict[str, Any]]:
    """Evaluate two-way switch success and directional gaps D_k(q1) - D_k(q2) at k in {1, 2, 5, all}."""
    g1 = compute_candidate_prefix_gaps(v1_token_logps=q1_v1_logps, v2_token_logps=q1_v2_logps)
    g2 = compute_candidate_prefix_gaps(v1_token_logps=q2_v1_logps, v2_token_logps=q2_v2_logps)
    res: dict[str, dict[str, Any]] = {}
    for lbl in ("k1", "k2", "k5", "all"):
        sw = evaluate_query_switch_table(
            q1_sum_v1=g1[lbl]["v1_sum_logp"],
            q1_sum_v2=g1[lbl]["v2_sum_logp"],
            q2_sum_v1=g2[lbl]["v1_sum_logp"],
            q2_sum_v2=g2[lbl]["v2_sum_logp"],
        )
        sw["n_tokens"] = g1[lbl]["n_tokens"]
        res[lbl] = sw
    return res
