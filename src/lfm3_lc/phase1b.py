"""
Retrieval v3 Phase 1B: Matched Query-Switch Nested Generator, Cache-Safe Candidate
Likelihood Scorer, and Extended 6-Global-Layer Streaming Probe.

Invariants (todo_retrieval_phase1b.md §C):
  - Baseline `LiquidAI/LFM3-1.7B` (`877972c76376710f377f06b5`), MPS BF16, SDPA,
    prefill chunks 4096, thinking off, temp=0.6, top_p=0.95, cap=4096, seed=42.
  - Four nested lengths (16K=280, 32K=560, 64K=1120, 128K=2240 rows) constructed by
    adding equal prefix and suffix blocks around the exact same 280-row core.
  - Two distinct, token-length-matched (key, value) pairs close to the middle of the
    core (core indices 136 and 144, separated by 7 rows), order counterbalanced across
    groups. For each table, q1 and q2 differ ONLY in the key in the final question.
  - Byte-identical body, identical rendered prompt token lengths, identical question
    offsets, exact response-boundary candidate tokenization, and verified isolation
    against all v1/v2/v3 Phase 1 datasets (never touching reserved v2_confirm/v2_transfer).
  - Cache-safe candidate scoring: deep-copies hybrid cache for EVERY candidate (never
    mutating caller's cache) so candidate order cannot contaminate scores.
  - Extended 6-global-layer streaming probe with full causal softmax normalization,
    strict separation of teacher-forced prefixes vs. natural generation replays, and
    guaranteed hook cleanup.
"""

from __future__ import annotations

import contextlib
import copy
import gzip
import json
import random
import re
from bisect import bisect_left, bisect_right
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lfm3_lc.mechanistic import chunked_prefill_with_cache, decompose_qk_logits
from lfm3_lc.provenance import sha256_file, sha256_json, sha256_text, write_new_json
from lfm3_lc.retrieval_v3 import (
    FROZEN_LAYER14_HEADS,
    HEADER_TEXT,
    UUID_RE,
    _deterministic_uuid,
    _question_text,
    _row_text,
    derive_group_seed,
)
from lfm3_lc.runner import GLOBAL_LAYERS, get_global_attention_layer_indices

# Nested row counts: each larger length adds equal blocks before and after the smaller table.
LENGTH_SPECS: dict[str, int] = {
    "16k": 280,
    "32k": 560,
    "64k": 1120,
    "128k": 2240,
}
CORE_ROWS = 280
CORE_PAIR_SLOTS = (136, 144)  # 0-based inside 280-row core (7 rows strictly between them)


def collect_all_prior_forbidden(root: Path) -> tuple[set[str], set[str], dict[str, int]]:
    """
    Collect all prompt hashes and UUIDs from prior v1, v2 (non-reserved), and v3 Phase 1
    splits without touching reserved v2_confirm or v2_transfer.
    """
    forb_hashes: set[str] = set()
    forb_uuids: set[str] = set()
    counts: dict[str, int] = {}

    prompt_files = [
        root / "data/validation_v2/v2_timing_128k/prompts.jsonl.gz",
        root / "data/validation_v2/v2_cap_dev_128k/prompts.jsonl.gz",
        root / "data/validation_v2/v2_screen_128k/prompts.jsonl.gz",
        root / "data/retrieval_v3/phase1_pilot_16k/prompts.jsonl.gz",
        root / "data/retrieval_v3/phase1_local_16k/prompts.jsonl.gz",
        root / "data/retrieval_v3/phase1_pilot_128k/prompts.jsonl.gz",
        root / "data/retrieval_v3/phase1_l4_128k/prompts.jsonl.gz",
    ]
    for p in prompt_files:
        if not p.exists():
            continue
        n_p = 0
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                forb_hashes.add(r["prompt_sha256"])
                n_p += 1
                if "niah_multikey_3" in r.get("item_id", "") or "phase1_" in r.get("item_id", ""):
                    for u in UUID_RE.findall(r["prompt"]):
                        forb_uuids.add(u.lower())
        counts[str(p.relative_to(root))] = n_p

    for resp_p in list((root / "results/confirm").glob("*/raw/responses.jsonl")) + list(
        (root / "results/pilot").glob("*/*/raw/responses.jsonl")
    ):
        for ln in resp_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("prompt_sha256"):
                forb_hashes.add(r["prompt_sha256"])
            if r.get("raw_generation"):
                for u in UUID_RE.findall(r["raw_generation"]):
                    forb_uuids.add(u.lower())

    return forb_hashes, forb_uuids, counts


def _draw_unique_uuid(rng: random.Random, used: set[str]) -> str:
    while True:
        u = _deterministic_uuid(rng)
        if u not in used:
            used.add(u)
            return u


def _draw_token_matched_uuid(
    rng: random.Random,
    used: set[str],
    tokenizer: Any,
    target_tok_len: int,
    *,
    context_prefix: str = "",
    context_suffix: str = "",
    max_tries: int = 2000,
) -> str:
    """Draw a fresh UUID matching exact standalone AND in-context token length."""
    for _ in range(max_tries):
        u = _deterministic_uuid(rng)
        if u in used:
            continue
        if len(tokenizer.encode(u, add_special_tokens=False)) != target_tok_len:
            continue
        if context_prefix or context_suffix:
            ctx_ids = tokenizer.encode(context_prefix + u + context_suffix, add_special_tokens=False)
            base_pre = tokenizer.encode(context_prefix, add_special_tokens=False)
            base_suf = tokenizer.encode(context_suffix, add_special_tokens=False)
            # Check exact clean boundary or consistent total length
            if len(ctx_ids) != len(base_pre) + target_tok_len + len(base_suf):
                continue
        used.add(u)
        return u
    raise RuntimeError(f"Failed to draw token-matched UUID of len {target_tok_len} in {max_tries} tries")


def _verify_response_boundary(tokenizer: Any, rendered_prompt: str, candidate: str) -> list[int]:
    """Confirm tokenizer(rendered + candidate) == tokenizer(rendered) + tokenizer(candidate)."""
    p_ids = tokenizer.encode(rendered_prompt, add_special_tokens=False)
    c_ids = tokenizer.encode(candidate, add_special_tokens=False)
    full_ids = tokenizer.encode(rendered_prompt + candidate, add_special_tokens=False)
    if full_ids != p_ids + c_ids:
        raise ValueError(
            f"Response-boundary tokenization mismatch for candidate {candidate!r}: "
            f"len(full)={len(full_ids)} vs len(p)+len(c)={len(p_ids) + len(c_ids)}"
        )
    return [int(x) for x in c_ids]


def first_distinguishing_token_index(seq1: list[int], seq2: list[int]) -> int:
    """Return smallest 0-based token index where seq1 and seq2 differ."""
    for i, (a, b) in enumerate(zip(seq1, seq2)):
        if a != b:
            return i
    if len(seq1) != len(seq2):
        return min(len(seq1), len(seq2))
    raise ValueError("Identical candidate token sequences have no distinguishing token")


def build_phase1b_span_layout(
    *,
    tokenizer: Any,
    rendered_prompt: str,
    rows: list[tuple[str, str]],
    requested_row_1based: int,
    alternate_row_1based: int,
    query_key: str,
    actual_wrong_row_1based: int | None = None,
) -> dict[str, Any]:
    """
    Map every body row UUID, header, final question, query key, requested row,
    alternate row, first row, and optional actual wrong row to exact half-open token spans
    on the rendered prompt.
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
    q_text = _question_text(query_key, variant="A")
    q_char_start = rendered_prompt.index(q_text, body_start)
    q_char_end = q_char_start + len(q_text)

    expected_body = "".join(_row_text(k, v) for k, v in rows)
    if rendered_prompt[body_start:q_char_start] != expected_body:
        raise ValueError("Rendered body bytes do not match row list verbatim")

    matches = list(UUID_RE.finditer(rendered_prompt, body_start, q_char_start))
    if len(matches) != 2 * len(rows):
        raise ValueError(f"Expected {2 * len(rows)} body UUIDs, got {len(matches)}")
    by_row: list[list[list[int]]] = []
    for i in range(len(rows)):
        m_k, m_v = matches[2 * i], matches[2 * i + 1]
        if (m_k.group().lower(), m_v.group().lower()) != (rows[i][0].lower(), rows[i][1].lower()):
            raise ValueError(f"Body UUID mismatch at row {i + 1}")
        by_row.append([_uuid_interval(*m_k.span()), _uuid_interval(*m_v.span())])

    # Exact row spans (including prefix text and newline)
    row_spans: dict[str, list[int]] = {}
    cur = body_start
    row_char_bounds: list[tuple[int, int]] = []
    for k, v in rows:
        rtxt = _row_text(k, v)
        row_char_bounds.append((cur, cur + len(rtxt)))
        cur += len(rtxt)

    def _full_row_span(r1: int) -> list[int]:
        a, b = row_char_bounds[r1 - 1]
        return _char_interval(a, b)

    first_row_span = _full_row_span(1)
    bos_header_span = [0, first_row_span[0]]
    q_key_char_s = rendered_prompt.index(query_key, q_char_start)
    q_key_char_e = q_key_char_s + len(query_key)
    query_key_span = _uuid_interval(q_key_char_s, q_key_char_e)
    q_mark_char = rendered_prompt.index("?", q_key_char_e)
    last_question_pos = int(bisect_right(ends, q_mark_char))
    if rendered_prompt[starts[last_question_pos] : ends[last_question_pos]].find("?") < 0:
        # Handle exact boundary if bisect_right landed on '?' token
        last_question_pos = int(_char_interval(q_mark_char, q_mark_char + 1)[1] - 1)
    question_start = int(bisect_right(ends, q_char_start))
    final_question_span = [question_start, last_question_pos + 1]
    last_prompt_pos = n_tok - 1

    # Verify decoded requested and alternate value spans contain their exact UUIDs
    req_k_span, req_v_span = by_row[requested_row_1based - 1]
    alt_k_span, alt_v_span = by_row[alternate_row_1based - 1]
    if rows[requested_row_1based - 1][1] not in tokenizer.decode(input_ids[req_v_span[0] : req_v_span[1]]):
        raise ValueError("Decoded requested value span mismatch")
    if rows[alternate_row_1based - 1][1] not in tokenizer.decode(input_ids[alt_v_span[0] : alt_v_span[1]]):
        raise ValueError("Decoded alternate value span mismatch")

    landmarks = {
        "requested": int(requested_row_1based),
        "alternate": int(alternate_row_1based),
        "first": 1,
    }
    row_spans["requested"] = _full_row_span(requested_row_1based)
    row_spans["alternate"] = _full_row_span(alternate_row_1based)
    row_spans["first"] = first_row_span
    if actual_wrong_row_1based is not None:
        if not (1 <= actual_wrong_row_1based <= len(rows)):
            raise ValueError(f"Invalid actual_wrong_row_1based: {actual_wrong_row_1based}")
        landmarks["actual_wrong"] = int(actual_wrong_row_1based)
        row_spans["actual_wrong"] = _full_row_span(actual_wrong_row_1based)

    return {
        "input_tokens": n_tok,
        "bos_header_span": bos_header_span,
        "final_question_span": final_question_span,
        "query_key_span": query_key_span,
        "question_start": question_start,
        "last_question_pos": last_question_pos,
        "last_prompt_pos": last_prompt_pos,
        "rows": by_row,
        "row_full_spans": row_spans,
        "landmarks": landmarks,
        "requested_key_span": req_k_span,
        "requested_value_span": req_v_span,
        "alternate_key_span": alt_k_span,
        "alternate_value_span": alt_v_span,
        "first_key_span": by_row[0][0],
        "first_value_span": by_row[0][1],
    }


def generate_nested_query_switch_dataset(
    *,
    tokenizer: Any,
    out_dir: Path,
    split_name: str,
    seeds: list[int],
    lengths: tuple[str, ...] = ("16k", "32k", "64k", "128k"),
    run_seed: int = 42,
    forbidden_uuids: set[str] | None = None,
    forbidden_prompt_hashes: set[str] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """
    Generate nested matched query-switch UUID tables across `lengths`.

    For each seed (one independent table):
      - Build a 280-row core with two token-length-matched (key, val) pairs at
        core indices 136 and 144 (7 rows apart), order counterbalanced across tables.
      - Extend symmetrically by adding equal prefix/suffix blocks for 32K, 64K, 128K
        so every smaller table is an exact contiguous slice centered inside the larger one.
      - For each length, create two prompts (q1 asking key1, q2 asking key2) with
        byte-identical body, identical rendered prompt token length, identical question
        offsets, and exact response-boundary candidate tokenization.
    """
    if (out_dir / "dataset_meta.json").exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing Phase 1B dataset: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    for ln_name in lengths:
        if ln_name not in LENGTH_SPECS:
            raise ValueError(f"Unsupported length label: {ln_name!r}")

    used_uuids: set[str] = set(forbidden_uuids or set())
    forb_hashes: set[str] = set(forbidden_prompt_hashes or set())
    seen_prompt_hashes: set[str] = set()

    max_rows = max(LENGTH_SPECS[l] for l in lengths)
    items: list[dict[str, Any]] = []
    prompts: list[dict[str, Any]] = []

    for t_idx, gen_seed in enumerate(seeds):
        rng = random.Random(int(gen_seed))
        table_id = f"{split_name}_t{t_idx:03d}"

        # 1. Draw pair1 and pair2 with exact matched key token lengths and value token lengths
        #    (both standalone AND inside the question / row template!)
        key1 = _draw_unique_uuid(rng, used_uuids)
        key1_len = len(tokenizer.encode(key1, add_special_tokens=False))
        # Ensure key1 itself has clean question boundaries
        q_pre = "What is the special magic uuid for "
        q_suf = " mentioned in the provided text?"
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
        val2 = _draw_token_matched_uuid(rng, used_uuids, tokenizer, val1_len)

        # Verify distinctness and find first distinguishing token index
        val1_ids = [int(x) for x in tokenizer.encode(val1, add_special_tokens=False)]
        val2_ids = [int(x) for x in tokenizer.encode(val2, add_special_tokens=False)]
        assert len(val1_ids) == len(val2_ids) == val1_len
        dist_idx = first_distinguishing_token_index(val1_ids, val2_ids)

        # Counterbalance physical order across tables:
        # even tables: pair1 at slot 0 (136), pair2 at slot 1 (144)
        # odd tables:  pair2 at slot 0 (136), pair1 at slot 1 (144)
        pair1_first = (t_idx % 2 == 0)
        slot_a, slot_b = CORE_PAIR_SLOTS
        core_rows: list[tuple[str, str]] = []
        for r in range(CORE_ROWS):
            if r == slot_a:
                core_rows.append((key1, val1) if pair1_first else (key2, val2))
            elif r == slot_b:
                core_rows.append((key2, val2) if pair1_first else (key1, val1))
            else:
                k = _draw_unique_uuid(rng, used_uuids)
                v = _draw_unique_uuid(rng, used_uuids)
                core_rows.append((k, v))

        # Generate nested outer prefix/suffix blocks symmetrically around core_rows
        # 16K: 280; 32K: +140/+140; 64K: +280/+280; 128K: +560/+560
        extra_per_side = (max_rows - CORE_ROWS) // 2
        pre_pool = [(_draw_unique_uuid(rng, used_uuids), _draw_unique_uuid(rng, used_uuids)) for _ in range(extra_per_side)]
        post_pool = [(_draw_unique_uuid(rng, used_uuids), _draw_unique_uuid(rng, used_uuids)) for _ in range(extra_per_side)]

        for ln_name in lengths:
            n_rows = LENGTH_SPECS[ln_name]
            pad = (n_rows - CORE_ROWS) // 2
            # Take the INNERMOST `pad` prefix rows (tail of pre_pool) and INNERMOST `pad` suffix rows (head of post_pool)
            # so 16K is literally centered inside 32K, 32K inside 64K, and 64K inside 128K!
            prefix_rows = pre_pool[extra_per_side - pad :] if pad > 0 else []
            suffix_rows = post_pool[:pad] if pad > 0 else []
            rows = prefix_rows + core_rows + suffix_rows
            assert len(rows) == n_rows

            # Verify strict uniqueness inside table
            all_u = [u for pair in rows for u in pair]
            if len(set(all_u)) != 2 * n_rows:
                raise ValueError(f"Duplicate UUID inside {table_id}/{ln_name}")

            p1_row_1based = pad + (slot_a if pair1_first else slot_b) + 1
            p2_row_1based = pad + (slot_b if pair1_first else slot_a) + 1
            assert rows[p1_row_1based - 1] == (key1, val1)
            assert rows[p2_row_1based - 1] == (key2, val2)

            body_text = HEADER_TEXT + "".join(_row_text(k, v) for k, v in rows)
            body_sha256 = sha256_text(body_text)

            # Group-shared sampling seed across q1 and q2 for this (table, length)
            group_key = f"{table_id}_{ln_name}"
            sampling_seed = derive_group_seed(group_key, run_seed=run_seed)

            # Counterbalance query execution order and candidate scoring order across tables
            q_order = ["q1", "q2"] if ((t_idx // 2) % 2 == 0) else ["q2", "q1"]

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
                    raise ValueError(f"Occurrence invariant failed on {group_key}_{q_tag}")

                p_hash = sha256_text(raw_prompt)
                if p_hash in forb_hashes or p_hash in seen_prompt_hashes:
                    raise ValueError(f"Prompt hash collision on {group_key}_{q_tag}")
                seen_prompt_hashes.add(p_hash)

                rendered = tokenizer.apply_chat_template(
                    [{"role": "user", "content": raw_prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                layout = build_phase1b_span_layout(
                    tokenizer=tokenizer,
                    rendered_prompt=rendered,
                    rows=rows,
                    requested_row_1based=req_row,
                    alternate_row_1based=alt_row,
                    query_key=q_key,
                )
                # Verify exact response-boundary tokenization for BOTH candidate values
                v1_ids_chk = _verify_response_boundary(tokenizer, rendered, val1)
                v2_ids_chk = _verify_response_boundary(tokenizer, rendered, val2)
                if v1_ids_chk != val1_ids or v2_ids_chk != val2_ids:
                    raise ValueError(f"Boundary candidate token IDs drifted on {group_key}_{q_tag}")
                if layout["input_tokens"] + 4096 > 262144:
                    raise ValueError(f"Prompt + 4096 > 262144 on {group_key}_{q_tag}")

                item_id = f"{group_key}_{q_tag}"
                # Store compact metadata (without full 2240-row token array in items_manifest to keep JSON clean)
                compact_spans = {
                    k: v
                    for k, v in layout.items()
                    if k != "rows"
                }
                compact_spans["distance_requested_to_query_tokens"] = int(
                    layout["last_question_pos"] - layout["requested_value_span"][0]
                )
                compact_spans["distance_alternate_to_query_tokens"] = int(
                    layout["last_question_pos"] - layout["alternate_value_span"][0]
                )
                built_pair[q_tag] = {
                    "item": {
                        "item_id": item_id,
                        "table_id": table_id,
                        "table_index": t_idx,
                        "length_label": ln_name,
                        "base_group_id": group_key,
                        "query_tag": q_tag,
                        "query_order": q_order,
                        "pair1_first_in_body": pair1_first,
                        "split": split_name,
                        "task": "niah_multikey_3",
                        "generator_seed": int(gen_seed),
                        "sampling_seed": int(sampling_seed),
                        "n_rows": n_rows,
                        "pad_rows_each_side": pad,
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
                        "orig_row75_key": rows[round(0.75 * (n_rows - 1))][0],
                        "orig_row75_value": rows[round(0.75 * (n_rows - 1))][1],
                        "body_sha256": body_sha256,
                        "prompt_sha256": p_hash,
                        "spans": compact_spans,
                    },
                    "prompt": {"item_id": item_id, "prompt_sha256": p_hash, "prompt": raw_prompt},
                }

            # STRICT MATCHED-PAIR INVARIANT: q1 and q2 must have identical lengths, offsets, and body!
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
                    raise ValueError(
                        f"Matched q1/q2 span mismatch on {group_key}.{field}: {s1[field]} != {s2[field]}"
                    )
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

    by_len_stats = {}
    for ln_name in lengths:
        sub = [it["spans"]["input_tokens"] for it in items if it["length_label"] == ln_name]
        by_len_stats[ln_name] = {
            "n_rows": LENGTH_SPECS[ln_name],
            "n_prompts": len(sub),
            "min_tokens": min(sub),
            "max_tokens": max(sub),
            "mean_tokens": round(sum(sub) / len(sub), 1),
        }

    meta = {
        "schema_version": "retrieval_v3_phase1b_nested_dataset_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": split_name,
        "seeds": [int(s) for s in seeds],
        "n_tables": len(seeds),
        "lengths": list(lengths),
        "core_rows": CORE_ROWS,
        "core_pair_slots_0based": list(CORE_PAIR_SLOTS),
        "run_seed": int(run_seed),
        "total_items": len(items),
        "by_length": by_len_stats,
        "items_manifest_sha256": sha256_file(man_p),
        "prompts_gz_sha256": sha256_file(prm_p),
    }
    if overwrite and meta_p.exists():
        meta_p.unlink()
    write_new_json(meta_p, meta)
    return meta


def load_phase1b_dataset(dataset_dir: Path) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, Any]]:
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
# Cache-Safe Two-Candidate Likelihood Comparison (Section C.4 & C.5)
# ---------------------------------------------------------------------------

def clone_hybrid_cache(past_kv: Any) -> Any:
    """
    Create a completely independent deep copy of LFM3's hybrid KV/conv cache so
    candidate scoring or replay NEVER mutates the source cache.
    """
    return copy.deepcopy(past_kv)


@torch.no_grad()
def score_candidates_from_preserved_cache(
    *,
    model: Any,
    past_kv: Any,
    last_logits: torch.Tensor,
    prompt_len: int,
    candidate_token_seqs: list[tuple[str, list[int]]],
    device: torch.device | str,
) -> dict[str, dict[str, Any]]:
    """
    Score an ordered list of `(label, token_ids)` continuations under the unchanged prompt,
    cloning `past_kv` independently for EVERY candidate (never mutating `past_kv`, even on
    the final candidate!).
    """
    first_logp = torch.log_softmax(last_logits[0].float(), dim=-1)
    results: dict[str, dict[str, Any]] = {}

    for label, ans_ids in candidate_token_seqs:
        if not ans_ids:
            raise ValueError(f"Empty token sequence for candidate {label!r}")
        tok_logps = [float(first_logp[ans_ids[0]].item())]
        if len(ans_ids) > 1:
            cand_kv = clone_hybrid_cache(past_kv)
            cont_in = torch.tensor([ans_ids[:-1]], device=device, dtype=torch.long)
            cont_pos = torch.arange(
                prompt_len, prompt_len + len(ans_ids) - 1, device=device, dtype=torch.long
            ).unsqueeze(0)
            cont_out = model(
                input_ids=cont_in,
                position_ids=cont_pos,
                past_key_values=cand_kv,
                use_cache=True,
            )
            cont_lp = torch.log_softmax(cont_out.logits[0].float(), dim=-1)
            for k in range(len(ans_ids) - 1):
                tok_logps.append(float(cont_lp[k, ans_ids[k + 1]].item()))
            del cand_kv, cont_out, cont_lp, cont_in, cont_pos
            if str(device).startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif str(device).startswith("mps") and hasattr(torch, "mps"):
                torch.mps.empty_cache()

        sum_lp = float(sum(tok_logps))
        mean_lp = sum_lp / len(tok_logps)
        results[label] = {
            "token_ids": [int(x) for x in ans_ids],
            "num_tokens": len(ans_ids),
            "token_logps": [round(x, 8) for x in tok_logps],
            "first_token_logp": round(tok_logps[0], 8),
            "sum_logp": round(sum_lp, 8),
            "mean_logp": round(mean_lp, 8),
        }
    return results


@torch.no_grad()
def score_single_candidate_independent_prefill(
    *,
    model: Any,
    prompt_ids: torch.Tensor,
    candidate_ids: list[int],
    prefill_chunk_size: int = 4096,
) -> dict[str, Any]:
    """
    Reference ground-truth scorer via a completely fresh independent prefill of
    `prompt_ids + candidate_ids[:-1]` (used on pilots/tests to verify exact parity
    against `score_candidates_from_preserved_cache`).
    """
    device = prompt_ids.device
    prompt_len = int(prompt_ids.shape[1])
    pkv, last_logits = chunked_prefill_with_cache(
        model, prompt_ids, prefill_chunk_size=prefill_chunk_size
    )
    first_logp = torch.log_softmax(last_logits[0].float(), dim=-1)
    tok_logps = [float(first_logp[candidate_ids[0]].item())]
    if len(candidate_ids) > 1:
        cont_in = torch.tensor([candidate_ids[:-1]], device=device, dtype=torch.long)
        cont_pos = torch.arange(
            prompt_len, prompt_len + len(candidate_ids) - 1, device=device, dtype=torch.long
        ).unsqueeze(0)
        cont_out = model(
            input_ids=cont_in,
            position_ids=cont_pos,
            past_key_values=pkv,
            use_cache=True,
        )
        cont_lp = torch.log_softmax(cont_out.logits[0].float(), dim=-1)
        for k in range(len(candidate_ids) - 1):
            tok_logps.append(float(cont_lp[k, candidate_ids[k + 1]].item()))
        del cont_out, cont_lp, cont_in, cont_pos
    del pkv, last_logits
    sum_lp = float(sum(tok_logps))
    return {
        "token_ids": [int(x) for x in candidate_ids],
        "num_tokens": len(candidate_ids),
        "token_logps": [round(x, 8) for x in tok_logps],
        "first_token_logp": round(tok_logps[0], 8),
        "sum_logp": round(sum_lp, 8),
        "mean_logp": round(sum_lp / len(tok_logps), 8),
    }


def evaluate_query_switch_table(
    *,
    q1_sum_v1: float,
    q1_sum_v2: float,
    q2_sum_v1: float,
    q2_sum_v2: float,
) -> dict[str, Any]:
    """
    Primary Section C.5 diagnostic per table:
      D(q) = log P(value1 | q) - log P(value2 | q)
      Success requires D(q1) > 0 AND D(q2) < 0. Ties (== 0) counted separately.
    """
    d_q1 = float(q1_sum_v1) - float(q1_sum_v2)
    d_q2 = float(q2_sum_v1) - float(q2_sum_v2)
    d_diff = d_q1 - d_q2

    def _pref(d: float) -> str:
        if d > 0.0:
            return "value1"
        if d < 0.0:
            return "value2"
        return "tie"

    p1, p2 = _pref(d_q1), _pref(d_q2)
    if p1 == "tie" or p2 == "tie":
        status = "tie"
    elif d_q1 > 0.0 and d_q2 < 0.0:
        status = "switched_both_correct"
    elif d_q1 < 0.0 and d_q2 > 0.0:
        status = "switched_inverted"
    elif d_q1 > 0.0 and d_q2 > 0.0:
        status = "fixed_value1"
    else:
        status = "fixed_value2"

    return {
        "D_q1": round(d_q1, 6),
        "D_q2": round(d_q2, 6),
        "D_diff_q1_minus_q2": round(d_diff, 6),
        "q1_preferred": p1,
        "q2_preferred": p2,
        "q1_correct_pref": bool(d_q1 > 0.0),
        "q2_correct_pref": bool(d_q2 < 0.0),
        "has_tie": bool(p1 == "tie" or p2 == "tie"),
        "switched_both_directions": bool(d_q1 > 0.0 and d_q2 < 0.0),
        "switch_status": status,
    }


# ---------------------------------------------------------------------------
# Natural-Generation UUID Token Span Locator (Section C.6)
# ---------------------------------------------------------------------------

def locate_natural_uuid_token_span(
    *,
    tokenizer: Any,
    generated_token_ids: list[int],
    raw_generation: str,
    target_uuid: str,
    occurrence: str = "last",
) -> dict[str, Any] | None:
    """
    Locate `target_uuid` inside `generated_token_ids` by cumulative token decoding.
    Returns 0-based `[tok_start, tok_end)` inside `generated_token_ids` and exact token IDs,
    or None if `target_uuid` does not occur in `raw_generation`.
    """
    raw_lo = (raw_generation or "").lower()
    needle = target_uuid.lower()
    if needle not in raw_lo or not generated_token_ids:
        return None
    char_start = raw_lo.rfind(needle) if occurrence == "last" else raw_lo.find(needle)
    char_end = char_start + len(needle)

    # Incremental prefix lengths via skip_special_tokens=True (matches runner.py raw_generation decode)
    cum_lens = [0]
    for i in range(1, len(generated_token_ids) + 1):
        cum_lens.append(len(tokenizer.decode(generated_token_ids[:i], skip_special_tokens=True)))

    # First token i whose cumulative decoded length strictly exceeds char_start
    tok_start = None
    tok_end = None
    for i in range(len(generated_token_ids)):
        if tok_start is None and cum_lens[i + 1] > char_start:
            tok_start = i
        if cum_lens[i + 1] >= char_end:
            tok_end = i + 1
            break
    if tok_start is None or tok_end is None or tok_start >= tok_end:
        return None

    span_ids = [int(x) for x in generated_token_ids[tok_start:tok_end]]
    dec_span = tokenizer.decode(span_ids, skip_special_tokens=True).lower()
    if needle not in dec_span:
        return None
    return {
        "gen_tok_start": int(tok_start),
        "gen_tok_end": int(tok_end),
        "span_token_ids": span_ids,
        "char_start": int(char_start),
        "char_end": int(char_end),
    }


# ---------------------------------------------------------------------------
# Extended 6-Global-Layer Streaming Probe (Section C.6)
# ---------------------------------------------------------------------------

def _phase1b_token_pools(layout: dict[str, Any], k_len: int) -> tuple[np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """
    UUID-only token labels over body rows strictly preceding `question_start`.
    Positive = key (+row), Negative = value (-row), Zero = non-body-UUID
    (header, template boilerplate, final question, chat suffix, and generated prefix).
    """
    labels = np.zeros(k_len, dtype=np.int32)
    q_start = int(layout["question_start"])
    for row_1based, (k_span, v_span) in enumerate(layout["rows"], 1):
        for (lo, hi), sign in ((k_span, 1), (v_span, -1)):
            if not (0 <= lo < hi <= q_start <= k_len) or labels[lo:hi].any():
                raise ValueError(f"Invalid or overlapping UUID span at row {row_1based}")
            labels[lo:hi] = sign * row_1based

    req_row = int(layout["landmarks"]["requested"])
    masks = {"key": labels > 0, "value": labels < 0, "any": labels != 0}
    pools: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, mask in masks.items():
        gold = np.flatnonzero(mask & (np.abs(labels) == req_row))
        other = np.flatnonzero(mask & (np.abs(labels) != req_row))
        if not len(gold) or not len(other):
            raise ValueError(f"Missing {name} pool")
        pools[name] = (gold, other)
    return labels, pools


def measure_phase1b_query_row(
    *,
    logits_total: torch.Tensor,
    logits_rot: torch.Tensor,
    logits_nope: torch.Tensor,
    layout: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Compute per-head full-causal-softmax telemetry at one query position (H x K)
    tracking:
      - bos_header_mass, final_question_mass, query_key_mass, generated_prefix_mass
      - landmarks: requested, alternate, first, and optional actual_wrong
        (key/value/full-row mass, peak logit, rank in field pool)
      - UUID-only comparisons (any/key/value): requested vs strongest competitor
        (total, rot, nope margins, target_rank, competitor row/field)
      - Direct requested_minus_alternate margins (key & value: total, rot, nope)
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
        raise ValueError("Inconsistent attention logit decomposition")

    H, K = a.shape
    labels, pools = _phase1b_token_pools(layout, K)
    # Full causal softmax over ALL K keys [0..K-1] — NEVER renormalized over a subset!
    shifted = a - a.max(axis=1, keepdims=True)
    probs = np.exp(shifted)
    probs /= probs.sum(axis=1, keepdims=True)

    bos_lo, bos_hi = layout["bos_header_span"]
    fq_lo, fq_hi = layout["final_question_span"]
    qk_lo, qk_hi = layout["query_key_span"]
    prompt_len = int(layout["input_tokens"])

    def _span_mass(p_h: np.ndarray, lo: int, hi: int) -> float:
        lo_c, hi_c = max(0, lo), min(K, hi)
        return float(p_h[lo_c:hi_c].sum()) if hi_c > lo_c else 0.0

    key_mask = labels > 0
    val_mask = labels < 0
    per_head: list[dict[str, Any]] = []
    for h in range(H):
        scores = a[h]
        p_h = probs[h]

        def _peak(idx: np.ndarray) -> int:
            return int(idx[int(np.argmax(scores[idx]))])

        def _margin(i: int, j: int) -> dict[str, float]:
            return {
                "total": round(float(a[h, i] - a[h, j]), 6),
                "rot": round(float(rot[h, i] - rot[h, j]), 6),
                "nope": round(float(nope[h, i] - nope[h, j]), 6),
            }

        def _desc(pos: int) -> dict[str, Any]:
            return {
                "pos": int(pos),
                "row": abs(int(labels[pos])),
                "field": "key" if labels[pos] > 0 else "value",
                "logit": round(float(scores[pos]), 6),
                "mass": round(float(p_h[pos]), 8),
            }

        comparisons = {}
        for pname, (gold, other) in pools.items():
            i, j = _peak(gold), _peak(other)
            comparisons[pname] = {
                "target": _desc(i),
                "competitor": _desc(j),
                "margin": _margin(i, j),
                "target_rank": 1 + int(np.count_nonzero(scores[other] > scores[i])),
                "target_mass": round(float(p_h[gold].sum()), 8),
                "competitor_pool_mass": round(float(p_h[other].sum()), 8),
            }

        landmarks_out: dict[str, Any] = {}
        for lname, r1 in layout["landmarks"].items():
            k_span, v_span = layout["rows"][r1 - 1]
            full_lo, full_hi = layout["row_full_spans"][lname]
            k_peak = k_span[0] + int(np.argmax(scores[k_span[0] : k_span[1]]))
            v_peak = v_span[0] + int(np.argmax(scores[v_span[0] : v_span[1]]))
            landmarks_out[lname] = {
                "row": int(r1),
                "row_mass": round(_span_mass(p_h, full_lo, full_hi), 8),
                "key": {
                    "pos": int(k_peak),
                    "mass": round(_span_mass(p_h, k_span[0], k_span[1]), 8),
                    "logit": round(float(scores[k_peak]), 6),
                    "rank": 1 + int(np.count_nonzero(scores[key_mask] > scores[k_peak])),
                },
                "value": {
                    "pos": int(v_peak),
                    "mass": round(_span_mass(p_h, v_span[0], v_span[1]), 8),
                    "logit": round(float(scores[v_peak]), 6),
                    "rank": 1 + int(np.count_nonzero(scores[val_mask] > scores[v_peak])),
                },
            }

        req_vs_alt = {
            "key": _margin(landmarks_out["requested"]["key"]["pos"], landmarks_out["alternate"]["key"]["pos"]),
            "value": _margin(landmarks_out["requested"]["value"]["pos"], landmarks_out["alternate"]["value"]["pos"]),
        }

        per_head.append(
            {
                "head": int(h),
                "regions": {
                    "bos_header_mass": round(_span_mass(p_h, bos_lo, bos_hi), 8),
                    "final_question_mass": round(_span_mass(p_h, fq_lo, fq_hi), 8),
                    "query_key_mass": round(_span_mass(p_h, qk_lo, qk_hi), 8),
                    "generated_prefix_mass": round(_span_mass(p_h, prompt_len, K), 8) if K > prompt_len else 0.0,
                },
                "comparisons": comparisons,
                "landmarks": landmarks_out,
                "req_minus_alt": req_vs_alt,
            }
        )
    return per_head


@contextlib.contextmanager
def phase1b_streaming_probe_context(
    model: Any,
    *,
    capture_positions: list[int],
    layout: dict[str, Any],
    expected_global_layers: tuple[int, ...] | None = GLOBAL_LAYERS,
):
    """
    Zero-perturbation streaming probe across all 6 global layers (`[2, 6, 10, 14, 18, 22]`).
    Never materializes full attention matrices; computes exact float32 Q·K decomposition
    ONLY at `capture_positions`. Always restores original `self_attn.forward` in `finally`.
    """
    global_idxs = get_global_attention_layer_indices(model.config, expected_layers=expected_global_layers)
    capture_set = {int(p) for p in capture_positions}
    partial_rope = float(
        getattr(model.config, "rope_parameters", {}).get("full_attention", {}).get("partial_rotary_factor", 0.5)
    )
    state: dict[str, Any] = {
        "global_layers": global_idxs,
        "call_counts": {int(i): 0 for i in global_idxs},
        "telemetry": {},  # (layer_idx, abs_pos) -> list[per-head dict]
    }
    originals: dict[int, Any] = {}

    def _make_wrapped(layer_idx: int, attn_module: Any):
        mod_globals = attn_module.forward.__globals__
        apply_rotary = mod_globals["apply_rotary_pos_emb"]
        all_attn_fns = mod_globals["ALL_ATTENTION_FUNCTIONS"]
        eager_fn = mod_globals["eager_attention_forward"]

        def _wrapped_forward(
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor | None,
            past_key_values=None,
            **kwargs,
        ):
            state["call_counts"][layer_idx] += 1
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, attn_module.head_dim)

            query_states = attn_module.q_norm(attn_module.q_proj(hidden_states).view(*hidden_shape)).transpose(1, 2)
            key_states = attn_module.k_norm(attn_module.k_proj(hidden_states).view(*hidden_shape)).transpose(1, 2)
            value_states = attn_module.v_proj(hidden_states).view(*hidden_shape).transpose(1, 2)

            cos, sin = position_embeddings
            query_states, key_states = apply_rotary(query_states, key_states, cos, sin)

            if past_key_values is not None:
                key_states, value_states = past_key_values.update(key_states, value_states, attn_module.layer_idx)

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

            if capture_set:
                for q_local, abs_pos in enumerate(abs_positions):
                    if abs_pos not in capture_set:
                        continue
                    q_vec = query_states[0, :, q_local, :]
                    k_causal = key_states[0, :, : abs_pos + 1, :]
                    lt, lr, ln = decompose_qk_logits(
                        q_vec, k_causal, attn_module.scaling, partial_rotary_factor=partial_rope
                    )
                    state["telemetry"][(layer_idx, abs_pos)] = measure_phase1b_query_row(
                        logits_total=lt,
                        logits_rot=lr,
                        logits_nope=ln,
                        layout=layout,
                    )

            attention_interface = all_attn_fns.get_interface(
                attn_module.config._attn_implementation, eager_fn
            )
            attn_output, attn_weights = attention_interface(
                attn_module,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0,
                scaling=attn_module.scaling,
                sliding_window=attn_module.sliding_window,
                **kwargs,
            )
            gate = torch.sigmoid(attn_module.gate_proj(hidden_states)).unsqueeze(-1)
            gated_out = (attn_output * gate).reshape(*input_shape, -1).contiguous()
            return attn_module.o_proj(gated_out), attn_weights

        return _wrapped_forward

    for idx in global_idxs:
        mod = model.model.layers[idx].self_attn
        originals[idx] = ("forward" in mod.__dict__, mod.__dict__.get("forward"))
        mod.forward = _make_wrapped(idx, mod)

    try:
        yield state
    finally:
        for idx, (had_inst, orig) in originals.items():
            mod = model.model.layers[idx].self_attn
            if had_inst:
                mod.forward = orig
            else:
                mod.__dict__.pop("forward", None)

    missing_layers = [i for i, c in state["call_counts"].items() if c == 0]
    if missing_layers:
        raise RuntimeError(f"Phase 1B probe hook did not fire on global layer(s): {missing_layers}")


@torch.no_grad()
def verify_phase1b_probe_parity(
    *,
    model: Any,
    input_ids: torch.Tensor,
    layout: dict[str, Any],
    capture_positions: list[int],
    prefill_chunk_size: int = 4096,
    max_abs_tol: float = 1e-4,
    expected_global_layers: tuple[int, ...] | None = GLOBAL_LAYERS,
) -> dict[str, Any]:
    """Verify full-vocabulary logit parity between unhooked and Phase 1B probed prefill."""
    pkv_u, logits_u = chunked_prefill_with_cache(model, input_ids, prefill_chunk_size=prefill_chunk_size)
    del pkv_u
    with phase1b_streaming_probe_context(
        model,
        capture_positions=capture_positions,
        layout=layout,
        expected_global_layers=expected_global_layers,
    ) as st:
        pkv_h, logits_h = chunked_prefill_with_cache(model, input_ids, prefill_chunk_size=prefill_chunk_size)
    del pkv_h

    diff = (logits_u[0].float() - logits_h[0].float()).abs()
    max_abs = float(diff.max().item())
    top1_u = int(logits_u[0].argmax().item())
    top1_h = int(logits_h[0].argmax().item())
    top10_u = logits_u[0].topk(10).indices.tolist()
    top10_h = logits_h[0].topk(10).indices.tolist()
    passed = bool(max_abs <= max_abs_tol and top1_u == top1_h)
    return {
        "max_abs_diff": max_abs,
        "top1_agree": bool(top1_u == top1_h),
        "top10_agree": bool(top10_u == top10_h),
        "n_captured_keys": len(st["telemetry"]),
        "passed": passed,
    }


def summarize_frozen_layer14_role(role_layers: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Compute frozen Layer-14 head `(15, 12, 9, 2, 5, 14)` medians for one captured role."""
    l14 = role_layers["14"]
    fh = [l14[h] for h in FROZEN_LAYER14_HEADS]

    def _med(vals: list[float]) -> float:
        return round(float(np.median(vals)), 6)

    out = {
        "bos_header_mass": _med([x["regions"]["bos_header_mass"] for x in fh]),
        "final_question_mass": _med([x["regions"]["final_question_mass"] for x in fh]),
        "query_key_mass": _med([x["regions"]["query_key_mass"] for x in fh]),
        "generated_prefix_mass": _med([x["regions"]["generated_prefix_mass"] for x in fh]),
        "uuid_any_margin": _med([x["comparisons"]["any"]["margin"]["total"] for x in fh]),
        "uuid_key_margin": _med([x["comparisons"]["key"]["margin"]["total"] for x in fh]),
        "uuid_val_margin": _med([x["comparisons"]["value"]["margin"]["total"] for x in fh]),
        "req_minus_alt_key": _med([x["req_minus_alt"]["key"]["total"] for x in fh]),
        "req_minus_alt_val": _med([x["req_minus_alt"]["value"]["total"] for x in fh]),
        "req_key_mass": _med([x["landmarks"]["requested"]["key"]["mass"] for x in fh]),
        "req_val_mass": _med([x["landmarks"]["requested"]["value"]["mass"] for x in fh]),
        "alt_key_mass": _med([x["landmarks"]["alternate"]["key"]["mass"] for x in fh]),
        "alt_val_mass": _med([x["landmarks"]["alternate"]["value"]["mass"] for x in fh]),
        "first_val_mass": _med([x["landmarks"]["first"]["value"]["mass"] for x in fh]),
        "actual_wrong_val_mass": (
            _med([x["landmarks"]["actual_wrong"]["value"]["mass"] for x in fh])
            if "actual_wrong" in fh[0]["landmarks"]
            else None
        ),
        "actual_wrong_row_mass": (
            _med([x["landmarks"]["actual_wrong"]["row_mass"] for x in fh])
            if "actual_wrong" in fh[0]["landmarks"]
            else None
        ),
    }
    return out
