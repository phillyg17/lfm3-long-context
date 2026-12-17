"""
Retrieval v3 Phase 1 dense-UUID positional & instruction counterfactual generator,
token-span verifier, and reference-blind diagnostic classifier.

Key invariants (todo_retrieval_followup.md §Shared Controls & §Phase 1):
  - Exact v2 key/value template (`One of the special magic uuids for <k> is: <v>.`).
  - Unique UUID keys & values within every prompt and disjoint across all splits/v1/v2.
  - Variants A–F share the exact base group ID and sampling seed (`derive_group_seed`).
      * A: target near 50%, original final question.
      * B: swap ONLY row 0 (first) and designated 75% distractor; target & query fixed.
      * C: swap ONLY target (50%) and designated 10% distractor; first row fixed.
      * D: swap ONLY target (50%) and designated 90% distractor; first row fixed.
      * E: shuffle all distractors except row 0 (first); target fixed at exact A location.
      * F: repeat a concise lookup instruction immediately before final question; record exact token offset.
  - Exact post-chat-rendering token spans verified for BOS/header, first row, target row,
    designated 75% row, and query key.
  - Reference-blind extraction via frozen `final_answer_correct_v1` BEFORE accessing references,
    plus separate pragmatic labeling (`explicit_answer`, `clarification_request`, `refusal`,
    `abandoned_guess`, `example_mention`, `ambiguous_conflict`, `cap_hit_unclosed`, `no_uuid_prose`).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import random
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lfm3_lc.final_answer_scorer import (
    FINAL_ANSWER_SCORER_VERSION,
    score_final_answer_item,
)
from lfm3_lc.provenance import sha256_file, sha256_text, write_new_json
from lfm3_lc.scoring import score_response

UUID_RE = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE)
HEADER_TEXT = (
    "A special magic uuid is hidden within the following text. "
    "Make sure to memorize it. I will quiz you about the uuid afterwards.\n"
)
VARIANT_F_INSTRUCTION = (
    "Find the exact line matching the requested key uuid below and output only its paired value uuid.\n"
)

# Frozen historical Layer 14 retrieval heads from Phase 4/5 (verified valid in [0..15] on LFM3-1.7B)
FROZEN_LAYER14_HEADS: tuple[int, ...] = (15, 12, 9, 2, 5, 14)


def derive_group_seed(base_group_id: str, run_seed: int = 42) -> int:
    """Deterministic per-group sampling seed shared across paired variants A–F and both arms."""
    digest = hashlib.sha256(f"{int(run_seed)}::{base_group_id}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % (2**31 - 1)


def _deterministic_uuid(rng: random.Random) -> str:
    # Deterministic UUIDv4-formatted hex string (exact 36 chars, lowercase, matching RULER)
    raw = rng.getrandbits(128)
    # Set version 4 and RFC 4122 variant bits so it matches Python uuid.uuid4() format identically
    raw = (raw & ~(0xF << 76)) | (0x4 << 76)
    raw = (raw & ~(0x3 << 62)) | (0x2 << 62)
    return str(uuid.UUID(int=raw))


def _row_text(k: str, v: str) -> str:
    return f"One of the special magic uuids for {k} is: {v}.\n"


def _question_text(q_key: str, *, variant: str) -> str:
    q = f"What is the special magic uuid for {q_key} mentioned in the provided text?"
    if variant == "F":
        return VARIANT_F_INSTRUCTION + q
    return q


def build_variant_rows(
    base_rows: list[tuple[str, str]],
    *,
    variant: str,
    idx_10: int,
    idx_50: int,
    idx_75: int,
    idx_90: int,
    shuffle_seed: int,
) -> tuple[list[tuple[str, str]], int, int]:
    """
    Construct the exact row list for `variant` in {A, B, C, D, E, F}.
    Returns `(rows, target_row_0based, swap75_current_row_0based)`.
    """
    rows = list(base_rows)
    n = len(rows)
    if not (0 < idx_10 < idx_50 < idx_75 < idx_90 < n):
        raise ValueError(f"Invalid landmark indices: 0 < {idx_10} < {idx_50} < {idx_75} < {idx_90} < {n}")

    if variant in ("A", "F"):
        return rows, idx_50, idx_75
    if variant == "B":
        rows[0], rows[idx_75] = rows[idx_75], rows[0]
        return rows, idx_50, 0
    if variant == "C":
        rows[idx_50], rows[idx_10] = rows[idx_10], rows[idx_50]
        return rows, idx_10, idx_75
    if variant == "D":
        rows[idx_50], rows[idx_90] = rows[idx_90], rows[idx_50]
        return rows, idx_90, idx_75
    if variant == "E":
        # Shuffle all distractors EXCEPT row 0 (first) and EXCEPT idx_50 (target)
        movable = [i for i in range(1, n) if i != idx_50]
        rng = random.Random(shuffle_seed)
        shuffled = list(movable)
        rng.shuffle(shuffled)
        if shuffled == movable and len(movable) >= 2:
            shuffled[0], shuffled[1] = shuffled[1], shuffled[0]
        new_rows = list(rows)
        for dst, src in zip(movable, shuffled):
            new_rows[dst] = rows[src]
        orig_75_pair = base_rows[idx_75]
        new_75_pos = new_rows.index(orig_75_pair)
        return new_rows, idx_50, new_75_pos
    raise ValueError(f"Unknown variant: {variant!r}")


def _char_span_to_token_span(
    offsets: list[tuple[int, int]],
    char_start: int,
    char_end: int,
) -> list[int]:
    toks = [i for i, (s, e) in enumerate(offsets) if e > char_start and s < char_end]
    if not toks:
        raise ValueError(f"Failed to map char span [{char_start}, {char_end}) to tokens")
    return [toks[0], toks[-1] + 1]


def verify_and_locate_token_spans(
    *,
    tokenizer: Any,
    raw_prompt: str,
    rows: list[tuple[str, str]],
    target_row_0based: int,
    swap75_row_0based: int,
    query_key: str,
) -> dict[str, Any]:
    """
    Render via LFM3 chat template (`enable_thinking=False`), tokenize with offset mapping,
    and verify exact token spans for BOS/header, row 0, target row, designated-75% row,
    and query key.
    """
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": raw_prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    enc = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    input_ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    input_len = len(input_ids)

    content_start = rendered.find(HEADER_TEXT)
    if content_start < 0:
        raise ValueError("Rendered chat prompt missing HEADER_TEXT")
    row0_char_start = content_start + len(HEADER_TEXT)

    def _find_unique_in_rendered(needle: str, start_from: int = 0) -> tuple[int, int]:
        pos = rendered.find(needle, start_from)
        if pos < 0:
            raise ValueError(f"Needle not found in rendered prompt: {needle!r}")
        return pos, pos + len(needle)

    # Locate exact row starts by cumulative row lengths
    row_char_starts: list[int] = []
    cur = row0_char_start
    for k, v in rows:
        row_char_starts.append(cur)
        cur += len(_row_text(k, v))

    def _row_kv_spans(r_idx: int) -> tuple[list[int], list[int], list[int]]:
        k, v = rows[r_idx]
        r_start = row_char_starts[r_idx]
        r_txt = _row_text(k, v)
        r_end = r_start + len(r_txt)
        k_s = r_start + r_txt.index(k)
        v_s = r_start + r_txt.index(v)
        return (
            _char_span_to_token_span(offsets, r_start, r_end),
            _char_span_to_token_span(offsets, k_s, k_s + len(k)),
            _char_span_to_token_span(offsets, v_s, v_s + len(v)),
        )

    bos_header_span = _char_span_to_token_span(offsets, 0, row0_char_start)
    row0_span, row0_k_span, row0_v_span = _row_kv_spans(0)
    tgt_span, tgt_k_span, tgt_v_span = _row_kv_spans(target_row_0based)
    s75_span, s75_k_span, s75_v_span = _row_kv_spans(swap75_row_0based)

    q_char_start = cur
    q_key_s, q_key_e = _find_unique_in_rendered(query_key, start_from=q_char_start)
    q_mark_pos = rendered.find("?", q_key_e)
    if q_mark_pos < 0:
        raise ValueError("Missing '?' in rendered question")
    query_key_span = _char_span_to_token_span(offsets, q_key_s, q_key_e)
    last_question_span = _char_span_to_token_span(offsets, q_mark_pos, q_mark_pos + 1)
    last_question_pos = last_question_span[1] - 1
    last_prompt_pos = input_len - 1

    # Strict separation invariant: BOS/header must strictly precede row 0 tokens
    if bos_header_span[1] > row0_span[0]:
        # Adjust boundary to the exact start of row0_span[0] if newline merged into last header token
        bos_header_span = [0, row0_span[0]]

    # Sanity check: decoded target value span contains target value
    tgt_val = rows[target_row_0based][1]
    dec_tgt_v = tokenizer.decode(input_ids[tgt_v_span[0] : tgt_v_span[1]], skip_special_tokens=False)
    if tgt_val not in dec_tgt_v:
        raise ValueError(f"Decoded target value span {dec_tgt_v!r} does not contain {tgt_val!r}")

    return {
        "input_tokens": input_len,
        "bos_header_span": bos_header_span,
        "first_row_span": row0_span,
        "first_key_span": row0_k_span,
        "first_value_span": row0_v_span,
        "target_row_span": tgt_span,
        "target_key_span": tgt_k_span,
        "target_value_span": tgt_v_span,
        "swap75_row_span": s75_span,
        "swap75_key_span": s75_k_span,
        "swap75_value_span": s75_v_span,
        "query_key_span": query_key_span,
        "last_question_pos": last_question_pos,
        "last_prompt_pos": last_prompt_pos,
        "distance_target_to_query_tokens": int(last_question_pos - tgt_v_span[0]),
    }


def generate_phase1_dataset(
    *,
    tokenizer: Any,
    out_dir: Path,
    split_name: str,
    n_groups: int,
    n_rows: int,
    variants: tuple[str, ...],
    seed_start: int,
    run_seed: int = 42,
    forbidden_uuids: set[str] | None = None,
    forbidden_prompt_hashes: set[str] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """
    Generate a verified, deterministic Retrieval v3 Phase 1 dataset with exact A–F variants,
    token spans, group-derived sampling seeds, and within-variant counterbalanced arm order.
    """
    if (out_dir / "dataset_meta.json").exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing v3 dataset: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    used_uuids: set[str] = set(forbidden_uuids or set())
    forb_hashes: set[str] = set(forbidden_prompt_hashes or set())

    idx_10 = max(1, round(0.10 * (n_rows - 1)))
    idx_50 = round(0.50 * (n_rows - 1))
    idx_75 = round(0.75 * (n_rows - 1))
    idx_90 = min(n_rows - 1, round(0.90 * (n_rows - 1)))

    items: list[dict[str, Any]] = []
    prompts: list[dict[str, Any]] = []
    seen_prompt_hashes: set[str] = set()

    for g_idx in range(n_groups):
        gen_seed = int(seed_start + g_idx)
        rng = random.Random(gen_seed)
        base_group_id = f"{split_name}_g{g_idx:03d}"
        group_sample_seed = derive_group_seed(base_group_id, run_seed=run_seed)

        # Generate unique (key, value) pairs for this group (disjoint from all prior groups & v1/v2)
        base_rows: list[tuple[str, str]] = []
        group_uuids: set[str] = set()
        for _ in range(n_rows):
            while True:
                k = _deterministic_uuid(rng)
                v = _deterministic_uuid(rng)
                if k != v and k not in used_uuids and v not in used_uuids:
                    used_uuids.add(k)
                    used_uuids.add(v)
                    group_uuids.add(k)
                    group_uuids.add(v)
                    base_rows.append((k, v))
                    break

        target_key, target_val = base_rows[idx_50]
        orig_row0_key, orig_row0_val = base_rows[0]
        orig_row75_key, orig_row75_val = base_rows[idx_75]

        # Track Variant A token length to compute exact F token offset
        a_input_tokens: int | None = None

        for v_idx, variant in enumerate(variants):
            rows, tgt_pos, s75_pos = build_variant_rows(
                base_rows,
                variant=variant,
                idx_10=idx_10,
                idx_50=idx_50,
                idx_75=idx_75,
                idx_90=idx_90,
                shuffle_seed=gen_seed * 31 + 17,
            )
            # Verify strict key/value uniqueness & query presence
            keys_v = [k for k, _ in rows]
            vals_v = [v for _, v in rows]
            if len(set(keys_v + vals_v)) != 2 * n_rows:
                raise ValueError(f"UUID collision inside {base_group_id}/{variant}")
            if rows[tgt_pos] != (target_key, target_val):
                raise ValueError(f"Target row mismatch in {base_group_id}/{variant}")
            if vals_v.count(target_val) != 1 or keys_v.count(target_key) != 1:
                raise ValueError(f"Target uniqueness violation in {base_group_id}/{variant}")

            raw_prompt = HEADER_TEXT + "".join(_row_text(k, v) for k, v in rows) + _question_text(target_key, variant=variant)
            # Verify target key appears exactly twice in raw prompt (its record + final question)
            if raw_prompt.count(target_key) != 2 or raw_prompt.count(target_val) != 1:
                raise ValueError(f"Prompt occurrence invariant failed on {base_group_id}/{variant}")

            p_hash = sha256_text(raw_prompt)
            if p_hash in forb_hashes or p_hash in seen_prompt_hashes:
                raise ValueError(f"Cross-split prompt hash collision on {base_group_id}/{variant}")
            seen_prompt_hashes.add(p_hash)

            spans = verify_and_locate_token_spans(
                tokenizer=tokenizer,
                raw_prompt=raw_prompt,
                rows=rows,
                target_row_0based=tgt_pos,
                swap75_row_0based=s75_pos,
                query_key=target_key,
            )
            if variant == "A":
                a_input_tokens = spans["input_tokens"]
            if spans["input_tokens"] + 4096 > 262144:
                raise ValueError(f"Prompt + 4096 exceeds 262144 on {base_group_id}/{variant}")

            # Counterbalance arm order WITHIN variant and group:
            # half of groups run baseline->scaled for each variant, half run scaled->baseline
            arm_order = ["baseline", "scaled"] if ((g_idx + v_idx) % 2 == 0) else ["scaled", "baseline"]
            item_id = f"{base_group_id}_{variant}"

            items.append(
                {
                    "item_id": item_id,
                    "base_group_id": base_group_id,
                    "group_index": g_idx,
                    "variant": variant,
                    "split": split_name,
                    "task": "niah_multikey_3",
                    "generator_seed": gen_seed,
                    "sampling_seed": group_sample_seed,
                    "arm_order": arm_order,
                    "n_rows": n_rows,
                    "target_row_1based": tgt_pos + 1,
                    "first_row_1based": 1,
                    "swap75_current_row_1based": s75_pos + 1,
                    "target_key": target_key,
                    "references": [target_val],
                    "orig_row1_key": orig_row0_key,
                    "orig_row1_value": orig_row0_val,
                    "orig_row75_key": orig_row75_key,
                    "orig_row75_value": orig_row75_val,
                    "current_first_key": rows[0][0],
                    "current_first_value": rows[0][1],
                    "current_row75_key": rows[idx_75][0],
                    "current_row75_value": rows[idx_75][1],
                    "token_offset_vs_A": (spans["input_tokens"] - a_input_tokens) if a_input_tokens is not None else 0,
                    "prompt_sha256": p_hash,
                    "spans": spans,
                }
            )
            prompts.append({"item_id": item_id, "prompt_sha256": p_hash, "prompt": raw_prompt})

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
    meta = {
        "schema_version": "retrieval_v3_phase1_dataset_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "split": split_name,
        "n_groups": n_groups,
        "n_rows": n_rows,
        "variants": list(variants),
        "total_items": len(items),
        "seed_start": seed_start,
        "run_seed": run_seed,
        "landmark_rows_1based": {
            "first": 1,
            "idx_10": idx_10 + 1,
            "idx_50": idx_50 + 1,
            "idx_75": idx_75 + 1,
            "idx_90": idx_90 + 1,
        },
        "input_tokens_min": min(in_lens),
        "input_tokens_max": max(in_lens),
        "input_tokens_mean": round(sum(in_lens) / len(in_lens), 1),
        "items_manifest_sha256": sha256_file(man_p),
        "prompts_gz_sha256": sha256_file(prm_p),
    }
    if overwrite and meta_p.exists():
        meta_p.unlink()
    write_new_json(meta_p, meta)
    return meta


def load_phase1_dataset(dataset_dir: Path) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, Any]]:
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
                raise ValueError(f"Corrupt prompt hash for {r['item_id']}")
            prompts[r["item_id"]] = r["prompt"]
    for it in items:
        if it["item_id"] not in prompts or sha256_text(prompts[it["item_id"]]) != it["prompt_sha256"]:
            raise ValueError(f"Manifest/prompt mismatch on {it['item_id']}")
    return items, prompts, meta


# ---------------------------------------------------------------------------
# Reference-blind pragmatic & source-row diagnostic classifier
# ---------------------------------------------------------------------------

_CLARIFICATION_RE = re.compile(
    r"(?:could you (?:please )?(?:share|provide|specify|clarify|tell me)|"
    r"please (?:provide|share|specify|clarify|tell me)|"
    r"which (?:uuid|key|one) (?:you(?:'re| are) referring to|do you want)|"
    r"if you can (?:share|tell me|point me)|"
    r"point me to the relevant uuid|"
    r"need (?:you to|more|the exact) (?:specify|clarify|uuid|key))",
    re.IGNORECASE,
)
_REFUSAL_RE = re.compile(
    r"(?:cannot (?:determine|find|locate|identify)|"
    r"can't (?:determine|find|locate|identify)|"
    r"don't have (?:enough information|the text|access)|"
    r"do not have (?:enough information|the text)|"
    r"not (?:enough information|provided|specified|mentioned) in the (?:text|prompt)|"
    r"unable to (?:find|determine|locate))",
    re.IGNORECASE,
)
_EXAMPLE_CUE_RE = re.compile(r"\(\s*e\.?g\.?\s*,?\s*(?:for\s+)?[`\"'*]*[0-9a-f]{8}-", re.IGNORECASE)
_EXPLICIT_FINAL_RE = re.compile(
    r"(?:special magic uuid(?: for [^\n:]+)?\s*(?:is|:)\s*[`\"'*]*([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})|"
    r"(?:the |final )?(?:answer|uuid)\s*(?:is|:)\s*[`\"'*]*([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})|"
    r"</think>\s*[`\"'*]*([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}))",
    re.IGNORECASE,
)


def classify_response_mode_blind(
    *,
    raw_generation: str,
    hit_cap: bool,
    extracted_uuid: str | None,
    scorer_reason: str,
) -> dict[str, Any]:
    """
    Reference-blind pragmatic classification of a raw generation BEFORE accessing any
    gold references or prompt row table.
    """
    txt = (raw_generation or "").strip()
    tail = txt[-400:] if len(txt) > 400 else txt
    uuids_in_text = [u.lower() for u in UUID_RE.findall(txt)]
    has_clar = bool(_CLARIFICATION_RE.search(tail))
    has_refusal = bool(_REFUSAL_RE.search(tail))
    has_example_cue = bool(_EXAMPLE_CUE_RE.search(tail))
    has_explicit_marker = bool(_EXPLICIT_FINAL_RE.search(tail)) or (
        bool(re.fullmatch(r"[`\"'*\s]*[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}[`\"'*.\s]*", txt, re.I))
    )

    if hit_cap:
        mode = "cap_hit_unclosed"
    elif scorer_reason == "unresolved_conflict":
        mode = "ambiguous_conflict"
    elif extracted_uuid is not None:
        if has_clar and not has_explicit_marker:
            mode = "clarification_request"
        elif has_refusal and not has_explicit_marker:
            mode = "refusal"
        elif has_example_cue and not has_explicit_marker:
            mode = "example_mention"
        else:
            mode = "explicit_answer"
    else:
        if has_clar:
            mode = "clarification_request"
        elif has_refusal:
            mode = "refusal"
        elif uuids_in_text:
            mode = "abandoned_guess"
        else:
            mode = "no_uuid_prose"

    return {
        "response_mode": mode,
        "has_clarification_cue": has_clar,
        "has_refusal_cue": has_refusal,
        "has_explicit_answer_marker": has_explicit_marker,
        "n_uuids_mentioned": len(uuids_in_text),
        "unique_uuids_mentioned": len(set(uuids_in_text)),
    }


def parse_prompt_rows(prompt_text: str) -> tuple[list[tuple[str, str]], str]:
    pair_re = re.compile(
        r"One of the special magic uuids for ([0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}) "
        r"is: ([0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12})\.",
        re.IGNORECASE,
    )
    q_re = re.compile(
        r"What is the special magic uuid for ([0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}) "
        r"mentioned in the provided text\?",
        re.IGNORECASE,
    )
    pairs = [(k.lower(), v.lower()) for k, v in pair_re.findall(prompt_text)]
    qs = [q.lower() for q in q_re.findall(prompt_text)]
    if len(qs) != 1 or not pairs:
        raise ValueError("Prompt does not match expected v2/v3 UUID key/value format")
    return pairs, qs[0]


def grade_phase1_item_offline(
    *,
    raw_generation: str,
    hit_cap: bool,
    stop_reason: str,
    item_meta: dict[str, Any],
    prompt_text: str,
    generated_token_ids: list[int] | None = None,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """
    Complete offline Phase 1 grading:
      1. Extract via frozen `final_answer_correct_v1` (strictly reference-blind extraction).
      2. Pragmatic classification (`response_mode`) strictly reference-blind.
      3. Map extracted UUID (if any) to exact prompt source row & base-group identity.
      4. Record first token of proposed answer when available.
    """
    refs = list(item_meta["references"])
    fac_res = score_final_answer_item(
        raw_generation=raw_generation,
        task="niah_multikey_3",
        references=refs,
        thinking_requested=False,
        template_opened_think=False,
        hit_cap=hit_cap,
        prompt_text=prompt_text,
    )
    legacy = score_response(
        raw_generation,
        task="niah_multikey_3",
        references=refs,
        thinking_requested=False,
        template_opened_think=False,
        hit_cap=hit_cap,
        stop_reason=stop_reason,
        track="ruler",
    )

    norm_ans = fac_res["normalized_answer"]
    extracted_uuid = (
        norm_ans.lower()
        if isinstance(norm_ans, str) and re.fullmatch(UUID_RE.pattern.strip(r"\b"), norm_ans, re.I)
        else None
    )
    blind_diag = classify_response_mode_blind(
        raw_generation=raw_generation,
        hit_cap=hit_cap,
        extracted_uuid=extracted_uuid,
        scorer_reason=fac_res["reason"],
    )

    # Map extracted UUID to source row (ONLY after extraction & blind classification!)
    pairs, q_key = parse_prompt_rows(prompt_text)
    keys = [k for k, _ in pairs]
    vals = [v for _, v in pairs]
    tgt_idx = keys.index(q_key)
    tgt_val = vals[tgt_idx]
    orig_row1_val = str(item_meta["orig_row1_value"]).lower()
    orig_row75_val = str(item_meta["orig_row75_value"]).lower()
    cur_first_val = vals[0]
    cur_75_idx = round(0.75 * (len(pairs) - 1))
    cur_75_val = vals[cur_75_idx]

    source_kind = "none"
    source_row_1based: int | None = None
    base_identity = "none"
    if extracted_uuid is not None:
        if extracted_uuid == tgt_val:
            source_kind = "target_value"
            source_row_1based = tgt_idx + 1
            base_identity = "target_val"
        elif extracted_uuid in vals:
            pos0 = vals.index(extracted_uuid)
            source_row_1based = pos0 + 1
            if pos0 == 0:
                source_kind = "first_value"
            elif pos0 == cur_75_idx:
                source_kind = "swap75_value"
            else:
                source_kind = "other_value"
            if extracted_uuid == orig_row1_val:
                base_identity = "orig_row1_val"
            elif extracted_uuid == orig_row75_val:
                base_identity = "orig_row75_val"
            else:
                base_identity = "other_val"
        elif extracted_uuid in keys:
            pos0 = keys.index(extracted_uuid)
            source_row_1based = pos0 + 1
            if extracted_uuid == q_key:
                source_kind = "query_key"
            elif pos0 == 0:
                source_kind = "first_key"
            elif pos0 == cur_75_idx:
                source_kind = "swap75_key"
            else:
                source_kind = "other_key"
            base_identity = "key_uuid"
        else:
            source_kind = "absent_uuid"
            base_identity = "absent_uuid"

    first_ans_tok_id: int | None = None
    first_ans_tok_str: str | None = None
    if extracted_uuid is not None and tokenizer is not None:
        enc_u = tokenizer.encode(extracted_uuid, add_special_tokens=False)
        if enc_u:
            first_ans_tok_id = int(enc_u[0])
            first_ans_tok_str = tokenizer.decode([first_ans_tok_id], skip_special_tokens=False)
    elif generated_token_ids and tokenizer is not None:
        first_ans_tok_id = int(generated_token_ids[0])
        first_ans_tok_str = tokenizer.decode([first_ans_tok_id], skip_special_tokens=False)

    return {
        "item_id": item_meta["item_id"],
        "base_group_id": item_meta["base_group_id"],
        "variant": item_meta["variant"],
        "n_rows": len(pairs),
        "target_row_1based": tgt_idx + 1,
        "scorer_version": FINAL_ANSWER_SCORER_VERSION,
        "official_score": fac_res["official_score"],
        "strict_completion_score": fac_res["strict_completion_score"],
        "final_answer_correct": int(fac_res["final_answer_correct"]),
        "scorer_reason": fac_res["reason"],
        "extracted_span": fac_res["extracted_span"],
        "extracted_uuid": extracted_uuid,
        "uuid_source_kind": source_kind,
        "uuid_source_row_1based": source_row_1based,
        "uuid_base_identity": base_identity,
        "matches_current_first_value": extracted_uuid == cur_first_val,
        "matches_current_row75_value": extracted_uuid == cur_75_val,
        "hit_cap": bool(hit_cap),
        "stop_reason": stop_reason,
        "has_repetition": bool(legacy["repetition_flag"]),
        "first_answer_token_id": first_ans_tok_id,
        "first_answer_token_str": first_ans_tok_str,
        **blind_diag,
    }


def verify_saved_v3_shard(
    shard_dest: Path,
    expected_hashes: dict[str, str],
    expected_cap: int,
    expected_fingerprint: str = "877972c76376710f377f06b5",
) -> list[dict[str, Any]]:
    """Strictly verify a completed v3 Phase 1 shard directory (hashes, pairs, hooks, binding)."""
    summary = json.loads((shard_dest / "summary.json").read_text(encoding="utf-8"))
    resp_p = shard_dest / "raw/responses.jsonl"
    if sha256_file(resp_p) != summary["responses_jsonl_sha256"]:
        raise ValueError(f"SHA256 mismatch on responses.jsonl in {shard_dest}")
    rows = [json.loads(ln) for ln in resp_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    expected_keys = {(iid, arm) for iid in expected_hashes for arm in ("baseline", "scaled")}
    actual_keys = {(r["item_id"], r["arm"]) for r in rows}
    if expected_keys != actual_keys or len(rows) != len(expected_keys):
        raise ValueError(f"Missing or duplicate pairs in {shard_dest}: {len(rows)} vs {len(expected_keys)}")
    binding = summary["binding"]
    if binding["checkpoint_fingerprint"] != expected_fingerprint or int(binding["max_new_tokens"]) != int(expected_cap):
        raise ValueError(f"Binding fingerprint/cap mismatch in {shard_dest}")
    for r in rows:
        if r["prompt_sha256"] != expected_hashes[r["item_id"]]:
            raise ValueError(f"prompt_sha256 mismatch on {r['item_id']}")
        active = {int(k) for k, v in (r.get("hook_call_counts") or {}).items() if int(v) > 0}
        exp = {2, 6, 10, 14, 18, 22} if r["arm"] == "scaled" else set()
        if active != exp:
            raise ValueError(f"Unexpected hook layers on {r['item_id']}/{r['arm']}: {active}")
    return rows
