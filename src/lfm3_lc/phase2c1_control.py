"""
Phase 2C-1 Matched Prose Control Core Library (`todo_retrieval_phase2c1_control.md`):
  - Verifies parent Phase 2C-1 §4 input hashes and pairs `mid_0` prose prompts with
    matching `mid_1118` dense references across `timing_64k` (2 pairs) and `dev_64k` (8 pairs).
  - Calls pinned `build_phase2c_line_mask_spec(..., arm="mask_all_1118")` strictly on the
    dense reference, reuses its sorted blocked token indices on `mid_0`, independently maps
    both complete target lines (including terminating `\n`) in prose via tokenizer offsets,
    proves exact set equality with prose body minus those lines, and compares token IDs at
    EVERY retained absolute position between dense and prose.
  - Builds the exact 16-cell paired schedule (4 dev tables x 2 queries x 2 arms), preserving
    original query order, candidate order, and `derive_group_seed(base_group_id, 42)`,
    alternating first arm by table parity and reversing on each table's second query,
    grouped into two sequential two-table shards (`shard_0: t000,t001`, `shard_1: t002,t003`).
  - Implements the predeclared five-outcome decision rule (`INVALID_OR_INCOMPLETE`,
    `BASELINE_INCONCLUSIVE`, `SUBSTANTIAL_MASKING_HARM`, `PROSE_RETRIEVAL_PRESERVED`, `MIXED`).
  - Implements the predeclared per-arm forecast formula and persistent cumulative budget
    journal (zero remote imports) with immutable stop flags, locked policy SHA256, dated
    billing baseline, and append-only cost records across launcher restarts.
"""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from bisect import bisect_left, bisect_right
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lfm3_lc.modal_budget import PROMO_SAFETY_RESERVE_USD, compute_entry_cost_usd
from lfm3_lc.provenance import sha256_file, sha256_json, sha256_text
from lfm3_lc.v3_budget import (
    MODAL_A10_USD_PER_SEC,
    OVERALL_V3_CEILING_USD,
    PHASE_CEILINGS_USD,
)

# ---------------------------------------------------------------------------
# Pinned Constants & Reference Hashes
# ---------------------------------------------------------------------------

EXPECTED_MODEL_ID = "LiquidAI/LFM3-1.7B"
EXPECTED_MODEL_REVISION = "f382538cba9c99c6706a608e91c567c7b530b751"
EXPECTED_CHECKPOINT_FINGERPRINT = "877972c76376710f377f06b5"

CONTROL_CONDITION = "mid_0"
REFERENCE_DENSE_CONDITION = "mid_1118"
CONTROL_ARMS: tuple[str, str] = ("baseline_unhooked", "mask_prose_keep_two")

TIMING_SEED = 322000
DEV_SEEDS: tuple[int, ...] = (322100, 322101, 322102, 322103)
DEV_TABLES: tuple[str, ...] = (
    "phase2b1_dev_64k_t000",
    "phase2b1_dev_64k_t001",
    "phase2b1_dev_64k_t002",
    "phase2b1_dev_64k_t003",
)
SHARD_TABLE_GROUPS: dict[str, tuple[str, str]] = {
    "shard_0": ("phase2b1_dev_64k_t000", "phase2b1_dev_64k_t001"),
    "shard_1": ("phase2b1_dev_64k_t002", "phase2b1_dev_64k_t003"),
}

# Parent Phase 2C-1 §4 input dataset & reference hashes (9/9)
EXPECTED_PHASE2B1_DATA_HASHES: dict[str, str] = {
    "allocation_audit.json": "062ef9eee00be568b9bc56911a0c9178db540a6b6933a05da5e77f73d6e3b1b9",
    "timing_64k/items_manifest.jsonl": "3a8c440424b735276191a3c035f739265465b09d677bdc7af17e04de3d259c6d",
    "timing_64k/prompts.jsonl.gz": "fb035984ed80852b1c4b79a168383202676232c87859d21d071f74284815b8a1",
    "timing_64k/dataset_meta.json": "c31d5bd05ea697db10bf0132898a1c1fa49870bb3331864d74d5240d39262ffd",
    "dev_64k/items_manifest.jsonl": "58d5cfb8cd31b078d4a90da512e7c88c460db69bba8f6ffc98b30d04ec5d2f72",
    "dev_64k/prompts.jsonl.gz": "9b4e72ca7fda591cf6bb5b0099d57d9760e32cb006df85fbbd9892f63455a8d1",
    "dev_64k/dataset_meta.json": "d2392882aa0acb22a172ec1c44e19565fa50d3a6ea97f73561865929f5e72af1",
}
EXPECTED_PHASE2B1_GENERATOR_SHA256 = "7c455cbb34bf212e42ea2fdc3ca21e7be1c55068d60aaff708ef8b1db8b90020"
EXPECTED_PHASE2B1_SOURCE_SHA256 = "8d31e1b660e0f2180bcca6d238e18f77921df9d158611582b860da1762b6d3dd"
EXPECTED_HISTORICAL_CONTEXT_HASHES: dict[str, str] = {
    "results/retrieval_v3/phase2b1/probe_cuda/raw/layer14_probe.jsonl": "863ccfd3d02e77048ed36b17aee8b1b25497e1b064e4da093a03e5d4fd0fa598",
    "reports/retrieval_v3/phase2b1/phase2b1_items.csv": "82e2757d855ee1863eb2fdbae8ed7df9c6aa25074e4afc05907f01485c44c478",
    "results/retrieval_v3/phase2c1/analysis_summary.json": "5b9125495a4f5f978db92fa6f9a29cc91fa3efe3fd53c2eda6a1ec85198a0aba",
}

# Full 64-char dense full-mask SHA256 hashes from parent Phase 2C-1 §5 and visible prompt token counts (§2.4)
PARENT_PHASE2C1_EXPECTED_MASKS: dict[tuple[str, str], dict[str, Any]] = {
    ("timing_64k", "phase2b1_timing_64k_t000"): {
        "mask_sha256": "af024ddf1d55783c11754d0fc7c5fce4ac36cf74d0e5ef7fe013dc66c9a2309a",
        "visible_prompt_tokens": 190,
        "seed": TIMING_SEED,
    },
    ("dev_64k", "phase2b1_dev_64k_t000"): {
        "mask_sha256": "bffd67b1612998fb4c819b9d3245806e2f75218fa69a9204e4a77cee676010ce",
        "visible_prompt_tokens": 190,
        "seed": 322100,
    },
    ("dev_64k", "phase2b1_dev_64k_t001"): {
        "mask_sha256": "1fdd7cc9c7e12b3043247bdb63a213259fdaec001b19be8ad3b9322bcc3403c5",
        "visible_prompt_tokens": 183,
        "seed": 322101,
    },
    ("dev_64k", "phase2b1_dev_64k_t002"): {
        "mask_sha256": "2008917a2dbf71b8c03232f947a4e0e3b4ff7fef02f2790466d0849e0b5c9f85",
        "visible_prompt_tokens": 202,
        "seed": 322102,
    },
    ("dev_64k", "phase2b1_dev_64k_t003"): {
        "mask_sha256": "9145799f580bc3a8884749c14de34dcefa354eca4167b183e8d041e7fc358706",
        "visible_prompt_tokens": 192,
        "seed": 322103,
    },
}

# Predeclared planning & budget policy constants (§5)
FORECAST_FORMULA_VERSION = "phase2c1_control_per_arm_v1"
PROPOSED_STUDY_CEILING_USD = 0.75
PILOT_MAX_TIMEOUT_SECONDS = 450
SHARD_MAX_TIMEOUT_SECONDS = 720
PER_JOB_OVERHEAD_USD = 0.02
CONTINGENCY_FACTOR = 1.25
PLANNING_OUTPUT_TOKENS_BY_ARM: dict[str, float] = {
    "baseline_unhooked": 23.25,
    "mask_prose_keep_two": 2089.5,
}
# Empirical A10 speeds measured in the passing Option-A pilot (`cuda_pilot_report.json`)
PLANNING_A10_SPEEDS_BY_ARM: dict[str, dict[str, float]] = {
    "baseline_unhooked": {
        "prefill_s": 8.900,
        "cand_s": 9.095,
        "decode_s_per_tok": 0.02964,
    },
    "mask_prose_keep_two": {
        "prefill_s": 8.994,
        "cand_s": 9.198,
        "decode_s_per_tok": 0.03039,
    },
}
PLANNING_PILOT_ACTIVE_SECONDS = 175.0
DEFAULT_JOB_STARTUP_SECONDS = 30.0
DEFAULT_JOB_EXPORT_SECONDS = 20.0
DEFAULT_JOB_SHUTDOWN_SECONDS = 10.0


class BudgetStopActiveError(RuntimeError):
    """Raised when a persistent stop_flag is active on the budget journal."""


class PolicyMutationError(ValueError):
    """Raised when a resumed process attempts to alter locked forecast policy or timeouts."""


# ---------------------------------------------------------------------------
# Input Provenance Verification (§2.1)
# ---------------------------------------------------------------------------


def verify_phase2c1_control_input_hashes(
    data_root: Path,
    *,
    repo_root: Path | None = None,
    verify_historical_context_files: bool = True,
) -> dict[str, str]:
    """
    Verify all parent Phase 2C-1 §4 input hashes (7 Phase 2B.1 dataset/audit files +
    generator/source provenance inside `allocation_audit.json`, plus optional historical
    context files when `repo_root` is provided).
    """
    audit_p = data_root / "allocation_audit.json"
    if not audit_p.is_file():
        raise FileNotFoundError(f"Missing allocation_audit.json in {data_root}")
    audit_sha = sha256_file(audit_p)
    if audit_sha != EXPECTED_PHASE2B1_DATA_HASHES["allocation_audit.json"]:
        raise ValueError(
            f"allocation_audit.json hash mismatch: {audit_sha} != "
            f"{EXPECTED_PHASE2B1_DATA_HASHES['allocation_audit.json']}"
        )
    audit = json.loads(audit_p.read_text(encoding="utf-8"))
    if audit.get("generator_sha256") != EXPECTED_PHASE2B1_GENERATOR_SHA256:
        raise ValueError(f"Unexpected generator_sha256 in audit: {audit.get('generator_sha256')}")
    if audit.get("source_sha256") != EXPECTED_PHASE2B1_SOURCE_SHA256:
        raise ValueError(f"Unexpected source_sha256 in audit: {audit.get('source_sha256')}")

    verified: dict[str, str] = {
        "allocation_audit.json": audit_sha,
        "audit_generator_sha256": EXPECTED_PHASE2B1_GENERATOR_SHA256,
        "audit_source_sha256": EXPECTED_PHASE2B1_SOURCE_SHA256,
    }
    for rel, ref_sha in EXPECTED_PHASE2B1_DATA_HASHES.items():
        if rel == "allocation_audit.json":
            continue
        if (audit.get("outputs") or {}).get(rel) != ref_sha:
            raise ValueError(
                f"allocation_audit.json outputs mismatch on {rel}: "
                f"{(audit.get('outputs') or {}).get(rel)} != {ref_sha}"
            )
        target = data_root / rel
        if not target.is_file():
            raise FileNotFoundError(f"Missing required Phase 2B.1 dataset file: {target}")
        actual = sha256_file(target)
        if actual != ref_sha:
            raise ValueError(f"Dataset SHA256 mismatch on {rel}: {actual} != {ref_sha}")
        verified[rel] = actual

    if repo_root is not None:
        gen_p = repo_root / "scripts/prepare_retrieval_v3_phase2b1.py"
        if gen_p.is_file():
            g_sha = sha256_file(gen_p)
            if g_sha != EXPECTED_PHASE2B1_GENERATOR_SHA256:
                raise ValueError(f"On-disk prepare_retrieval_v3_phase2b1.py drifted: {g_sha}")
            verified["scripts/prepare_retrieval_v3_phase2b1.py"] = g_sha
        if verify_historical_context_files:
            for rel, ref_sha in EXPECTED_HISTORICAL_CONTEXT_HASHES.items():
                p = repo_root / rel
                if not p.is_file():
                    raise FileNotFoundError(f"Missing historical context file: {p}")
                actual = sha256_file(p)
                if actual != ref_sha:
                    raise ValueError(f"Historical context hash mismatch on {rel}: {actual} != {ref_sha}")
                verified[rel] = actual
    return verified


# ---------------------------------------------------------------------------
# Mask Construction & Local Alignment Proof (§2.1–§2.4)
# ---------------------------------------------------------------------------


def _sha256_ints(vals: list[int]) -> str:
    payload = json.dumps(vals, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def render_phase2c1_control_prompt(tokenizer: Any, raw_prompt: str) -> str:
    """Render user prompt with pinned LFM3 chat template and thinking disabled (no assistant prefix)."""
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": raw_prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    expected_suffix = "<|im_start|>assistant\n<think></think>"
    if not rendered.endswith(expected_suffix):
        raise ValueError(
            f"Unexpected LFM3 chat template suffix for enable_thinking=False: {rendered[-60:]!r}"
        )
    return rendered


def map_prose_target_lines_independently(
    *,
    tokenizer: Any,
    rendered_prose: str,
    prose_item_meta: dict[str, Any],
) -> dict[str, Any]:
    """
    Independently map the two complete target lines (including terminating `\n`) in a rendered
    `mid_0` prose prompt using tokenizer `offset_mapping`, without invoking the 1,120-line
    dense parser (`build_phase2c_line_mask_spec`) and without relabeling prose as dense.
    """
    from lfm3_lc.phase2b import HEADER_TEXT, UUID_RE, _question_text, _row_text, build_phase2b_span_layout
    from lfm3_lc.phase2b1 import parse_all_prompt_records

    if prose_item_meta.get("condition") != CONTROL_CONDITION:
        raise ValueError(
            f"Prose control target mapper requires condition={CONTROL_CONDITION!r}, "
            f"got {prose_item_meta.get('condition')!r}"
        )
    if int(prose_item_meta.get("n_distractor_uuid_rows", -1)) != 0 or str(prose_item_meta.get("background_kind", "")) != "0":
        raise ValueError(
            f"Refusing non-prose metadata on {prose_item_meta.get('item_id')}: "
            f"n_distractor_uuid_rows={prose_item_meta.get('n_distractor_uuid_rows')}, "
            f"background_kind={prose_item_meta.get('background_kind')!r}"
        )

    enc = tokenizer(rendered_prose, add_special_tokens=False, return_offsets_mapping=True)
    input_ids = [int(x) for x in enc["input_ids"]]
    offsets = enc["offset_mapping"]
    starts, ends = zip(*offsets)
    n_tok = len(input_ids)
    sp = prose_item_meta["spans"]
    if n_tok != int(sp["input_tokens"]):
        raise ValueError(
            f"Rendered prose token count mismatch on {prose_item_meta['item_id']}: "
            f"{n_tok} != {sp['input_tokens']}"
        )
    if any(x > y for x, y in zip(ends, starts[1:])):
        raise ValueError(f"Non-monotonic tokenizer offsets on {prose_item_meta['item_id']}")

    # Independently re-verify key/value/header/question spans via Phase 2B offset mapper
    recomputed_spans = build_phase2b_span_layout(
        tokenizer=tokenizer,
        rendered_prompt=rendered_prose,
        requested_key=prose_item_meta["target_key"],
        requested_value=prose_item_meta["references"][0],
        alternate_key=prose_item_meta["alternate_key"],
        alternate_value=prose_item_meta["alternate_value"],
        first_key=prose_item_meta.get("current_first_key"),
        first_value=prose_item_meta.get("current_first_value"),
    )
    for k in (
        "input_tokens",
        "bos_header_span",
        "final_question_span",
        "query_key_span",
        "question_start",
        "last_question_pos",
        "last_prompt_pos",
        "requested_key_span",
        "requested_value_span",
        "alternate_key_span",
        "alternate_value_span",
    ):
        if recomputed_spans[k] != sp[k]:
            raise ValueError(
                f"Prose span mismatch on {prose_item_meta['item_id']}.{k}: "
                f"recomputed={recomputed_spans[k]} != saved={sp[k]}"
            )

    header_start = rendered_prose.index(HEADER_TEXT)
    body_start = header_start + len(HEADER_TEXT)
    q_text = _question_text(prose_item_meta["target_key"], variant="A")
    q_char_start = rendered_prose.index(q_text, body_start)
    body_slice = rendered_prose[body_start:q_char_start]

    bos_lo, bos_hi = int(sp["bos_header_span"][0]), int(sp["bos_header_span"][1])
    q_start_tok = int(sp["question_start"])
    if bos_lo != 0 or starts[bos_hi] != body_start or starts[q_start_tok] != q_char_start:
        raise ValueError(
            f"Prose header/question char-token alignment mismatch on {prose_item_meta['item_id']}: "
            f"bos=[{bos_lo},{bos_hi}) starts[bos_hi]={starts[bos_hi]} body_start={body_start} "
            f"starts[q_start]={starts[q_start_tok]} q_char_start={q_char_start}"
        )

    # Confirm prose body has ONLY the 4 target UUIDs and ONLY the 2 target record lines
    body_uuids = UUID_RE.findall(body_slice)
    if len(body_uuids) != 4:
        raise ValueError(
            f"Expected exactly 4 UUIDs in mid_0 prose body on {prose_item_meta['item_id']}, found {len(body_uuids)}"
        )
    recs = parse_all_prompt_records(body_slice)
    if len(recs) != 2:
        raise ValueError(
            f"Expected exactly 2 target record lines in mid_0 prose body on {prose_item_meta['item_id']}, found {len(recs)}"
        )

    req_pair = (prose_item_meta["target_key"].lower(), prose_item_meta["references"][0].lower())
    alt_pair = (prose_item_meta["alternate_key"].lower(), prose_item_meta["alternate_value"].lower())

    req_line_span: list[int] | None = None
    alt_line_span: list[int] | None = None
    target_line_spans: list[list[int]] = []

    for rec in recs:
        c_lo = body_start + int(rec["line_span_char"][0])
        c_hi = body_start + int(rec["line_span_char"][1]) + 1  # include terminating '\n'
        if c_hi > q_char_start or rendered_prose[c_hi - 1] != "\n":
            raise ValueError(
                f"Target line missing terminating newline on {prose_item_meta['item_id']}: "
                f"char=[{c_lo},{c_hi})"
            )
        expected_line = _row_text(rec["key"], rec["value"])
        if rendered_prose[c_lo:c_hi] != expected_line:
            raise ValueError(
                f"Target line text mismatch on {prose_item_meta['item_id']}: "
                f"{rendered_prose[c_lo:c_hi]!r} != {expected_line!r}"
            )
        t_lo = int(bisect_right(ends, c_lo))
        t_hi = int(bisect_left(starts, c_hi))
        if (
            t_lo >= t_hi
            or starts[t_lo] != c_lo
            or ends[t_hi - 1] != c_hi
            or any(x < y for x, y in zip(ends[t_lo : t_hi - 1], starts[t_lo + 1 : t_hi]))
        ):
            raise ValueError(
                f"Target line token boundary straddle/gap on {prose_item_meta['item_id']}: "
                f"char=[{c_lo},{c_hi}) tok=[{t_lo},{t_hi})"
            )
        if not (bos_hi <= t_lo < t_hi <= q_start_tok):
            raise ValueError(
                f"Target line span [{t_lo},{t_hi}) outside prose body [{bos_hi},{q_start_tok})"
            )

        pair = (rec["key"].lower(), rec["value"].lower())
        if pair == req_pair:
            if not (t_lo <= sp["requested_key_span"][0] and sp["requested_value_span"][1] <= t_hi):
                raise ValueError("Requested key/value span outside independently mapped prose target line")
            req_line_span = [t_lo, t_hi]
        elif pair == alt_pair:
            if not (t_lo <= sp["alternate_key_span"][0] and sp["alternate_value_span"][1] <= t_hi):
                raise ValueError("Alternate key/value span outside independently mapped prose target line")
            alt_line_span = [t_lo, t_hi]
        else:
            raise ValueError(f"Unexpected non-target record pair found in prose body: {pair}")
        target_line_spans.append([t_lo, t_hi])

    if req_line_span is None or alt_line_span is None:
        raise ValueError(f"Failed to locate both requested and alternate lines in prose on {prose_item_meta['item_id']}")

    target_line_spans.sort()
    if target_line_spans[0][1] > target_line_spans[1][0]:
        raise ValueError(f"Overlapping target line spans in prose: {target_line_spans}")

    target_token_set = {t for lo, hi in target_line_spans for t in range(lo, hi)}
    prose_body_minus_targets = sorted(set(range(bos_hi, q_start_tok)) - target_token_set)

    return {
        "input_ids": input_ids,
        "input_tokens": n_tok,
        "bos_header_span": [bos_lo, bos_hi],
        "question_start": q_start_tok,
        "last_question_pos": int(sp["last_question_pos"]),
        "last_prompt_pos": int(sp["last_prompt_pos"]),
        "target_line_spans": target_line_spans,
        "requested_line_span": req_line_span,
        "alternate_line_span": alt_line_span,
        "prose_body_minus_targets": prose_body_minus_targets,
    }


def verify_phase2c1_control_retained_tokens(
    *,
    prose_ids: list[int],
    dense_ids: list[int],
    blocked_indices: list[int],
    bos_header_span: list[int],
    target_line_spans: list[list[int]],
    question_start: int,
) -> dict[str, Any]:
    """
    Verify exact blocked-index structural invariants and compare the token ID at EVERY
    retained absolute position between the dense reference and the prose prompt.
    Raises ValueError on any corrupt/shifted index, protected-token overlap, or retained ID mismatch.
    """
    if len(prose_ids) != len(dense_ids):
        raise ValueError(f"Token length mismatch between prose ({len(prose_ids)}) and dense ({len(dense_ids)})")
    n_tok = len(prose_ids)
    bos_lo, bos_hi = int(bos_header_span[0]), int(bos_header_span[1])
    q_start = int(question_start)
    if not (0 == bos_lo < bos_hi < q_start < n_tok):
        raise ValueError(
            f"Invalid boundary ordering: bos=[{bos_lo},{bos_hi}), question_start={q_start}, n_tok={n_tok}"
        )

    if len(target_line_spans) != 2:
        raise ValueError(f"Expected exactly 2 target line spans, got {len(target_line_spans)}")
    sorted_targets = sorted([int(lo), int(hi)] for lo, hi in target_line_spans)
    for lo, hi in sorted_targets:
        if not (bos_hi <= lo < hi <= q_start):
            raise ValueError(f"Target span [{lo},{hi}) outside body [{bos_hi},{q_start})")
    if sorted_targets[0][1] > sorted_targets[1][0]:
        raise ValueError(f"Overlapping target spans: {sorted_targets}")

    # Validate blocked_indices is strictly sorted, unique, and strictly inside [0, n_tok)
    if any(not isinstance(idx, int) for idx in blocked_indices):
        raise ValueError("blocked_indices must contain integers")
    if blocked_indices != sorted(set(blocked_indices)):
        raise ValueError("blocked_indices must be strictly sorted with no duplicates")
    if any(idx < 0 or idx >= n_tok for idx in blocked_indices):
        raise ValueError("blocked_indices contains out-of-range position(s)")

    blocked_set = set(blocked_indices)
    protected_bos = set(range(bos_lo, bos_hi))
    protected_targets = {t for lo, hi in sorted_targets for t in range(lo, hi)}
    protected_query_and_template = set(range(q_start, n_tok))

    if blocked_set & protected_bos:
        raise ValueError(f"Blocked indices overlap BOS/header: {sorted(blocked_set & protected_bos)[:5]}")
    if blocked_set & protected_targets:
        raise ValueError(f"Blocked indices overlap target line(s): {sorted(blocked_set & protected_targets)[:5]}")
    if blocked_set & protected_query_and_template:
        raise ValueError(
            f"Blocked indices overlap question/template tokens: "
            f"{sorted(blocked_set & protected_query_and_template)[:5]}"
        )
    if any(idx >= q_start for idx in blocked_indices):
        raise ValueError("Blocked indices extend into question/continuation positions")

    expected_blocked = sorted(set(range(bos_hi, q_start)) - protected_targets)
    if blocked_indices != expected_blocked:
        extra = sorted(blocked_set - set(expected_blocked))
        missing = sorted(set(expected_blocked) - blocked_set)
        raise ValueError(
            f"Blocked set does not equal prose body minus target lines: "
            f"extra={extra[:5]} (n={len(extra)}), missing={missing[:5]} (n={len(missing)})"
        )

    retained_positions = [i for i in range(n_tok) if i not in blocked_set]
    mismatches: list[dict[str, int]] = []
    for pos in retained_positions:
        if int(prose_ids[pos]) != int(dense_ids[pos]):
            mismatches.append(
                {
                    "abs_pos": int(pos),
                    "prose_token_id": int(prose_ids[pos]),
                    "dense_token_id": int(dense_ids[pos]),
                }
            )
    if mismatches:
        raise ValueError(
            f"Retained token ID mismatch between dense and prose at {len(mismatches)} position(s), "
            f"first={mismatches[0]}"
        )

    retained_ids = [int(prose_ids[pos]) for pos in retained_positions]
    return {
        "n_input_tokens": n_tok,
        "n_masked_tokens": len(blocked_indices),
        "n_visible_prompt_tokens": len(retained_positions),
        "retained_positions": retained_positions,
        "retained_token_ids_sha256": _sha256_ints(retained_ids),
        "n_retained_id_mismatches": 0,
        "zero_protected_overlap": True,
        "blocked_equals_prose_body_minus_targets": True,
        "mask_sha256": _sha256_ints(blocked_indices),
    }


def build_phase2c1_control_mask_spec(
    *,
    tokenizer: Any,
    prose_prompt_text: str,
    prose_item_meta: dict[str, Any],
    dense_prompt_text: str,
    dense_item_meta: dict[str, Any],
    arm: str = "mask_prose_keep_two",
    expected_parent_mask_sha256: str | None = None,
    expected_visible_prompt_tokens: int | None = None,
) -> dict[str, Any]:
    """
    Construct and prove the matched prose-control mask for one `(mid_0, mid_1118)` pair:
      1. Validates pairing identity, hashes, spans, and `derive_group_seed(base_group_id, 42)`.
      2. Calls pinned `build_phase2c_line_mask_spec` ONLY on the `mid_1118` dense reference
         with `arm="mask_all_1118"`.
      3. Independently maps the two complete target lines in `mid_0` prose with tokenizer offsets
         (including terminating `\n`).
      4. Confirms the dense blocked set equals prose body minus those two target lines and
         verifies identical token IDs at EVERY retained absolute position between dense and prose.
      5. Checks exact full 64-char parent §5 hash and visible token count when provided.
    """
    from lfm3_lc.phase2c import build_phase2c_line_mask_spec
    from lfm3_lc.retrieval_v3 import derive_group_seed

    if arm not in CONTROL_ARMS:
        raise ValueError(f"Unknown Phase 2C-1 control arm: {arm!r}; expected one of {CONTROL_ARMS}")
    if prose_item_meta.get("condition") != CONTROL_CONDITION:
        raise ValueError(f"Expected prose item condition {CONTROL_CONDITION!r}, got {prose_item_meta.get('condition')!r}")
    if dense_item_meta.get("condition") != REFERENCE_DENSE_CONDITION:
        raise ValueError(
            f"Expected dense reference condition {REFERENCE_DENSE_CONDITION!r}, got {dense_item_meta.get('condition')!r}"
        )

    # Verify pairing metadata & seed
    for fld in (
        "split",
        "table_id",
        "table_index",
        "query_tag",
        "generator_seed",
        "base_group_id",
        "sampling_seed",
        "pair1_first_in_body",
        "key1",
        "value1",
        "key2",
        "value2",
        "target_key",
        "references",
        "alternate_key",
        "alternate_value",
        "value1_token_ids",
        "value2_token_ids",
        "query_order",
    ):
        if prose_item_meta.get(fld) != dense_item_meta.get(fld):
            raise ValueError(
                f"Prose/dense pairing mismatch on field {fld!r} for "
                f"{prose_item_meta['item_id']} vs {dense_item_meta['item_id']}: "
                f"{prose_item_meta.get(fld)!r} != {dense_item_meta.get(fld)!r}"
            )

    expected_seed = derive_group_seed(prose_item_meta["base_group_id"], run_seed=42)
    if int(prose_item_meta["sampling_seed"]) != expected_seed:
        raise ValueError(
            f"Saved sampling_seed mismatch on {prose_item_meta['item_id']}: "
            f"{prose_item_meta['sampling_seed']} != {expected_seed}"
        )

    # Verify prose and dense prompts are distinct and match saved hashes
    prose_p_sha = sha256_text(prose_prompt_text)
    dense_p_sha = sha256_text(dense_prompt_text)
    if prose_p_sha != prose_item_meta["prompt_sha256"]:
        raise ValueError(f"Prose prompt SHA256 mismatch on {prose_item_meta['item_id']}")
    if dense_p_sha != dense_item_meta["prompt_sha256"]:
        raise ValueError(f"Dense prompt SHA256 mismatch on {dense_item_meta['item_id']}")
    if prose_p_sha == dense_p_sha or prose_item_meta["body_sha256"] == dense_item_meta["body_sha256"]:
        raise ValueError(f"Prose and dense prompts must be distinct on {prose_item_meta['item_id']}")

    # Verify saved spans match between prose and dense
    sp_p = prose_item_meta["spans"]
    sp_d = dense_item_meta["spans"]
    for sfld in (
        "input_tokens",
        "bos_header_span",
        "final_question_span",
        "query_key_span",
        "question_start",
        "last_question_pos",
        "last_prompt_pos",
        "requested_key_span",
        "requested_value_span",
        "alternate_key_span",
        "alternate_value_span",
    ):
        if sp_p.get(sfld) != sp_d.get(sfld):
            raise ValueError(
                f"Prose/dense span mismatch on {sfld!r} for {prose_item_meta['item_id']}: "
                f"{sp_p.get(sfld)} != {sp_d.get(sfld)}"
            )

    rendered_prose = render_phase2c1_control_prompt(tokenizer, prose_prompt_text)
    rendered_dense = render_phase2c1_control_prompt(tokenizer, dense_prompt_text)
    prose_rend_sha = sha256_text(rendered_prose)
    dense_rend_sha = sha256_text(rendered_dense)
    if prose_rend_sha != prose_item_meta["rendered_sha256"]:
        raise ValueError(f"Rendered prose SHA256 mismatch on {prose_item_meta['item_id']}")
    if dense_rend_sha != dense_item_meta["rendered_sha256"]:
        raise ValueError(f"Rendered dense SHA256 mismatch on {dense_item_meta['item_id']}")

    # 1. Call pinned build_phase2c_line_mask_spec ONLY on the dense reference (`mid_1118`)
    dense_spec = build_phase2c_line_mask_spec(
        tokenizer=tokenizer,
        rendered_prompt=rendered_dense,
        item_meta=dense_item_meta,
        arm="mask_all_1118",
    )
    dense_blocked = sorted(int(x) for x in dense_spec["masked_token_indices"])

    # 2. Independently map the two target lines in prose (with terminating '\n')
    prose_map = map_prose_target_lines_independently(
        tokenizer=tokenizer,
        rendered_prose=rendered_prose,
        prose_item_meta=prose_item_meta,
    )
    if prose_map["target_line_spans"] != dense_spec["target_line_spans"]:
        raise ValueError(
            f"Target line token spans differ between prose and dense on {prose_item_meta['item_id']}: "
            f"{prose_map['target_line_spans']} != {dense_spec['target_line_spans']}"
        )
    if prose_map["prose_body_minus_targets"] != dense_blocked:
        raise ValueError(
            f"Dense blocked indices do not equal prose body minus target lines on {prose_item_meta['item_id']}"
        )

    # 3. Compare token IDs at EVERY retained absolute position between dense and prose
    dense_ids = [int(x) for x in tokenizer.encode(rendered_dense, add_special_tokens=False)]
    retained_proof = verify_phase2c1_control_retained_tokens(
        prose_ids=prose_map["input_ids"],
        dense_ids=dense_ids,
        blocked_indices=dense_blocked,
        bos_header_span=prose_map["bos_header_span"],
        target_line_spans=prose_map["target_line_spans"],
        question_start=prose_map["question_start"],
    )

    if retained_proof["mask_sha256"] != dense_spec["mask_sha256"]:
        raise ValueError(
            f"Recomputed mask_sha256 mismatch vs dense_spec: "
            f"{retained_proof['mask_sha256']} != {dense_spec['mask_sha256']}"
        )
    if expected_parent_mask_sha256 is not None and dense_spec["mask_sha256"] != expected_parent_mask_sha256:
        raise ValueError(
            f"Mask SHA256 mismatch vs parent §5 on {prose_item_meta['item_id']}: "
            f"{dense_spec['mask_sha256']} != {expected_parent_mask_sha256}"
        )
    if (
        expected_visible_prompt_tokens is not None
        and retained_proof["n_visible_prompt_tokens"] != int(expected_visible_prompt_tokens)
    ):
        raise ValueError(
            f"Visible prompt token count mismatch on {prose_item_meta['item_id']}: "
            f"{retained_proof['n_visible_prompt_tokens']} != {expected_visible_prompt_tokens}"
        )

    is_masked_arm = arm == "mask_prose_keep_two"
    return {
        "item_id": prose_item_meta["item_id"],
        "split": prose_item_meta["split"],
        "table_id": prose_item_meta["table_id"],
        "table_index": int(prose_item_meta["table_index"]),
        "generator_seed": int(prose_item_meta["generator_seed"]),
        "query_tag": prose_item_meta["query_tag"],
        "condition": CONTROL_CONDITION,
        "arm": arm,
        "reference_dense_item_id": dense_item_meta["item_id"],
        "reference_dense_condition": REFERENCE_DENSE_CONDITION,
        "dense_reference_sent_to_model": False,
        "recreates_dense_condition": False,
        "mask_granularity": "dense_mid1118_full_mask_positions_applied_to_mid0_prose",
        "prose_prompt_sha256": prose_p_sha,
        "prose_rendered_sha256": prose_rend_sha,
        "dense_prompt_sha256": dense_p_sha,
        "dense_rendered_sha256": dense_rend_sha,
        "input_tokens": int(prose_map["input_tokens"]),
        "bos_header_span": list(prose_map["bos_header_span"]),
        "target_line_spans": list(prose_map["target_line_spans"]),
        "requested_line_span": list(prose_map["requested_line_span"]),
        "alternate_line_span": list(prose_map["alternate_line_span"]),
        "question_start": int(prose_map["question_start"]),
        "last_question_pos": int(prose_map["last_question_pos"]),
        "last_prompt_pos": int(prose_map["last_prompt_pos"]),
        "n_masked_tokens": len(dense_blocked) if is_masked_arm else 0,
        "n_visible_prompt_tokens": (
            int(retained_proof["n_visible_prompt_tokens"])
            if is_masked_arm
            else int(prose_map["input_tokens"])
        ),
        "reference_masked_tokens": len(dense_blocked),
        "reference_visible_prompt_tokens": int(retained_proof["n_visible_prompt_tokens"]),
        "retained_token_ids_sha256": retained_proof["retained_token_ids_sha256"],
        "n_retained_id_mismatches": 0,
        "zero_protected_overlap": True,
        "blocked_equals_prose_body_minus_targets": True,
        "reference_dense_mask_sha256": dense_spec["mask_sha256"],
        "masked_token_indices": dense_blocked if is_masked_arm else [],
        "mask_sha256": dense_spec["mask_sha256"] if is_masked_arm else None,
        "visible_prompt_token_note": (
            "Visible count is measured at the final prompt token (last_prompt_pos) and grows by +1 per decode token."
        ),
    }


def build_phase2c1_control_alignment_audit(
    *,
    data_root: Path,
    tokenizer: Any,
    repo_root: Path | None = None,
    verify_historical_context_files: bool = True,
) -> dict[str, Any]:
    """
    Verify parent §4 input hashes and prove exact dense-to-prose alignment across ALL 10
    `(split, table_id, query_tag)` pairs (`timing_64k` t000 q1/q2 + `dev_64k` t000..t003 q1/q2).
    """
    from lfm3_lc.phase2b import load_phase2b_dataset

    verified_hashes = verify_phase2c1_control_input_hashes(
        data_root,
        repo_root=repo_root,
        verify_historical_context_files=verify_historical_context_files,
    )

    pair_records: list[dict[str, Any]] = []
    by_table_summary: list[dict[str, Any]] = []

    for split_name, expected_seeds in (("timing_64k", (TIMING_SEED,)), ("dev_64k", DEV_SEEDS)):
        items, prompts, _ = load_phase2b_dataset(data_root / split_name)
        by_tcq = {(it["table_id"], it["condition"], it["query_tag"]): it for it in items}
        tables = sorted({it["table_id"] for it in items})
        if len(tables) != len(expected_seeds):
            raise ValueError(f"Expected {len(expected_seeds)} tables in {split_name}, got {len(tables)}")

        for tid, exp_seed in zip(tables, expected_seeds):
            exp_parent = PARENT_PHASE2C1_EXPECTED_MASKS[(split_name, tid)]
            if int(exp_seed) != int(exp_parent["seed"]):
                raise ValueError(f"Unexpected seed for ({split_name}, {tid}): {exp_seed}")

            q_specs: dict[str, dict[str, Any]] = {}
            q_metas: dict[str, dict[str, Any]] = {}
            for q_tag in ("q1", "q2"):
                prose_it = by_tcq[(tid, CONTROL_CONDITION, q_tag)]
                dense_it = by_tcq[(tid, REFERENCE_DENSE_CONDITION, q_tag)]
                if int(prose_it["generator_seed"]) != int(exp_seed):
                    raise ValueError(
                        f"Seed mismatch on {prose_it['item_id']}: {prose_it['generator_seed']} != {exp_seed}"
                    )
                spec = build_phase2c1_control_mask_spec(
                    tokenizer=tokenizer,
                    prose_prompt_text=prompts[prose_it["item_id"]],
                    prose_item_meta=prose_it,
                    dense_prompt_text=prompts[dense_it["item_id"]],
                    dense_item_meta=dense_it,
                    arm="mask_prose_keep_two",
                    expected_parent_mask_sha256=exp_parent["mask_sha256"],
                    expected_visible_prompt_tokens=exp_parent["visible_prompt_tokens"],
                )
                q_specs[q_tag] = spec
                q_metas[q_tag] = prose_it

            # Require identical mask_sha256 across q1 and q2 while preserving q1/q2 query differences
            if q_specs["q1"]["mask_sha256"] != q_specs["q2"]["mask_sha256"]:
                raise ValueError(f"q1/q2 mask_sha256 mismatch on ({split_name}, {tid})")
            if q_specs["q1"]["masked_token_indices"] != q_specs["q2"]["masked_token_indices"]:
                raise ValueError(f"q1/q2 masked_token_indices mismatch on ({split_name}, {tid})")
            if (
                q_metas["q1"]["target_key"] == q_metas["q2"]["target_key"]
                or q_metas["q1"]["references"] == q_metas["q2"]["references"]
                or q_specs["q1"]["prose_prompt_sha256"] == q_specs["q2"]["prose_prompt_sha256"]
                or q_specs["q1"]["prose_rendered_sha256"] == q_specs["q2"]["prose_rendered_sha256"]
                or q_specs["q1"]["retained_token_ids_sha256"] == q_specs["q2"]["retained_token_ids_sha256"]
            ):
                raise ValueError(f"q1/q2 query differences not preserved on ({split_name}, {tid})")

            for q_tag in ("q1", "q2"):
                s = q_specs[q_tag]
                pair_records.append(
                    {
                        "split": split_name,
                        "table_id": tid,
                        "query_tag": q_tag,
                        "generator_seed": s["generator_seed"],
                        "prose_item_id": s["item_id"],
                        "dense_item_id": s["reference_dense_item_id"],
                        "prose_prompt_sha256": s["prose_prompt_sha256"],
                        "prose_rendered_sha256": s["prose_rendered_sha256"],
                        "dense_prompt_sha256": s["dense_prompt_sha256"],
                        "dense_rendered_sha256": s["dense_rendered_sha256"],
                        "input_tokens": s["input_tokens"],
                        "bos_header_span": s["bos_header_span"],
                        "target_line_spans": s["target_line_spans"],
                        "question_start": s["question_start"],
                        "last_question_pos": s["last_question_pos"],
                        "last_prompt_pos": s["last_prompt_pos"],
                        "n_masked_tokens": s["n_masked_tokens"],
                        "n_visible_prompt_tokens": s["n_visible_prompt_tokens"],
                        "n_retained_id_mismatches": s["n_retained_id_mismatches"],
                        "retained_token_ids_sha256": s["retained_token_ids_sha256"],
                        "mask_sha256": s["mask_sha256"],
                        "parent_expected_mask_sha256": exp_parent["mask_sha256"],
                        "matches_parent_hash": True,
                        "zero_protected_overlap": True,
                        "blocked_equals_prose_body_minus_targets": True,
                        "q1_q2_mask_equal": True,
                        "q1_q2_query_differs": True,
                        "passed": True,
                    }
                )

            by_table_summary.append(
                {
                    "split": split_name,
                    "table_id": tid,
                    "generator_seed": int(exp_seed),
                    "input_tokens": q_specs["q1"]["input_tokens"],
                    "n_masked_tokens": q_specs["q1"]["n_masked_tokens"],
                    "visible_prompt_tokens": q_specs["q1"]["n_visible_prompt_tokens"],
                    "mask_sha256": q_specs["q1"]["mask_sha256"],
                    "mask_sha256_prefix": q_specs["q1"]["mask_sha256"][:10],
                    "q1_q2_mask_equal": True,
                    "q1_q2_query_differs": True,
                    "retained_id_mismatches_q1": 0,
                    "retained_id_mismatches_q2": 0,
                }
            )

    if len(pair_records) != 10:
        raise ValueError(f"Expected 10 alignment pairs (2 timing + 8 dev), got {len(pair_records)}")

    return {
        "schema_version": "retrieval_v3_phase2c1_control_alignment_audit_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": EXPECTED_MODEL_ID,
        "model_revision": EXPECTED_MODEL_REVISION,
        "checkpoint_fingerprint": EXPECTED_CHECKPOINT_FINGERPRINT,
        "verified_input_hashes": verified_hashes,
        "n_pairs_verified": len(pair_records),
        "n_tables_verified": len(by_table_summary),
        "all_passed": True,
        "visible_count_note": (
            "Visible prompt token counts are evaluated at the final prompt token (last_prompt_pos) "
            "and grow by +1 on each generated decode token."
        ),
        "by_table": by_table_summary,
        "pairs": pair_records,
    }


# ---------------------------------------------------------------------------
# 16-Cell Schedule & Two-Shard Layout (§1 & §5)
# ---------------------------------------------------------------------------


def build_phase2c1_control_schedule(
    dev_items: list[dict[str, Any]],
) -> list[tuple[str, list[dict[str, Any]]]]:
    """
    Build the exact 16-cell paired schedule across `dev_64k` `t000..t003` (`mid_0` prose only):
      - Preserves each table's original `query_order` (`t000,t001: q1->q2`; `t002,t003: q2->q1`).
      - Preserves each `mid_0` item's original `candidate_score_order` across both arms.
      - Uses the saved group seed in both arms and verifies it against `derive_group_seed(base_group_id, 42)`.
      - Alternates the first arm by table parity (`even table_index`: baseline first;
        `odd table_index`: masked first) and reverses arm order on each table's second query.
      - Assigns two sequential shards of two complete tables each:
        `shard_0 = [t000, t001]` (8 cells), `shard_1 = [t002, t003]` (8 cells).
    """
    from lfm3_lc.phase2b1 import build_phase2b1_manifest_schedule
    from lfm3_lc.retrieval_v3 import derive_group_seed

    base_sched = build_phase2b1_manifest_schedule(dev_items, require_four_crossed_combos=True)
    if [tid for tid, _ in base_sched] != list(DEV_TABLES):
        raise ValueError(f"Unexpected dev_64k table order: {[tid for tid, _ in base_sched]}")

    table_to_shard = {
        tid: sh_id for sh_id, tids in SHARD_TABLE_GROUPS.items() for tid in tids
    }

    schedule: list[tuple[str, list[dict[str, Any]]]] = []
    seen_cell_ids: set[str] = set()

    for t_idx, (tid, grp) in enumerate(base_sched):
        by_cq = {(it["condition"], it["query_tag"]): it for it in grp}
        q_order = list(grp[0]["query_order"])
        if len(q_order) != 2 or set(q_order) != {"q1", "q2"}:
            raise ValueError(f"Invalid query_order on {tid}: {q_order}")

        expected_seed_val = int(DEV_SEEDS[t_idx])
        first_q_arms = (
            list(CONTROL_ARMS) if (t_idx % 2 == 0) else list(reversed(CONTROL_ARMS))
        )
        second_q_arms = list(reversed(first_q_arms))
        arm_orders = {q_order[0]: first_q_arms, q_order[1]: second_q_arms}

        table_cells: list[dict[str, Any]] = []
        for q_tag in q_order:
            prose_it = by_cq[(CONTROL_CONDITION, q_tag)]
            dense_it = by_cq[(REFERENCE_DENSE_CONDITION, q_tag)]
            if int(prose_it["table_index"]) != t_idx:
                raise ValueError(f"table_index mismatch on {prose_it['item_id']}")
            if int(prose_it["generator_seed"]) != expected_seed_val:
                raise ValueError(
                    f"generator_seed mismatch on {prose_it['item_id']}: "
                    f"{prose_it['generator_seed']} != {expected_seed_val}"
                )
            exp_sampling_seed = derive_group_seed(prose_it["base_group_id"], run_seed=42)
            if int(prose_it["sampling_seed"]) != exp_sampling_seed:
                raise ValueError(
                    f"sampling_seed mismatch on {prose_it['item_id']}: "
                    f"{prose_it['sampling_seed']} != {exp_sampling_seed}"
                )

            exp_mask_info = PARENT_PHASE2C1_EXPECTED_MASKS[("dev_64k", tid)]
            for arm in arm_orders[q_tag]:
                cell_id = f"{prose_it['item_id']}__{arm}"
                if cell_id in seen_cell_ids:
                    raise ValueError(f"Duplicate scheduled cell_id: {cell_id}")
                seen_cell_ids.add(cell_id)
                table_cells.append(
                    {
                        "cell_id": cell_id,
                        "shard_id": table_to_shard[tid],
                        "item_id": prose_it["item_id"],
                        "reference_dense_item_id": dense_it["item_id"],
                        "table_id": tid,
                        "table_index": t_idx,
                        "generator_seed": int(prose_it["generator_seed"]),
                        "condition": CONTROL_CONDITION,
                        "arm": arm,
                        "query_tag": q_tag,
                        "query_order": list(q_order),
                        "arm_order_for_query": list(arm_orders[q_tag]),
                        "pair1_first_in_body": bool(prose_it["pair1_first_in_body"]),
                        "base_group_id": prose_it["base_group_id"],
                        "sampling_seed": int(prose_it["sampling_seed"]),
                        "candidate_score_order": list(prose_it["candidate_score_order"]),
                        "prompt_sha256": prose_it["prompt_sha256"],
                        "rendered_sha256": prose_it["rendered_sha256"],
                        "expected_mask_sha256": (
                            None if arm == "baseline_unhooked" else exp_mask_info["mask_sha256"]
                        ),
                        "expected_visible_prompt_tokens": (
                            int(prose_it["spans"]["input_tokens"])
                            if arm == "baseline_unhooked"
                            else int(exp_mask_info["visible_prompt_tokens"])
                        ),
                        "item_meta": prose_it,
                        "dense_item_meta": dense_it,
                    }
                )
        if len(table_cells) != 4:
            raise ValueError(f"Expected 4 scheduled cells on {tid}, got {len(table_cells)}")
        schedule.append((tid, table_cells))

    if len(seen_cell_ids) != 16:
        raise ValueError(f"Expected 16 unique scheduled cells, got {len(seen_cell_ids)}")
    return schedule


def build_phase2c1_control_shards(
    schedule: list[tuple[str, list[dict[str, Any]]]],
) -> dict[str, list[dict[str, Any]]]:
    """Group the 16-cell schedule into two sequential two-table shards (`shard_0`, `shard_1`)."""
    by_tid = {tid: grp for tid, grp in schedule}
    shards: dict[str, list[dict[str, Any]]] = {}
    for sh_id, tids in SHARD_TABLE_GROUPS.items():
        cells: list[dict[str, Any]] = []
        for tid in tids:
            if tid not in by_tid:
                raise ValueError(f"Missing table {tid} for {sh_id}")
            cells.extend(by_tid[tid])
        if len(cells) != 8:
            raise ValueError(f"Expected 8 cells in {sh_id}, got {len(cells)}")
        shards[sh_id] = cells
    return shards


def serialize_phase2c1_control_schedule(
    schedule: list[tuple[str, list[dict[str, Any]]]],
) -> dict[str, Any]:
    """Produce a compact JSON-serializable manifest of the 16 scheduled cells (without full item_meta blobs)."""
    flat = [c for _, grp in schedule for c in grp]
    public_cells = [
        {
            "execution_index": idx + 1,
            "cell_id": c["cell_id"],
            "shard_id": c["shard_id"],
            "table_id": c["table_id"],
            "table_index": c["table_index"],
            "generator_seed": c["generator_seed"],
            "item_id": c["item_id"],
            "reference_dense_item_id": c["reference_dense_item_id"],
            "condition": c["condition"],
            "arm": c["arm"],
            "query_tag": c["query_tag"],
            "query_order": c["query_order"],
            "arm_order_for_query": c["arm_order_for_query"],
            "pair1_first_in_body": c["pair1_first_in_body"],
            "base_group_id": c["base_group_id"],
            "sampling_seed": c["sampling_seed"],
            "candidate_score_order": c["candidate_score_order"],
            "prompt_sha256": c["prompt_sha256"],
            "rendered_sha256": c["rendered_sha256"],
            "expected_mask_sha256": c["expected_mask_sha256"],
            "expected_visible_prompt_tokens": c["expected_visible_prompt_tokens"],
        }
        for idx, c in enumerate(flat)
    ]
    return {
        "schema_version": "retrieval_v3_phase2c1_control_schedule_v1",
        "n_unique_cells": len(public_cells),
        "n_tables": len(schedule),
        "shards": {
            sh_id: [c["cell_id"] for c in public_cells if c["shard_id"] == sh_id]
            for sh_id in SHARD_TABLE_GROUPS
        },
        "schedule_sha256": sha256_json([c["cell_id"] for c in public_cells]),
        "cells": public_cells,
    }


# ---------------------------------------------------------------------------
# Secondary Metric Helper: Conditional Suffix Log Probabilities (§3)
# ---------------------------------------------------------------------------


def compute_conditional_suffix_logps(
    *,
    v1_token_logps: list[float],
    v2_token_logps: list[float],
    query_tag: str,
) -> dict[str, float]:
    """
    Compute teacher-forced conditional log-probability sums for target (T) and alternate (A)
    candidates at `tok[0]` (`k1`), `tok[1..end]`, `tok[2..end]`, and `all`.
    """
    if query_tag not in ("q1", "q2"):
        raise ValueError(f"Invalid query_tag: {query_tag!r}")
    if len(v1_token_logps) != len(v2_token_logps) or len(v1_token_logps) < 3:
        raise ValueError(
            f"Candidate token_logps must match in length (>=3): "
            f"{len(v1_token_logps)} vs {len(v2_token_logps)}"
        )
    t_logps = v1_token_logps if query_tag == "q1" else v2_token_logps
    a_logps = v2_token_logps if query_tag == "q1" else v1_token_logps

    k1_t = float(t_logps[0])
    k1_a = float(a_logps[0])
    s1_t = float(sum(t_logps[1:]))
    s1_a = float(sum(a_logps[1:]))
    s2_t = float(sum(t_logps[2:]))
    s2_a = float(sum(a_logps[2:]))
    all_t = float(sum(t_logps))
    all_a = float(sum(a_logps))

    return {
        "n_candidate_tokens": len(t_logps),
        "k1_target_logp": round(k1_t, 8),
        "k1_alt_logp": round(k1_a, 8),
        "k1_target_minus_alt": round(k1_t - k1_a, 8),
        "suffix_tok1_end_target_logp": round(s1_t, 8),
        "suffix_tok1_end_alt_logp": round(s1_a, 8),
        "suffix_tok2_end_target_logp": round(s2_t, 8),
        "suffix_tok2_end_alt_logp": round(s2_a, 8),
        "all_target_logp": round(all_t, 8),
        "all_alt_logp": round(all_a, 8),
        "all_target_minus_alt": round(all_t - all_a, 8),
    }


# ---------------------------------------------------------------------------
# Predeclared Ordered Five-Outcome Decision Rule (§3)
# ---------------------------------------------------------------------------


def evaluate_phase2c1_control_decision(
    *,
    valid_and_complete: bool,
    invalid_reasons: list[str] | None,
    baseline_correct: int,
    masked_correct: int,
    item_wins: int,
    item_losses: int,
    item_both_1: int,
    item_both_0: int,
    tables_improved: int,
    tables_declined: int,
    tables_tied: int,
) -> dict[str, Any]:
    """
    Predeclared ordered five-outcome decision rule for the Phase 2C-1 matched prose control (§3):
      1. INVALID_OR_INCOMPLETE: failed provenance, mask, cache, parity, or coverage checks,
         any budget stop, or incomplete schedule.
      2. BASELINE_INCONCLUSIVE: fresh baseline scores < 7/8.
      3. SUBSTANTIAL_MASKING_HARM: baseline >= 7/8, masked loses >= 4 net answers
         (`masked_correct - baseline_correct <= -4`), and >= 3 tables decline.
      4. PROSE_RETRIEVAL_PRESERVED: both arms reach >= 7/8 with <= 1 paired loss (`item_losses <= 1`).
      5. MIXED: every other complete outcome.
    """
    b_corr = int(baseline_correct)
    m_corr = int(masked_correct)
    wins = int(item_wins)
    losses = int(item_losses)
    b1 = int(item_both_1)
    b0 = int(item_both_0)
    t_imp = int(tables_improved)
    t_dec = int(tables_declined)
    t_tie = int(tables_tied)

    if valid_and_complete:
        if wins + losses + b1 + b0 != 8:
            raise ValueError(f"Paired item counts must sum to 8 for a complete run, got {wins + losses + b1 + b0}")
        if t_imp + t_dec + t_tie != 4:
            raise ValueError(f"Table counts must sum to 4 for a complete run, got {t_imp + t_dec + t_tie}")
        if b_corr != losses + b1 or m_corr != wins + b1:
            raise ValueError(
                f"Inconsistent paired counts: base={b_corr} vs losses+both1={losses + b1}; "
                f"masked={m_corr} vs wins+both1={wins + b1}"
            )

    net_diff = m_corr - b_corr  # masked minus baseline
    baseline_clears_check = bool(b_corr >= 7)
    harm_net_loss_ge_4 = bool(net_diff <= -4)
    harm_tables_declined_ge_3 = bool(t_dec >= 3)
    preserved_both_ge_7 = bool(b_corr >= 7 and m_corr >= 7)
    preserved_losses_le_1 = bool(losses <= 1)

    if not valid_and_complete:
        decision = "INVALID_OR_INCOMPLETE"
        interpretation = (
            "Run failed provenance, mask, cache, parity, coverage, or budget-stop checks. "
            "Retain partial records; any restart requires a separate dated decision and a new run ID."
        )
    elif not baseline_clears_check:
        decision = "BASELINE_INCONCLUSIVE"
        interpretation = (
            "Fresh unmasked prose baseline scored below 7/8. Report both arms without causal attribution."
        )
    elif harm_net_loss_ge_4 and harm_tables_declined_ge_3:
        decision = "SUBSTANTIAL_MASKING_HARM"
        interpretation = (
            "Baseline cleared 7/8 while the extreme global mask lost >=4 net answers across >=3 declining tables. "
            "Supports sensitivity to the restriction even in prose; retire the extreme mask as a general remedy."
        )
    elif preserved_both_ge_7 and preserved_losses_le_1:
        decision = "PROSE_RETRIEVAL_PRESERVED"
        interpretation = (
            "Both prose arms reached >=7/8 with at most one paired loss. Motivates investigating how earlier body "
            "context influences retrieval; cannot separate cache representations, convolution, and sliding-window effects."
        )
    else:
        decision = "MIXED"
        interpretation = (
            "Complete outcome falling between substantial harm and preservation thresholds. "
            "Do not retune thresholds, select another seed, or launch another experiment."
        )

    return {
        "valid_and_complete": bool(valid_and_complete),
        "invalid_reasons": list(invalid_reasons or []),
        "baseline_correct": b_corr,
        "masked_correct": m_corr,
        "net_diff_masked_minus_baseline": net_diff,
        "item_wins": wins,
        "item_losses": losses,
        "item_both_1": b1,
        "item_both_0": b0,
        "tables_improved": t_imp,
        "tables_declined": t_dec,
        "tables_tied": t_tie,
        "thresholds": {
            "baseline_ge_7": baseline_clears_check,
            "net_loss_ge_4": harm_net_loss_ge_4,
            "tables_declined_ge_3": harm_tables_declined_ge_3,
            "both_arms_ge_7": preserved_both_ge_7,
            "paired_losses_le_1": preserved_losses_le_1,
        },
        "decision": decision,
        "interpretation": interpretation,
        "development_diagnostic_note": (
            "Descriptive development diagnostic on four reused Phase 2B.1 tables (n=4 tables, 8 prompt pairs). "
            "No secondary metric can override the primary interpretation."
        ),
        "stop_for_owner_review": True,
        "authorizes_training_or_deployment": False,
        "authorizes_phase2c2": False,
    }


# ---------------------------------------------------------------------------
# Predeclared Per-Arm Forecast & Persistent Cumulative Budget Journal (§4 & §5)
# ---------------------------------------------------------------------------


def build_locked_control_budget_policy(
    *,
    rate_usd_per_sec: float = MODAL_A10_USD_PER_SEC,
    study_ceiling_usd: float = PROPOSED_STUDY_CEILING_USD,
    phase2_ceiling_usd: float = PHASE_CEILINGS_USD["phase2"],
    overall_v3_ceiling_usd: float = OVERALL_V3_CEILING_USD,
    promo_safety_reserve_usd: float = PROMO_SAFETY_RESERVE_USD,
    pilot_timeout_seconds: int = PILOT_MAX_TIMEOUT_SECONDS,
    shard_timeout_seconds: int = SHARD_MAX_TIMEOUT_SECONDS,
    per_job_overhead_usd: float = PER_JOB_OVERHEAD_USD,
    contingency_factor: float = CONTINGENCY_FACTOR,
    startup_seconds: float = DEFAULT_JOB_STARTUP_SECONDS,
    export_seconds: float = DEFAULT_JOB_EXPORT_SECONDS,
    shutdown_seconds: float = DEFAULT_JOB_SHUTDOWN_SECONDS,
    pilot_active_seconds: float = PLANNING_PILOT_ACTIVE_SECONDS,
    planning_output_tokens_by_arm: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Construct the immutable locked budget/forecast policy bound into the cumulative journal."""
    if not all(math.isfinite(x) for x in (rate_usd_per_sec, study_ceiling_usd, phase2_ceiling_usd,
                                          overall_v3_ceiling_usd, promo_safety_reserve_usd)):
        raise ValueError("Non-finite billing parameter")
    if (study_ceiling_usd > PROPOSED_STUDY_CEILING_USD or phase2_ceiling_usd > PHASE_CEILINGS_USD["phase2"]
            or overall_v3_ceiling_usd > OVERALL_V3_CEILING_USD or promo_safety_reserve_usd < PROMO_SAFETY_RESERVE_USD):
        raise PolicyMutationError("Cannot increase approved ceilings or reduce the promotional reserve")
    if rate_usd_per_sec <= 0:
        raise ValueError(f"rate_usd_per_sec must be > 0, got {rate_usd_per_sec}")
    if study_ceiling_usd <= 0:
        raise ValueError(f"study_ceiling_usd must be > 0, got {study_ceiling_usd}")
    if not (0 < int(pilot_timeout_seconds) <= PILOT_MAX_TIMEOUT_SECONDS):
        raise ValueError(
            f"pilot_timeout_seconds must be in (0, {PILOT_MAX_TIMEOUT_SECONDS}], got {pilot_timeout_seconds}"
        )
    if not (0 < int(shard_timeout_seconds) <= SHARD_MAX_TIMEOUT_SECONDS):
        raise ValueError(
            f"shard_timeout_seconds must be in (0, {SHARD_MAX_TIMEOUT_SECONDS}], got {shard_timeout_seconds}"
        )
    if contingency_factor < 1.25:
        raise ValueError(f"contingency_factor must be >= 1.25, got {contingency_factor}")
    if per_job_overhead_usd < 0 or startup_seconds < 0 or export_seconds < 0 or shutdown_seconds < 0:
        raise ValueError("Overhead and lifecycle durations must be non-negative")

    plan_toks = dict(planning_output_tokens_by_arm or PLANNING_OUTPUT_TOKENS_BY_ARM)
    if set(plan_toks.keys()) != set(CONTROL_ARMS):
        raise ValueError(f"planning_output_tokens_by_arm must cover {CONTROL_ARMS}, got {plan_toks}")

    return {
        "forecast_formula_version": FORECAST_FORMULA_VERSION,
        "rate_usd_per_sec": round(float(rate_usd_per_sec), 10),
        "study_ceiling_usd": round(float(study_ceiling_usd), 4),
        "phase2_ceiling_usd": round(float(phase2_ceiling_usd), 4),
        "overall_v3_ceiling_usd": round(float(overall_v3_ceiling_usd), 4),
        "promo_safety_reserve_usd": round(float(promo_safety_reserve_usd), 4),
        "pilot_timeout_seconds": int(pilot_timeout_seconds),
        "shard_timeout_seconds": int(shard_timeout_seconds),
        "per_job_overhead_usd": round(float(per_job_overhead_usd), 4),
        "contingency_factor": round(float(contingency_factor), 4),
        "job_startup_seconds": round(float(startup_seconds), 2),
        "job_export_seconds": round(float(export_seconds), 2),
        "job_shutdown_seconds": round(float(shutdown_seconds), 2),
        "pilot_active_seconds": round(float(pilot_active_seconds), 2),
        "planning_output_tokens_by_arm": {
            arm: round(float(plan_toks[arm]), 4) for arm in CONTROL_ARMS
        },
        "promotional_credits_only": True,
        "retries": 0,
        "max_containers": 1,
    }


def compute_phase2c1_control_forecast(
    *,
    policy: dict[str, Any],
    remaining_cells_by_arm: dict[str, int],
    n_remaining_jobs: int,
    next_job_name: str,
    next_job_cells_by_arm: dict[str, int],
    next_job_timeout_seconds: int,
    include_pilot: bool = False,
    speeds_by_arm: dict[str, dict[str, float]] | None = None,
    observed_mean_tokens_by_arm: dict[str, float | None] | None = None,
) -> dict[str, Any]:
    """
    Predeclared per-arm forecast (§5):
      - Uses separate per-arm prefill, candidate, and decode rates.
      - Uses max(arm planning length, arm observed mean) once observed lengths exist for that arm.
      - Applies 25% contingency to remaining work + startup + export + shutdown across remaining jobs.
      - Computes next-job planned duration (raw & with contingency) vs. next-job timeout,
        and next-job full timeout exposure (`timeout * rate + overhead`).
    """
    rates = speeds_by_arm or PLANNING_A10_SPEEDS_BY_ARM
    obs_toks = observed_mean_tokens_by_arm or {}
    plan_toks = policy["planning_output_tokens_by_arm"]
    rate = float(policy["rate_usd_per_sec"])
    overhead = float(policy["per_job_overhead_usd"])
    contingency = float(policy["contingency_factor"])
    lifecycle_per_job_s = (
        float(policy["job_startup_seconds"])
        + float(policy["job_export_seconds"])
        + float(policy["job_shutdown_seconds"])
    )
    pilot_s = float(policy["pilot_active_seconds"]) if include_pilot else 0.0

    eff_tokens_by_arm: dict[str, float] = {}
    rem_eval_s_by_arm: dict[str, float] = {}
    next_eval_s_by_arm: dict[str, float] = {}

    for arm in CONTROL_ARMS:
        r = rates[arm]
        if not all(math.isfinite(float(r[k])) and float(r[k]) > 0 for k in ("prefill_s", "cand_s", "decode_s_per_tok")):
            raise ValueError(f"Non-positive speed parameter for arm {arm}: {r}")
        plan_l = float(plan_toks[arm])
        obs_l = obs_toks.get(arm)
        eff_l = max(plan_l, float(obs_l)) if obs_l is not None else plan_l
        eff_tokens_by_arm[arm] = round(eff_l, 4)
        per_cell_s = float(r["prefill_s"]) + eff_l * float(r["decode_s_per_tok"]) + float(r["cand_s"])
        rem_eval_s_by_arm[arm] = int(remaining_cells_by_arm.get(arm, 0)) * per_cell_s
        next_eval_s_by_arm[arm] = int(next_job_cells_by_arm.get(arm, 0)) * per_cell_s

    rem_active_s = pilot_s + sum(rem_eval_s_by_arm.values())
    rem_lifecycle_s = int(n_remaining_jobs) * lifecycle_per_job_s
    rem_raw_s = rem_active_s + rem_lifecycle_s
    rem_with_cont_s = rem_raw_s * contingency
    rem_overhead_usd = int(n_remaining_jobs) * overhead
    forecast_remaining_usd = rem_with_cont_s * rate + rem_overhead_usd

    next_active_s = (
        float(policy["pilot_active_seconds"])
        if next_job_name == "pilot"
        else sum(next_eval_s_by_arm.values())
    )
    next_raw_s = next_active_s + lifecycle_per_job_s
    next_with_cont_s = next_raw_s * contingency
    next_timeout_exposure_usd = int(next_job_timeout_seconds) * rate + overhead

    return {
        "forecast_formula_version": policy["forecast_formula_version"],
        "effective_output_tokens_by_arm": eff_tokens_by_arm,
        "remaining_cells_by_arm": {arm: int(remaining_cells_by_arm.get(arm, 0)) for arm in CONTROL_ARMS},
        "n_remaining_jobs": int(n_remaining_jobs),
        "include_pilot": bool(include_pilot),
        "remaining_pilot_seconds": round(pilot_s, 2),
        "remaining_eval_seconds_by_arm": {arm: round(rem_eval_s_by_arm[arm], 2) for arm in CONTROL_ARMS},
        "remaining_active_seconds": round(rem_active_s, 2),
        "remaining_lifecycle_seconds": round(rem_lifecycle_s, 2),
        "remaining_raw_seconds": round(rem_raw_s, 2),
        "remaining_with_contingency_seconds": round(rem_with_cont_s, 2),
        "remaining_overhead_usd": round(rem_overhead_usd, 4),
        "forecast_remaining_usd": round(forecast_remaining_usd, 4),
        "next_job_name": next_job_name,
        "next_job_timeout_seconds": int(next_job_timeout_seconds),
        "next_job_planned_raw_seconds": round(next_raw_s, 2),
        "next_job_planned_with_contingency_seconds": round(next_with_cont_s, 2),
        "next_job_fits_timeout_raw": bool(next_raw_s <= float(next_job_timeout_seconds)),
        "next_job_fits_timeout_with_contingency": bool(next_with_cont_s <= float(next_job_timeout_seconds)),
        "next_job_timeout_exposure_usd": round(next_timeout_exposure_usd, 4),
        "required_future_usd": round(max(forecast_remaining_usd, next_timeout_exposure_usd), 4),
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def compute_control_journal_spend(journal: dict[str, Any]) -> dict[str, Any]:
    """Sum completed, failed/interrupted, and in-progress reserved study costs from the journal."""
    completed = 0.0
    failed_or_int = 0.0
    in_prog = 0.0
    counts = {"completed": 0, "failed": 0, "interrupted": 0, "in_progress": 0}
    for e in journal.get("entries", []):
        st = str(e.get("status", "completed"))
        c = compute_entry_cost_usd(e)
        if st == "in_progress":
            in_prog += c
            counts["in_progress"] += 1
        elif st in ("failed", "interrupted"):
            failed_or_int += c
            counts[st] += 1
        else:
            completed += c
            counts["completed"] += 1
    entries_total = completed + failed_or_int + in_prog

    # Posted delta since dated billing baseline (if available)
    base = journal.get("billing_baseline") or {}
    recs = journal.get("billing_reconciliations") or []
    base_monthly = base.get("monthly_total_billed_usd")
    latest_monthly = recs[-1].get("monthly_total_billed_usd") if recs else base_monthly
    posted_delta = (
        max(0.0, float(latest_monthly) - float(base_monthly))
        if (base_monthly is not None and latest_monthly is not None)
        else 0.0
    )
    pending_usd = (
        float(recs[-1].get("pending_charges_usd", 0.0))
        if recs
        else float(base.get("pending_charges_usd", 0.0) or 0.0)
    )
    elapsed_study_usd = max(entries_total, posted_delta) + max(0.0, pending_usd)
    return {
        "entries_total_usd": round(entries_total, 4),
        "completed_usd": round(completed, 4),
        "failed_or_interrupted_usd": round(failed_or_int, 4),
        "in_progress_reserved_usd": round(in_prog, 4),
        "posted_study_delta_usd": round(posted_delta, 4),
        "pending_charges_usd": round(max(0.0, pending_usd), 4),
        "elapsed_study_usd": round(elapsed_study_usd, 4),
        "counts": counts,
    }


def _verify_journal_integrity(
    journal: dict[str, Any],
    *,
    expected_policy: dict[str, Any] | None = None,
) -> None:
    locked = journal.get("locked_policy")
    saved_sha = journal.get("policy_sha256")
    if not isinstance(locked, dict) or not saved_sha:
        raise PolicyMutationError("Budget journal is missing locked_policy or policy_sha256")
    if locked != build_locked_control_budget_policy(
        rate_usd_per_sec=locked["rate_usd_per_sec"], study_ceiling_usd=locked["study_ceiling_usd"]
    ):
        raise PolicyMutationError("Control policy differs from the approved budget and forecast")
    if sha256_json(locked) != saved_sha:
        raise PolicyMutationError(
            f"Budget journal locked_policy corrupted: sha256={sha256_json(locked)} != {saved_sha}"
        )
    if expected_policy is not None:
        exp_sha = sha256_json(expected_policy)
        if exp_sha != saved_sha:
            raise PolicyMutationError(
                f"Refusing to mutate locked forecast policy or timeouts on resume: "
                f"requested_policy_sha256={exp_sha} != locked_policy_sha256={saved_sha}"
            )
    if not isinstance(journal.get("entries"), list):
        raise ValueError("Budget journal entries list is corrupt")
    if not isinstance(journal.get("gate_checks"), list):
        raise ValueError("Budget journal gate_checks list is corrupt")


def init_or_load_control_journal(
    journal_path: Path,
    *,
    run_id: str,
    policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Create a new cumulative control budget journal if absent, OR load an existing journal
    without ever overwriting earlier cost records, clearing `stop_flag`, or altering `locked_policy`.
    """
    eff_policy = policy if policy is not None else build_locked_control_budget_policy()
    if journal_path.exists():
        journal = json.loads(journal_path.read_text(encoding="utf-8"))
        if journal.get("run_id") != run_id:
            raise PolicyMutationError(
                f"Journal run_id mismatch: on-disk={journal.get('run_id')!r} != requested={run_id!r}. "
                f"A restart requires a separate dated decision and a new run ID / journal path."
            )
        _verify_journal_integrity(journal, expected_policy=eff_policy)
        return journal

    journal = {
        "schema_version": "retrieval_v3_phase2c1_control_journal_v1",
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "locked_policy": eff_policy,
        "policy_sha256": sha256_json(eff_policy),
        "billing_baseline": None,
        "billing_reconciliations": [],
        "entries": [],
        "gate_checks": [],
        "stop_flag": False,
        "stop_event": None,
        "spend_summary": {
            "entries_total_usd": 0.0,
            "completed_usd": 0.0,
            "failed_or_interrupted_usd": 0.0,
            "in_progress_reserved_usd": 0.0,
            "posted_study_delta_usd": 0.0,
            "pending_charges_usd": 0.0,
            "elapsed_study_usd": 0.0,
            "counts": {"completed": 0, "failed": 0, "interrupted": 0, "in_progress": 0},
        },
    }
    _verify_journal_integrity(journal)
    _atomic_write_json(journal_path, journal)
    return journal


def save_control_journal(journal_path: Path, journal: dict[str, Any]) -> dict[str, Any]:
    """Atomically persist journal after verifying integrity and preventing stop_flag erasure or entry loss."""
    _verify_journal_integrity(journal)
    if journal_path.exists():
        prev = json.loads(journal_path.read_text(encoding="utf-8"))
        if prev.get("policy_sha256") != journal.get("policy_sha256"):
            raise PolicyMutationError("Refusing to save mutated policy_sha256 to existing journal")
        if prev.get("stop_flag") and not journal.get("stop_flag"):
            raise BudgetStopActiveError("Refusing to clear persisted stop_flag on existing journal")
        if prev["run_id"] != journal["run_id"] or (prev.get("stop_event") and prev["stop_event"] != journal.get("stop_event")):
            raise ValueError("Run identity and stop event are immutable")
        if prev.get("billing_baseline") and prev["billing_baseline"] != journal.get("billing_baseline"):
            raise ValueError("Billing baseline is immutable")
        for field in ("gate_checks", "billing_reconciliations"):
            if journal[field][:len(prev[field])] != prev[field]:
                raise ValueError(f"Earlier {field} records must remain unchanged")
        old, new = prev["entries"], journal["entries"]
        if len(new) < len(old) or len({e["job_id"] for e in new}) != len(new):
            raise ValueError("Missing or duplicate job entries")
        for before, after in zip(old, new):
            if before == after:
                continue
            if (before["status"] != "in_progress" or after["status"] not in ("completed", "failed", "interrupted")
                    or any(before[k] != after.get(k) for k in before if k not in ("est_wall_usd", "status"))):
                raise ValueError("Only a single transition from an open reservation to a final receipt is allowed")
    journal["spend_summary"] = compute_control_journal_spend(journal)
    journal["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    _atomic_write_json(journal_path, journal)
    return journal


def record_control_billing_baseline(
    journal_path: Path,
    *,
    baseline_out_path: Path,
    monthly_total_billed_usd: float,
    verified_remaining_promo_usd: float,
    pending_charges_usd: float,
    phase2_prior_usd: float,
    overall_v3_prior_usd: float,
    pricing_verified: bool,
    pending_verified: bool,
    rate_usd_per_sec: float,
    apps: dict[str, float] | None = None,
    note: str = "Verified live billing baseline before Phase 2C-1 prose control execution",
) -> dict[str, Any]:
    """
    Record an immutable dated billing baseline file and bind it into the cumulative journal.
    Preserves any existing baseline (refusing overwrite) and appends the initial sync snapshot.
    """
    journal = json.loads(journal_path.read_text(encoding="utf-8"))
    _verify_journal_integrity(journal)
    if journal.get("billing_baseline") is not None:
        raise FileExistsError("Billing baseline already recorded in journal; refusing to overwrite")
    if baseline_out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing dated billing baseline: {baseline_out_path}")

    locked_rate = float(journal["locked_policy"]["rate_usd_per_sec"])
    if abs(float(rate_usd_per_sec) - locked_rate) > 1e-9:
        raise PolicyMutationError(
            f"Verified rate {rate_usd_per_sec} differs from locked policy rate {locked_rate}"
        )

    if not all(math.isfinite(x) and x >= 0 for x in (
            monthly_total_billed_usd, verified_remaining_promo_usd, pending_charges_usd,
            phase2_prior_usd, overall_v3_prior_usd, rate_usd_per_sec)):
        raise ValueError("Invalid billing baseline")
    snap = {
        "schema_version": "retrieval_v3_phase2c1_control_billing_baseline_v1",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": journal["run_id"],
        "monthly_total_billed_usd": round(float(monthly_total_billed_usd), 4),
        "verified_remaining_promo_usd": round(float(verified_remaining_promo_usd), 4),
        "pending_charges_usd": round(float(pending_charges_usd), 4),
        "phase2_prior_usd": round(float(phase2_prior_usd), 4),
        "overall_v3_prior_usd": round(float(overall_v3_prior_usd), 4),
        "pricing_verified": bool(pricing_verified),
        "pending_verified": bool(pending_verified),
        "rate_usd_per_sec": round(float(rate_usd_per_sec), 10),
        "apps": dict(apps or {}),
        "note": note,
    }
    _atomic_write_json(baseline_out_path, snap)
    journal["billing_baseline"] = {
        **snap,
        "baseline_file": str(baseline_out_path),
        "baseline_sha256": sha256_file(baseline_out_path),
    }
    journal["billing_reconciliations"].append(
        {
            "synced_at_utc": snap["recorded_at_utc"],
            "stage": "baseline_precheck",
            "monthly_total_billed_usd": snap["monthly_total_billed_usd"],
            "verified_remaining_promo_usd": snap["verified_remaining_promo_usd"],
            "pending_charges_usd": snap["pending_charges_usd"],
            "entries_total_at_sync_usd": 0.0,
            "apps": dict(apps or {}),
        }
    )
    return save_control_journal(journal_path, journal)


def record_control_billing_sync(
    journal_path: Path,
    *,
    stage: str,
    monthly_total_billed_usd: float,
    verified_remaining_promo_usd: float,
    pending_charges_usd: float,
    apps: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Append a post-job or pre-job live billing reconciliation snapshot without losing prior records."""
    journal = json.loads(journal_path.read_text(encoding="utf-8"))
    _verify_journal_integrity(journal)
    if not all(math.isfinite(x) and x >= 0 for x in (
            monthly_total_billed_usd, verified_remaining_promo_usd, pending_charges_usd)):
        raise ValueError("Invalid reconciliation")
    spend = compute_control_journal_spend(journal)
    journal["billing_reconciliations"].append(
        {
            "synced_at_utc": datetime.now(timezone.utc).isoformat(),
            "stage": stage,
            "monthly_total_billed_usd": round(float(monthly_total_billed_usd), 4),
            "verified_remaining_promo_usd": round(float(verified_remaining_promo_usd), 4),
            "pending_charges_usd": round(max(0.0, float(pending_charges_usd)), 4),
            "entries_total_at_sync_usd": spend["entries_total_usd"],
            "apps": dict(apps or {}),
        }
    )
    return save_control_journal(journal_path, journal)


def evaluate_and_record_control_budget_gate(
    journal_path: Path,
    *,
    expected_policy: dict[str, Any],
    next_job_name: str,
    next_job_timeout_seconds: int,
    next_job_cells_by_arm: dict[str, int],
    remaining_cells_by_arm: dict[str, int],
    n_remaining_jobs: int,
    include_pilot: bool = False,
    speeds_by_arm: dict[str, dict[str, float]] | None = None,
    observed_mean_tokens_by_arm: dict[str, float | None] | None = None,
    pricing_verified: bool | None = None,
    pending_verified: bool | None = None,
) -> dict[str, Any]:
    """
    Evaluate all pre-job financial, timeout, and verification gates (§5) against the persistent
    journal:
      - Refuses immediately if `stop_flag` is already active (cannot be cleared on resume).
      - Refuses immediately if `expected_policy` differs from `locked_policy` (cannot alter
        formula or timeouts on resume).
      - Declines if pricing, pending charges, promo balance, or time bounds cannot be verified.
      - Checks `elapsed_study_usd + max(forecast_remaining_usd, next_job_timeout_exposure_usd)`
        against the study ceiling ($0.75), Phase 2 ceiling ($2.75), v3 ceiling ($8.25), and
        $4.00 promo safety reserve.
      - Persists `stop_flag = True` durably on any refusal.
    """
    journal = json.loads(journal_path.read_text(encoding="utf-8"))
    _verify_journal_integrity(journal, expected_policy=expected_policy)

    if journal.get("stop_flag"):
        res = {
            "checked_at_utc": datetime.now(timezone.utc).isoformat(),
            "next_job_name": next_job_name,
            "allowed": False,
            "stop_flag_already_active": True,
            "refusal_reasons": [
                "Persistent stop_flag is active from an earlier halt; a restart requires a separate dated decision and a new run ID."
            ],
            "prior_stop_event": journal.get("stop_event"),
        }
        journal["gate_checks"].append(res)
        save_control_journal(journal_path, journal)
        return res

    policy = journal["locked_policy"]
    base = journal.get("billing_baseline")
    recs = journal.get("billing_reconciliations") or []
    spend = compute_control_journal_spend(journal)

    reasons: list[str] = []
    if base is None:
        reasons.append("Missing dated billing baseline in journal")
        p_ver = bool(pricing_verified) if pricing_verified is not None else False
        pend_ver = bool(pending_verified) if pending_verified is not None else False
        rem_promo = None
        phase2_prior = 0.0
        v3_prior = 0.0
    else:
        p_ver = bool(base.get("pricing_verified")) if pricing_verified is None else bool(pricing_verified)
        pend_ver = bool(base.get("pending_verified")) if pending_verified is None else bool(pending_verified)
        latest_sync = recs[-1] if recs else base
        rem_promo = latest_sync.get("verified_remaining_promo_usd")
        phase2_prior = float(base.get("phase2_prior_usd", 0.0))
        v3_prior = float(base.get("overall_v3_prior_usd", 0.0))
        # A delayed billing report cannot restore the balance reserved for earlier work.
        if rem_promo is not None:
            used = max(spend["posted_study_delta_usd"], spend["entries_total_usd"])
            rem_promo = min(float(rem_promo), max(0.0, float(base["verified_remaining_promo_usd"]) - used))
    if not p_ver:
        reasons.append("Live Modal pricing could not be verified")
    if not pend_ver:
        reasons.append("Pending Modal charges could not be verified")
    if rem_promo is None or not math.isfinite(float(rem_promo)) or float(rem_promo) < 0:
        reasons.append("Verified remaining promotional credit balance is unavailable")

    max_to = (
        int(policy["pilot_timeout_seconds"])
        if next_job_name == "pilot"
        else int(policy["shard_timeout_seconds"])
    )
    if int(next_job_timeout_seconds) <= 0 or int(next_job_timeout_seconds) != max_to:
        reasons.append(
            f"next_job_timeout_seconds={next_job_timeout_seconds} does not match locked timeout {max_to}s for {next_job_name}"
        )

    forecast = compute_phase2c1_control_forecast(
        policy=policy,
        remaining_cells_by_arm=remaining_cells_by_arm,
        n_remaining_jobs=n_remaining_jobs,
        next_job_name=next_job_name,
        next_job_cells_by_arm=next_job_cells_by_arm,
        next_job_timeout_seconds=int(next_job_timeout_seconds),
        include_pilot=include_pilot,
        speeds_by_arm=speeds_by_arm,
        observed_mean_tokens_by_arm=observed_mean_tokens_by_arm,
    )

    if not forecast["next_job_fits_timeout_with_contingency"]:
        reasons.append(
            f"Planned {next_job_name} duration with 25% contingency "
            f"({forecast['next_job_planned_with_contingency_seconds']:.1f}s) exceeds "
            f"locked timeout ({next_job_timeout_seconds}s)"
        )

    elapsed_study = spend["elapsed_study_usd"]
    req_future = forecast["required_future_usd"]
    proj_study_total = round(elapsed_study + req_future, 4)
    proj_phase2_total = round(phase2_prior + proj_study_total, 4)
    proj_v3_total = round(v3_prior + proj_study_total, 4)

    study_cap = float(policy["study_ceiling_usd"])
    p2_cap = float(policy["phase2_ceiling_usd"])
    v3_cap = float(policy["overall_v3_ceiling_usd"])
    reserve = float(policy["promo_safety_reserve_usd"])

    if proj_study_total > study_cap:
        reasons.append(
            f"projected_study_total=${proj_study_total:.4f} > study_ceiling=${study_cap:.4f} "
            f"(elapsed=${elapsed_study:.4f}, required_future=max(forecast=${forecast['forecast_remaining_usd']:.4f}, "
            f"timeout_exp=${forecast['next_job_timeout_exposure_usd']:.4f})=${req_future:.4f})"
        )
    if proj_phase2_total > p2_cap:
        reasons.append(
            f"projected_phase2_total=${proj_phase2_total:.4f} > phase2_ceiling=${p2_cap:.4f} "
            f"(prior=${phase2_prior:.4f})"
        )
    if proj_v3_total > v3_cap:
        reasons.append(
            f"projected_v3_total=${proj_v3_total:.4f} > overall_v3_ceiling=${v3_cap:.4f} "
            f"(prior=${v3_prior:.4f})"
        )

    promo_spendable: float | None = None
    if rem_promo is not None:
        promo_spendable = max(
            0.0,
            float(rem_promo) - spend["pending_charges_usd"] - reserve,
        )
        if req_future > promo_spendable:
            reasons.append(
                f"required_future=${req_future:.4f} > promo_spendable_after_reserve=${promo_spendable:.4f} "
                f"(promo=${float(rem_promo):.4f}, reserve=${reserve:.2f})"
            )

    allowed = len(reasons) == 0
    gate_result = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "next_job_name": next_job_name,
        "allowed": allowed,
        "stop_flag_already_active": False,
        "elapsed_study_usd": round(elapsed_study, 4),
        "required_future_usd": round(req_future, 4),
        "projected_study_total_usd": proj_study_total,
        "study_ceiling_usd": study_cap,
        "projected_phase2_total_usd": proj_phase2_total,
        "phase2_ceiling_usd": p2_cap,
        "projected_v3_total_usd": proj_v3_total,
        "overall_v3_ceiling_usd": v3_cap,
        "verified_remaining_promo_usd": None if rem_promo is None else round(float(rem_promo), 4),
        "promo_spendable_after_reserve_usd": None if promo_spendable is None else round(promo_spendable, 4),
        "pricing_verified": p_ver,
        "pending_verified": pend_ver,
        "forecast": forecast,
        "refusal_reasons": reasons,
    }
    journal["gate_checks"].append(gate_result)
    if not allowed:
        journal["stop_flag"] = True
        journal["stop_event"] = {
            "stopped_at_utc": gate_result["checked_at_utc"],
            "next_job_name": next_job_name,
            "refusal_reasons": list(reasons),
            "projected_study_total_usd": proj_study_total,
            "elapsed_study_usd": round(elapsed_study, 4),
            "required_future_usd": round(req_future, 4),
        }
    save_control_journal(journal_path, journal)
    return gate_result


def record_control_job_start(
    journal_path: Path,
    *,
    expected_policy: dict[str, Any],
    job_name: str,
    timeout_seconds: int,
    timeout_exposure_usd: float,
    n_cells: int,
    job_id: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Durably reserve an in-progress job before launching compute; refuses if stop_flag is active."""
    journal = json.loads(journal_path.read_text(encoding="utf-8"))
    _verify_journal_integrity(journal, expected_policy=expected_policy)
    if journal.get("stop_flag"):
        raise BudgetStopActiveError(
            f"Cannot start {job_name}: persistent stop_flag is active ({journal.get('stop_event')})"
        )
    if any(e["status"] != "completed" or e["job_name"] == job_name for e in journal["entries"]):
        raise BudgetStopActiveError("Previous job failed, outstanding, or already attempted")
    jid = job_id or f"phase2c1_control_{job_name}_{uuid.uuid4().hex[:8]}"
    entry = {
        "job_id": jid,
        "job_name": job_name,
        "status": "in_progress",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "timeout_seconds": int(timeout_seconds),
        "n_cells": int(n_cells),
        "projected_est_usd": round(max(0.0, float(timeout_exposure_usd)), 4),
        "est_wall_usd": round(max(0.0, float(timeout_exposure_usd)), 4),
    }
    journal["entries"].append(entry)
    save_control_journal(journal_path, journal)
    return jid, journal


def finalize_control_job(
    journal_path: Path,
    *,
    job_id: str,
    status: str,
    wall_seconds: float,
    est_wall_usd: float,
    subprocess_seconds: float | None = None,
    dest_dir: str | None = None,
    error: str | None = None,
    observed_output_tokens_by_arm: dict[str, list[int]] | None = None,
    modal_app_id: str | None = None,
    artifact_sha256: str | None = None,
) -> dict[str, Any]:
    """Finalize a started job entry (`completed`, `failed`, or `interrupted`) without losing earlier records."""
    if status not in ("completed", "failed", "interrupted"):
        raise ValueError(f"Invalid final job status: {status!r}")
    journal = json.loads(journal_path.read_text(encoding="utf-8"))
    _verify_journal_integrity(journal)
    target = None
    for e in reversed(journal["entries"]):
        if e.get("job_id") == job_id:
            target = e
            break
    if target is None:
        raise KeyError(f"Unknown job_id in control budget journal: {job_id}")
    if target["status"] != "in_progress":
        raise ValueError(f"Job {job_id} already finalized")
    if not all(math.isfinite(x) and x >= 0 for x in (wall_seconds, est_wall_usd)):
        raise ValueError("Invalid duration or expenditure")
    if artifact_sha256 is not None:
        target["artifact_sha256"] = artifact_sha256
    target["status"] = status
    target["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    target["wall_seconds"] = round(max(0.0, float(wall_seconds)), 2)
    target["est_wall_usd"] = round(max(0.0, float(est_wall_usd)), 4)
    if subprocess_seconds is not None:
        target["subprocess_seconds"] = round(max(0.0, float(subprocess_seconds)), 2)
    if dest_dir is not None:
        target["dest_dir"] = dest_dir
    if error is not None:
        target["error"] = str(error)
    if observed_output_tokens_by_arm is not None:
        target["observed_output_tokens_by_arm"] = {
            k: [int(x) for x in v] for k, v in observed_output_tokens_by_arm.items()
        }
    if modal_app_id is not None:
        target["modal_app_id"] = str(modal_app_id)
    return save_control_journal(journal_path, journal)


def check_control_pilot_receipt(pilot_path: Path, expected_pilot_sha: str | None) -> tuple[bool, list[str], dict[str, Any]]:
    reasons: list[str] = []
    if not pilot_path.is_file():
        return False, [f"Missing pilot report: {pilot_path}"], {}
    actual_sha = sha256_file(pilot_path)
    if expected_pilot_sha is not None and actual_sha != expected_pilot_sha:
        reasons.append(f"Pilot report SHA256 mismatch vs run binding: {actual_sha} != {expected_pilot_sha}")
    doc = json.loads(pilot_path.read_text(encoding="utf-8"))
    checks = doc.get("checks") or {}
    em = checks.get("empty_mask_active_path_parity") or {}
    rc = checks.get("real_mask_cache_integrity") or {}
    timing = PARENT_PHASE2C1_EXPECTED_MASKS[("timing_64k", "phase2b1_timing_64k_t000")]
    if (doc.get("timing_seed") != TIMING_SEED or doc.get("timing_mask_sha256") != timing["mask_sha256"]
            or doc.get("checkpoint_fingerprint") != EXPECTED_CHECKPOINT_FINGERPRINT
            or doc.get("device") != "cuda" or doc.get("gpu_name") not in ("NVIDIA A10", "NVIDIA A10G")
            or doc.get("dtype") != "bfloat16" or doc.get("attn_implementation") != "sdpa"
            or doc.get("prefill_chunk_size") != 4096 or doc.get("pilot_decode_steps") != 128):
        reasons.append("Wrong pilot timing table, model or backend settings")
    if not checks.get("all_passed"):
        reasons.append("Pilot checks.all_passed is False")
    if not em.get("passed"):
        reasons.append("Pilot empty-mask parity check failed")
    if not 0 <= float(em.get("max_prefill_logit_diff", 1.0)) <= 1e-4 or not em.get("prefill_top1_agree"):
        reasons.append("Pilot empty-mask prefill parity exceeded 1e-4 or top-1 disagreed")
    if not 0 <= float(em.get("max_decode_step_logit_diff", 1.0)) <= 1e-4 or not em.get("all_decode_top1_agree"):
        reasons.append("Pilot empty-mask 128-step decode parity exceeded 1e-4 or top-1 disagreed")
    if int(em.get("decode_steps_checked", 0)) < 128:
        reasons.append(f"Pilot checked {em.get('decode_steps_checked', 0)} decode steps (< 128)")
    if not 0 <= float(em.get("max_cand_logp_diff_vs_sdpa", 1.0)) <= 1e-4:
        reasons.append("Pilot empty-mask candidate logp diff exceeded 1e-4")
    if float(em.get("max_cand_order_reversal_diff_baseline", 1.0)) != 0.0 or float(
        em.get("max_cand_order_reversal_diff_empty_mask", 1.0)
    ) != 0.0:
        reasons.append("Pilot candidate order-reversal diff non-zero")
    if not em.get("active_path_fired_all_stages") or not em.get("hooks_restored"):
        reasons.append("Pilot empty-mask active-path firing or hook restoration check failed")
    if not (em.get("cache_integrity") or {}).get("passed"):
        reasons.append("Pilot empty-mask cache integrity check failed")
    if not rc.get("passed"):
        reasons.append("Pilot real-mask pre-question cache integrity check failed")
    for k_zero in (
        "prefix_only_max_kv_diff",
        "prefix_only_max_sliding_kv_diff",
        "prefix_only_max_conv_diff",
        "prefix_only_max_logit_diff",
        "mixed_chunk_max_pre_kv_diff",
        "mixed_chunk_max_pre_sliding_kv_diff",
        "mixed_chunk_max_body_hidden_diff",
    ):
        if float(rc.get(k_zero, 1.0)) != 0.0:
            reasons.append(f"Pilot real-mask cache diff non-zero on {k_zero}={rc.get(k_zero)}")
    if not checks.get("active_cand_order_reversal_zero"):
        reasons.append("Pilot active-arm candidate order reversal check failed")
    if (rc.get("n_conv_layers_checked") != 13 or rc.get("n_sliding_layers_checked") != 5
            or rc.get("n_mixed_body_rows_checked", 0) <= 0 or not rc.get("single_update_per_layer_ok")):
        reasons.append("Pilot real-mask cache coverage is incomplete")
    if not checks.get("active_path_coverage_verified"):
        reasons.append("Pilot active-path coverage not verified")
    return len(reasons) == 0, reasons, {
        "pilot_path": str(pilot_path),
        "pilot_sha256": actual_sha,
        "all_passed": len(reasons) == 0,
        "refusal_reasons": reasons,
    }


def verify_control_shard(directory: Path, name: str, protocol_sha: str, pilot_sha: str) -> dict:
    """Verify original exports before using either their output lengths or their scores."""
    meta = json.loads((directory / "shard_summary.json").read_text())
    manifest = json.loads((directory / "run_manifest.json").read_text())
    binding = manifest["binding"]
    digest = sha256_json(binding)
    if (name not in SHARD_TABLE_GROUPS or manifest["shard"] != name or meta["shard"] != name
            or meta.get("shard_completed") is not True or meta.get("n_cells") != 8
            or meta.get("tables") != list(SHARD_TABLE_GROUPS[name])
            or manifest.get("binding_sha256") != digest or meta.get("binding_sha256") != digest
            or not pilot_sha or binding.get("pilot_report_sha256") != pilot_sha
            or binding.get("protocol_sha256") != protocol_sha):
        raise ValueError(f"Invalid control shard identity or binding on {name}")
    idx = 0 if name == "shard_0" else 8
    ids = manifest["scheduled_cells"][idx:idx + 8]
    if len(set(ids)) != 8 or sha256_json(manifest["scheduled_cells"]) != binding.get("schedule_sha256"):
        raise ValueError(f"Invalid control schedule on {name}")
    for stem in ("responses", "candidate_scores"):
        raw = directory / "raw" / (stem + ".jsonl")
        if sha256_file(raw) != meta.get(stem + "_jsonl_sha256"):
            raise ValueError(f"Original {stem} SHA256 mismatch on {name}")
        rows = [json.loads(line) for line in raw.read_text().splitlines() if line.strip()]
        if ([r["cell_id"] for r in rows] != ids or any(
                r["shard_id"] != name or r["table_id"] not in SHARD_TABLE_GROUPS[name]
                or r["provenance_binding_sha256"] != digest for r in rows)):
            raise ValueError(f"Invalid {stem} row order or membership on {name}")
        if stem == "responses":
            lengths = {a: [r["output_tokens"] for r in rows if r["arm"] == a] for a in CONTROL_ARMS}
            if (lengths != meta.get("observed_output_tokens_by_arm") or any(len(v) != 4 for v in lengths.values())
                    or any(r["output_tokens"] != len(r["generated_token_ids"]) or not 1 <= r["output_tokens"] <= 4096 for r in rows)):
                raise ValueError(f"Invalid output length evidence on {name}")
    return meta


def verify_control_completion(journal: dict, run_dir: Path, summary: dict, protocol: Path | None) -> None:
    """Bind each successful job to its original pilot or shard receipt and the assembled rows."""
    _verify_journal_integrity(journal)
    policy = journal["locked_policy"]
    base = journal["billing_baseline"]
    if (not base or not base["pricing_verified"] or not base["pending_verified"]
            or sha256_file(base["baseline_file"]) != base["baseline_sha256"]
            or base["run_id"] != journal["run_id"]):
        raise ValueError("Missing or invalid initial billing evidence")
    snap = json.loads(Path(base["baseline_file"]).read_text())
    if snap != {k: v for k, v in base.items() if k not in ("baseline_sha256", "baseline_file")}:
        raise ValueError("Journal differs from the dated baseline")
    spend = compute_control_journal_spend(journal)
    if spend != journal.get("spend_summary"):
        raise ValueError("Journal expenditure is inconsistent")
    cost = spend["elapsed_study_usd"]
    if (cost > policy["study_ceiling_usd"] or cost + base["phase2_prior_usd"] > policy["phase2_ceiling_usd"]
            or cost + base["overall_v3_prior_usd"] > policy["overall_v3_ceiling_usd"]
            or base["verified_remaining_promo_usd"] - cost < policy["promo_safety_reserve_usd"]):
        raise ValueError("Study, cumulative, or promotional spending limit violated")
    names = ["pilot", "shard_0", "shard_1"]
    entries, gates = journal["entries"], journal["gate_checks"]
    if ([e["job_name"] for e in entries] != names or any(e["status"] != "completed" for e in entries)
            or [g["next_job_name"] for g in gates] != names or not all(g["allowed"] for g in gates)
            or not journal["billing_reconciliations"] or journal["billing_reconciliations"][-1]["stage"] != "phase2c1_control_shard_1_post"):
        raise ValueError("Expected three completed jobs, passing gates and final billing sync")
    binding = summary["binding"]
    if (protocol is None or not protocol.is_file() or not binding.get("pilot_report_sha256")
            or entries[0].get("artifact_sha256") != binding["pilot_report_sha256"]
            or f"Pilot SHA256 {binding['pilot_report_sha256']}" not in protocol.read_text().splitlines()):
        raise ValueError("Pilot must match the frozen protocol and journal")
    merged = {"responses": [], "candidate_scores": []}
    for e in entries[1:]:
        name = e["job_name"]
        directory = run_dir / "shards" / name
        meta = verify_control_shard(directory, name, binding["protocol_sha256"], binding["pilot_report_sha256"])
        if (sha256_file(directory / "shard_summary.json") != e.get("artifact_sha256")
                or meta["binding_sha256"] != summary["binding_sha256"]
                or meta["observed_output_tokens_by_arm"] != e["observed_output_tokens_by_arm"]):
            raise ValueError(f"Shard receipt disagrees with journal or assembly on {name}")
        for stem, rows in merged.items():
            rows.extend(json.loads(l) for l in (directory / "raw" / (stem + ".jsonl")).read_text().splitlines())
    for stem, rows in merged.items():
        if rows != [json.loads(l) for l in (run_dir / "raw" / (stem + ".jsonl")).read_text().splitlines()]:
            raise ValueError(f"Assembled {stem} differ from original exports")

def verify_control_draft(root: Path) -> Path:
    """Check the draft source and input pins locally before any live worker is requested."""
    import re
    draft = root / "protocols/retrieval_v3_phase2c1_control_DRAFT.md"
    pins = re.findall(r"^\| `([\w./]+)`[^|]*\| `([a-f0-9]{64})`", draft.read_text(), re.M)
    if len(dict(pins)) != 23:
        raise ValueError("Incomplete draft SHA256 table")
    for rel, expected in pins:
        if sha256_file(root / rel) != expected:
            raise ValueError(f"Control draft pin mismatch on {rel}")
    return draft
