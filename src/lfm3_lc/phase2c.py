"""
Phase 2C-1 Core Library: Complete-Line Masking, SDPA Mask Composition Before Original Forward,
Cache Integrity & Stepwise Decode Parity Checks, Six-Global-Layer Read-Only Replay,
Historical Layer-14 Cross-Run Join Verification, Full-Output Budget Projection,
Schedule Construction, and Five-Outcome Predeclared Decision Rule (`phase2c_plan.md`).
"""

from __future__ import annotations

import contextlib
import copy
import csv
import hashlib
import json
import statistics
from bisect import bisect_left, bisect_right
from pathlib import Path
from typing import Any

import torch

from lfm3_lc.mechanistic import chunked_prefill_with_cache, decompose_qk_logits
from lfm3_lc.phase1b import score_candidates_from_preserved_cache
from lfm3_lc.phase2b import HEADER_TEXT, _question_text
from lfm3_lc.phase2b1 import (
    build_phase2b1_manifest_schedule,
    check_phase2b1_budget_gate,
    measure_phase2b1_layer14_row,
    parse_all_prompt_records,
    summarize_frozen_layer14_heads,
)
from lfm3_lc.runner import GLOBAL_LAYERS, get_global_attention_layer_indices

FROZEN_L14_HEADS: tuple[int, ...] = (15, 12, 9, 2, 5, 14)

PHASE2C1_STAGE1_CONDITIONS: tuple[str, ...] = (
    "mid_0",
    "mid_560",
    "mid_1118",
    "mid_structured",
)

# Five paired cells per (table, query) -> 4 tables x 2 queries x 5 = 40 scored evaluations
PHASE2C1_STAGE2_CELLS: tuple[tuple[str, str], ...] = (
    ("mid_1118", "baseline_unhooked"),
    ("mid_1118", "mask_all_1118"),
    ("mid_1118", "mask_558_keep_560"),
    ("mid_structured", "baseline_unhooked"),
    ("mid_structured", "mask_all_1118"),
)

VALID_MASK_ARMS: tuple[str, ...] = (
    "baseline_unhooked",
    "mask_all_1118",
    "mask_558_keep_560",
)


def _resolve_global_layers(model: Any, target_layers: tuple[int, ...] | list[int] | None = None) -> list[int]:
    layer_types = list(getattr(model.config, "layer_types", []))
    if len(layer_types) == 24:
        all_global = get_global_attention_layer_indices(model.config, expected_layers=GLOBAL_LAYERS)
    else:
        all_global = [i for i, lt in enumerate(layer_types) if lt == "full_attention"]
    if not all_global:
        raise RuntimeError("No full_attention global layers found in model config")
    if target_layers is None:
        return list(all_global)
    req = [int(x) for x in target_layers]
    for l_idx in req:
        if l_idx not in all_global:
            raise ValueError(f"Requested layer {l_idx} is not a global full_attention layer: {all_global}")
    return req


def _sha256_ints(vals: list[int]) -> str:
    payload = json.dumps(vals, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _extract_layer_kv(pkv: Any, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(pkv, "layers") and layer_idx < len(pkv.layers):
        lyr = pkv.layers[layer_idx]
        if hasattr(lyr, "keys") and hasattr(lyr, "values"):
            return lyr.keys, lyr.values
    if hasattr(pkv, "key_cache") and hasattr(pkv, "value_cache"):
        return pkv.key_cache[layer_idx], pkv.value_cache[layer_idx]
    raise RuntimeError(f"Unsupported cache structure for KV extraction at layer {layer_idx}: {type(pkv)}")


def _extract_conv_states(pkv: Any, model: Any) -> dict[int, torch.Tensor]:
    """Extract all rolling convolution state tensors from Lfm3 DynamicCache / HybridCache."""
    out: dict[int, torch.Tensor] = {}
    conv_layers = [i for i, lt in enumerate(model.config.layer_types) if lt == "conv"]
    if hasattr(pkv, "conv_states") and not isinstance(getattr(pkv, "conv_states"), dict):
        cs = pkv.conv_states
        for l_idx in conv_layers:
            if l_idx < len(cs) and isinstance(cs[l_idx], torch.Tensor):
                out[l_idx] = cs[l_idx].detach().clone()
    if len(out) < len(conv_layers) and hasattr(pkv, "layers"):
        for l_idx in conv_layers:
            if l_idx in out or l_idx >= len(pkv.layers):
                continue
            lyr = pkv.layers[l_idx]
            for attr in ("conv_states", "conv_state", "states"):
                val = getattr(lyr, attr, None)
                if isinstance(val, torch.Tensor):
                    out[l_idx] = val.detach().clone()
                    break
                if isinstance(val, dict):
                    tensors = [v.detach().clone() for _, v in sorted(val.items()) if isinstance(v, torch.Tensor)]
                    if tensors:
                        out[l_idx] = tensors[0] if len(tensors) == 1 else torch.cat(tensors, dim=-1)
                        break
                if isinstance(val, (list, tuple)):
                    tensors = [v.detach().clone() for v in val if isinstance(v, torch.Tensor)]
                    if tensors:
                        out[l_idx] = tensors[0] if len(tensors) == 1 else torch.cat(tensors, dim=-1)
                        break
    return out


def build_phase2c_line_mask_spec(
    *,
    tokenizer: Any,
    rendered_prompt: str,
    item_meta: dict[str, Any],
    arm: str,
    mid560_prompt_text: str | None = None,
) -> dict[str, Any]:
    """
    Map every complete `\n`-delimited record line in `rendered_prompt` (`mid_1118` or `mid_structured`)
    to exact non-overlapping token spans, verify exact contiguous union coverage over
    `[bos_header_end, question_start)`, verify zero masked tokens touch BOS/header, BOTH target lines,
    or `pos >= question_start`, and construct the canonical `mask_sha256`.
    """
    if arm not in VALID_MASK_ARMS:
        raise ValueError(f"Unknown Phase 2C-1 arm: {arm!r}")
    cond = item_meta["condition"]
    if cond not in ("mid_1118", "mid_structured"):
        raise ValueError(f"Complete-line dense mask applies to mid_1118/mid_structured, got {cond!r}")
    if arm == "mask_558_keep_560" and cond != "mid_1118":
        raise ValueError("mask_558_keep_560 is defined only for mid_1118 (rejected on mid_structured)")
    if arm == "mask_558_keep_560" and not mid560_prompt_text:
        raise ValueError("mid560_prompt_text is required to compute exact nested 558-line diff")

    enc = tokenizer(rendered_prompt, add_special_tokens=False, return_offsets_mapping=True)
    input_ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    starts, ends = zip(*offsets)
    n_tok = len(input_ids)
    sp = item_meta["spans"]
    if n_tok != int(sp["input_tokens"]):
        raise ValueError(f"Rendered token mismatch on {item_meta['item_id']}: {n_tok} != {sp['input_tokens']}")
    if any(x > y for x, y in zip(ends, starts[1:])):
        raise ValueError("Non-monotonic tokenizer offsets")

    header_start = rendered_prompt.index(HEADER_TEXT)
    body_start = header_start + len(HEADER_TEXT)
    q_text = _question_text(item_meta["target_key"], variant="A")
    q_char_start = rendered_prompt.index(q_text, body_start)
    body_slice = rendered_prompt[body_start:q_char_start]

    raw_records = parse_all_prompt_records(body_slice)
    if len(raw_records) != 1120:
        raise ValueError(f"Expected exactly 1,120 record lines on {item_meta['item_id']}, found {len(raw_records)}")

    bos_lo, bos_hi = int(sp["bos_header_span"][0]), int(sp["bos_header_span"][1])
    q_start_tok = int(sp["question_start"])

    if raw_records[0]["line_span_char"][0] != 0:
        raise ValueError(f"Unexpected prefix before first record line: {body_slice[:20]!r}")
    for i in range(len(raw_records) - 1):
        sep = body_slice[raw_records[i]["line_span_char"][1] : raw_records[i + 1]["line_span_char"][0]]
        if sep != "\n":
            raise ValueError(f"Unexpected separator after record {i + 1}: {sep!r}")
    if body_slice[raw_records[-1]["line_span_char"][1] :] != "\n":
        raise ValueError("Unexpected trailing separator after last record line")

    req_pair = (item_meta["target_key"].lower(), item_meta["references"][0].lower())
    alt_pair = (item_meta["alternate_key"].lower(), item_meta["alternate_value"].lower())

    keep_nested_pairs: set[tuple[str, str]] | None = None
    if arm == "mask_558_keep_560":
        assert mid560_prompt_text is not None
        recs_560 = parse_all_prompt_records(mid560_prompt_text)
        keep_nested_pairs = {(r["key"].lower(), r["value"].lower()) for r in recs_560}
        all_1120_pairs = {(r["key"].lower(), r["value"].lower()) for r in raw_records}
        if len(keep_nested_pairs) != 562:
            raise ValueError(f"Expected 562 records in mid_560, got {len(keep_nested_pairs)}")
        if not keep_nested_pairs.issubset(all_1120_pairs):
            raise ValueError("mid_560 records are not a strict subset of mid_1118 records")
        if len(all_1120_pairs - keep_nested_pairs) != 558:
            raise ValueError(f"Expected exact 558-row nested diff, got {len(all_1120_pairs - keep_nested_pairs)}")
        if req_pair not in keep_nested_pairs or alt_pair not in keep_nested_pairs:
            raise ValueError("Target pair missing from mid_560 nested subset")

    line_entries: list[dict[str, Any]] = []
    req_line_idx = None
    alt_line_idx = None
    prev_hi = bos_hi

    for rec in raw_records:
        c_lo = body_start + rec["line_span_char"][0]
        c_hi = body_start + rec["line_span_char"][1] + 1  # include terminating '\n'
        t_lo = bisect_right(ends, c_lo)
        t_hi = bisect_left(starts, c_hi)
        if t_lo >= t_hi or starts[t_lo] != c_lo or ends[t_hi - 1] != c_hi or t_lo != prev_hi:
            raise ValueError(
                f"Record line {rec['record_index_1based']} boundary straddle/gap: "
                f"char=[{c_lo},{c_hi}) tok=[{t_lo},{t_hi}) expected_start={prev_hi}"
            )
        prev_hi = t_hi
        pair = (rec["key"].lower(), rec["value"].lower())
        is_req = pair == req_pair
        is_alt = pair == alt_pair
        if is_req:
            req_line_idx = rec["record_index_1based"]
            if not (t_lo <= sp["requested_key_span"][0] and sp["requested_value_span"][1] <= t_hi):
                raise ValueError("Requested key/value span outside mapped requested line")
        if is_alt:
            alt_line_idx = rec["record_index_1based"]
            if not (t_lo <= sp["alternate_key_span"][0] and sp["alternate_value_span"][1] <= t_hi):
                raise ValueError("Alternate key/value span outside mapped alternate line")

        if arm == "baseline_unhooked":
            is_masked = False
        elif arm == "mask_all_1118":
            is_masked = not (is_req or is_alt)
        elif arm == "mask_558_keep_560":
            assert keep_nested_pairs is not None
            is_masked = pair not in keep_nested_pairs
        else:
            raise AssertionError(arm)

        line_entries.append(
            {
                "record_index_1based": int(rec["record_index_1based"]),
                "line_tok_span": [int(t_lo), int(t_hi)],
                "is_target": bool(is_req or is_alt),
                "is_masked": bool(is_masked),
            }
        )

    if prev_hi != q_start_tok:
        raise ValueError(f"Line union ended at token {prev_hi} != question_start {q_start_tok}")
    if req_line_idx is None or alt_line_idx is None:
        raise ValueError("Failed to locate both target lines")

    masked_spans = [e["line_tok_span"] for e in line_entries if e["is_masked"]]
    masked_indices = [t for lo, hi in masked_spans for t in range(lo, hi)]
    masked_set = set(masked_indices)
    if len(masked_set) != len(masked_indices):
        raise ValueError("Duplicate token index in masked_indices")

    protected_bos = set(range(bos_lo, bos_hi))
    protected_targets: set[int] = set()
    target_line_spans: list[list[int]] = []
    for e in line_entries:
        if e["is_target"]:
            lo, hi = e["line_tok_span"]
            target_line_spans.append([lo, hi])
            protected_targets.update(range(lo, hi))
    protected_query = set(range(q_start_tok, n_tok))

    if masked_set & protected_bos:
        raise ValueError("Mask overlaps BOS/header tokens")
    if masked_set & protected_targets:
        raise ValueError("Mask overlaps protected target line tokens")
    if masked_set & protected_query:
        raise ValueError("Mask overlaps query/assistant tokens")

    expected_masked_lines = {"baseline_unhooked": 0, "mask_all_1118": 1118, "mask_558_keep_560": 558}[arm]
    if len(masked_spans) != expected_masked_lines:
        raise ValueError(f"Expected {expected_masked_lines} masked lines for {arm}, got {len(masked_spans)}")

    return {
        "item_id": item_meta["item_id"],
        "table_id": item_meta["table_id"],
        "condition": cond,
        "query_tag": item_meta["query_tag"],
        "arm": arm,
        "mask_granularity": "complete_record_line_with_newline",
        "recreates_prose_condition": False,
        "input_tokens": n_tok,
        "bos_header_span": [bos_lo, bos_hi],
        "question_start": q_start_tok,
        "last_question_pos": int(sp["last_question_pos"]),
        "last_prompt_pos": int(sp["last_prompt_pos"]),
        "n_total_lines": 1120,
        "n_masked_lines": len(masked_spans),
        "n_kept_lines": 1120 - len(masked_spans),
        "n_masked_tokens": len(masked_indices),
        "target_line_spans": sorted(target_line_spans),
        "requested_record_index": int(req_line_idx),
        "alternate_record_index": int(alt_line_idx),
        "masked_token_indices": masked_indices,
        "mask_sha256": _sha256_ints(masked_indices),
    }


def compose_sdpa_oracle_mask(
    *,
    attention_mask: torch.Tensor | None,
    abs_positions: list[int],
    k_len: int,
    start_query_pos: int,
    blocked_key_vec: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Compose a PRIVATE 4D visibility mask `[batch_size, 1, q_len, k_len]` (or preserving incoming
    head axis if > 1) BEFORE calling the model's existing `self_attn.forward`:
      - Every key must satisfy `key_position <= query_position` (strict causal visibility).
      - For rows with `query_position >= start_query_pos`, additionally block `blocked_key_vec`.
      - Supports absent (`None`), boolean (`True` = visible), and additive float (`-inf` = blocked)
        incoming masks without EVER mutating the incoming mask in place or re-enabling a forbidden position.
    """
    q_len = len(abs_positions)
    if blocked_key_vec.shape != (k_len,) or blocked_key_vec.dtype != torch.bool:
        raise ValueError(f"blocked_key_vec must be bool tensor of shape ({k_len},), got {blocked_key_vec.shape}/{blocked_key_vec.dtype}")

    q_pos = torch.tensor(abs_positions, device=device, dtype=torch.long).unsqueeze(1)  # (q_len, 1)
    k_pos = torch.arange(k_len, device=device, dtype=torch.long).unsqueeze(0)  # (1, k_len)
    causal_ok = k_pos <= q_pos  # (q_len, k_len)
    eligible_rows = q_pos >= int(start_query_pos)  # (q_len, 1)
    blocked_2d = eligible_rows & blocked_key_vec.unsqueeze(0)  # (q_len, k_len)
    allowed_2d = causal_ok & (~blocked_2d)  # (q_len, k_len)

    if not allowed_2d.any(dim=-1).all():
        raise RuntimeError("Composed oracle mask left a query row with zero visible causal keys!")

    if attention_mask is None:
        return allowed_2d.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, q_len, k_len).clone()

    if attention_mask.ndim != 4:
        raise ValueError(f"Unsupported attention_mask ndim={attention_mask.ndim}; expected 4D [B, H|1, Q, K]")
    if attention_mask.shape[0] != batch_size or attention_mask.shape[2] != q_len or attention_mask.shape[3] < k_len:
        raise ValueError(
            f"Incompatible 4D attention_mask shape {tuple(attention_mask.shape)} for B={batch_size}, Q={q_len}, K={k_len}"
        )

    # Slice to exact k_len and clone privately so shared masks are NEVER mutated in place
    base_mask = attention_mask[:, :, :, :k_len].clone()
    if base_mask.dtype == torch.bool:
        composed = base_mask & allowed_2d.unsqueeze(0).unsqueeze(0)
        if not composed.any(dim=-1).all():
            raise RuntimeError("Composed boolean attention_mask left a query row with zero visible keys!")
        return composed

    # Additive float mask: preserve permitted entries/biases and fill newly forbidden entries with -inf
    forbid_4d = (~allowed_2d).unsqueeze(0).unsqueeze(0).expand_as(base_mask)
    composed = base_mask.masked_fill(forbid_4d, float("-inf"))
    if not torch.isfinite(composed.max(dim=-1).values).all():
        raise RuntimeError("Composed additive attention_mask left a query row with zero finite keys!")
    return composed


@contextlib.contextmanager
def phase2c_query_kv_mask_context(
    model: Any,
    *,
    masked_key_indices: list[int],
    start_query_pos: int,
    target_layers: tuple[int, ...] | list[int] | None = None,
    force_active_masked_path: bool = False,
):
    """
    Phase 2C-1 global-attention oracle restriction (`phase2c_plan.md` + Option A decode amendment):
      - Instruments ONLY the global full-attention layers (`[2, 6, 10, 14, 18, 22]` on LFM3-1.7B,
        or all `full_attention` layers on tiny fixtures).
      - Body-only chunks (`all(p < start_query_pos)`) invoke untouched `orig_fwd`.
      - Mixed final chunk (`2,434-2,583` tokens) and multi-token candidate continuations (`q_len > 1`
        or non-None incoming mask) compose a private 4D mask BEFORE calling `orig_fwd` ONCE.
      - Single-token decode (`q_len == 1`, `attention_mask is None`, `abs_pos >= start_query_pos`)
        runs Option A: updates `past_key_values` ONCE with unmodified `(K, V)`, selects kept keys/values
        via `index_select(2, keep_indices)` (including all `k_len` indices for non-bypass empty mask!),
        and invokes the model's exact `attention_interface` with `attention_mask=None, is_causal=False`
        so both empty-mask/masked decode and `baseline_unhooked` dispatch to FlashAttention-2 with
        zero kernel-switch drift while leaving `past_key_values` completely preserved.
      - Restores all wrapped `forward` methods unconditionally in `finally` (including on exceptions).
    """
    global_idxs = _resolve_global_layers(model, target_layers=target_layers)
    start_q = int(start_query_pos)
    sorted_mask = sorted({int(x) for x in masked_key_indices})
    if any(x < 0 or x >= start_q for x in sorted_mask):
        raise ValueError(f"Masked key indices must lie strictly in [0, {start_q})")

    masked_set = set(sorted_mask)
    kept_body_list = [i for i in range(start_q) if i not in masked_set]
    use_active_path = bool(sorted_mask) or bool(force_active_masked_path)
    state: dict[str, Any] = {
        "target_layers": list(global_idxs),
        "start_query_pos": start_q,
        "n_masked_keys": len(sorted_mask),
        "force_active_masked_path": bool(force_active_masked_path),
        "decode_mode": "option_a_index_select_attn_mask_none",
        "call_counts": {i: 0 for i in global_idxs},
        "body_only_calls": {i: 0 for i in global_idxs},
        "composed_mask_calls": {i: 0 for i in global_idxs},
        "decode_key_select_calls": {i: 0 for i in global_idxs},
        "mixed_chunk_calls": {i: 0 for i in global_idxs},
        "tail_only_calls": {i: 0 for i in global_idxs},
        "eligible_rows_masked": {i: 0 for i in global_idxs},
        "last_seq_lengths": {i: 0 for i in global_idxs},
    }

    originals: dict[int, tuple[bool, Any, Any]] = {}  # layer_idx -> (had_inst, orig_dict_val, bound_orig_fwd)
    mask_idx_cache: dict[torch.device, torch.Tensor] = {}
    kept_body_cache: dict[torch.device, torch.Tensor] = {}

    def _get_blocked_vec(k_len: int, dev: torch.device) -> torch.Tensor:
        vec = torch.zeros(k_len, device=dev, dtype=torch.bool)
        if sorted_mask:
            if dev not in mask_idx_cache:
                mask_idx_cache[dev] = torch.tensor(sorted_mask, device=dev, dtype=torch.long)
            idx_t = mask_idx_cache[dev]
            valid = idx_t[idx_t < k_len]
            if valid.numel() > 0:
                vec[valid] = True
        return vec

    def _get_decode_keep_indices(k_len: int, dev: torch.device) -> torch.Tensor:
        if dev not in kept_body_cache:
            kept_body_cache[dev] = torch.tensor(kept_body_list, device=dev, dtype=torch.long)
        body_t = kept_body_cache[dev]
        tail_t = torch.arange(start_q, k_len, device=dev, dtype=torch.long)
        keep_idx = torch.cat([body_t, tail_t], dim=0)
        if keep_idx.numel() == 0:
            raise RuntimeError("Option A keep_indices is empty!")
        return keep_idx

    def _make_wrapped(layer_idx: int, mod: Any, bound_orig_fwd: Any):
        mod_globals = bound_orig_fwd.__globals__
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
            bsz, q_len = int(hidden_states.shape[0]), int(hidden_states.shape[1])

            # Prior cached length for THIS specific layer (before single past_key_values.update)
            if past_key_values is not None:
                past_len = int(past_key_values.get_seq_length(layer_idx))
            else:
                past_len = 0
            k_len = past_len + q_len

            cache_position = kwargs.get("cache_position")
            position_ids = kwargs.get("position_ids")
            if cache_position is not None and len(cache_position) == q_len:
                abs_positions = [int(x) for x in cache_position.tolist()]
            elif position_ids is not None and position_ids.shape[-1] == q_len:
                if bsz != 1 and not all(
                    torch.equal(position_ids[0], position_ids[b]) for b in range(1, bsz)
                ):
                    raise ValueError("Unsupported multi-batch non-uniform position_ids layout")
                abs_positions = [int(x) for x in position_ids[0].tolist()]
            else:
                abs_positions = list(range(past_len, k_len))

            # Verify contiguous absolute position alignment against effective key length k_len
            if abs_positions != list(range(past_len, k_len)):
                raise ValueError(
                    f"Unsupported non-contiguous absolute positions on layer {layer_idx}: "
                    f"got {abs_positions[:4]}..{abs_positions[-2:]} vs expected [{past_len}..{k_len - 1}]"
                )

            if (not use_active_path) or all(p < start_q for p in abs_positions):
                state["body_only_calls"][layer_idx] += 1
                out = bound_orig_fwd(
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    **kwargs,
                )
            elif q_len == 1 and attention_mask is None:
                # Option A single-token decode path:
                # Preserve exact unmodified past_key_values (single update!), select kept keys/values
                # via index_select (including all k_len indices for non-bypass empty restriction),
                # and invoke the exact attention_interface with attention_mask=None (FlashAttention-2).
                state["decode_key_select_calls"][layer_idx] += 1
                state["tail_only_calls"][layer_idx] += 1
                state["eligible_rows_masked"][layer_idx] += 1

                input_shape = hidden_states.shape[:-1]
                hidden_shape = (*input_shape, -1, mod.head_dim)

                query_states = mod.q_norm(mod.q_proj(hidden_states).view(*hidden_shape)).transpose(1, 2)
                key_states = mod.k_norm(mod.k_proj(hidden_states).view(*hidden_shape)).transpose(1, 2)
                value_states = mod.v_proj(hidden_states).view(*hidden_shape).transpose(1, 2)

                cos, sin = position_embeddings
                query_states, key_states = apply_rotary(query_states, key_states, cos, sin)

                if past_key_values is not None:
                    key_states, value_states = past_key_values.update(key_states, value_states, mod.layer_idx)

                keep_idx = _get_decode_keep_indices(int(key_states.shape[2]), hidden_states.device)
                k_sel = key_states.index_select(2, keep_idx)
                v_sel = value_states.index_select(2, keep_idx)

                attention_interface = all_attn_fns.get_interface(mod.config._attn_implementation, eager_fn)
                call_kwargs = dict(kwargs)
                call_kwargs.pop("is_causal", None)
                attn_output, attn_weights = attention_interface(
                    mod,
                    query_states,
                    k_sel,
                    v_sel,
                    None,
                    dropout=0.0,
                    scaling=mod.scaling,
                    sliding_window=mod.sliding_window,
                    is_causal=False,
                    **call_kwargs,
                )
                gate = torch.sigmoid(mod.gate_proj(hidden_states)).unsqueeze(-1)
                gated_out = (attn_output * gate).reshape(*input_shape, -1).contiguous()
                out = (mod.o_proj(gated_out), attn_weights)
                del keep_idx, k_sel, v_sel
            else:
                n_elig = sum(1 for p in abs_positions if p >= start_q)
                state["composed_mask_calls"][layer_idx] += 1
                state["eligible_rows_masked"][layer_idx] += n_elig
                if n_elig == q_len:
                    state["tail_only_calls"][layer_idx] += 1
                else:
                    state["mixed_chunk_calls"][layer_idx] += 1

                blocked_vec = _get_blocked_vec(k_len, hidden_states.device)
                new_mask = compose_sdpa_oracle_mask(
                    attention_mask=attention_mask,
                    abs_positions=abs_positions,
                    k_len=k_len,
                    start_query_pos=start_q,
                    blocked_key_vec=blocked_vec,
                    batch_size=bsz,
                    device=hidden_states.device,
                )
                call_kwargs = dict(kwargs)
                call_kwargs.pop("is_causal", None)
                out = bound_orig_fwd(
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=new_mask,
                    past_key_values=past_key_values,
                    is_causal=False,
                    **call_kwargs,
                )
                del new_mask, blocked_vec

            if past_key_values is not None:
                state["last_seq_lengths"][layer_idx] = int(past_key_values.get_seq_length(layer_idx))
            return out

        return _wrapped_forward

    for l_idx in global_idxs:
        mod = model.model.layers[l_idx].self_attn
        had_inst = "forward" in mod.__dict__
        orig_dict_val = mod.__dict__.get("forward")
        bound_orig_fwd = mod.forward
        originals[l_idx] = (had_inst, orig_dict_val, bound_orig_fwd)
        mod.forward = _make_wrapped(l_idx, mod, bound_orig_fwd)

    try:
        yield state
    finally:
        for l_idx, (had_inst, orig_dict_val, _) in originals.items():
            mod = model.model.layers[l_idx].self_attn
            if had_inst:
                mod.forward = orig_dict_val
            else:
                mod.__dict__.pop("forward", None)

    missing = [i for i, cnt in state["call_counts"].items() if cnt == 0]
    if missing:
        raise RuntimeError(f"Phase 2C-1 mask hook never fired on global layer(s): {missing}")


@torch.no_grad()
def verify_phase2c_cache_integrity(
    *,
    model: Any,
    input_ids: torch.Tensor,
    start_query_pos: int,
    masked_key_indices: list[int],
    prefill_chunk_size: int = 4096,
    target_layers: tuple[int, ...] | list[int] | None = None,
    force_active_masked_path: bool = False,
) -> dict[str, Any]:
    """
    Two dedicated cache-integrity checks (`phase2c_plan.md` line 95):
      1. Prefix-only check ending strictly before `start_query_pos`: bit-for-bit (`0.0`) equality of
         global KV, sliding-window KV, rolling convolution states (explicitly verified non-empty for
         every conv layer), and logits vs. unhooked baseline.
      2. Full mixed-chunk run under the real/empty mask: bit-for-bit (`0.0`) equality of retained
         pre-question global KV `[0..start_query_pos-1]`, retained pre-question sliding-window KV
         (where history is still in-window), and EVERY pre-question body hidden output in the mixed
         chunk, plus exact single update count and sequence length per global layer.
    """
    global_idxs = _resolve_global_layers(model, target_layers=target_layers)
    layer_types = list(getattr(model.config, "layer_types", []))
    conv_layers = [i for i, lt in enumerate(layer_types) if lt == "conv"]
    sliding_layers = [i for i, lt in enumerate(layer_types) if lt == "sliding_attention"]
    prompt_len = int(input_ids.shape[1])

    # 1. Dedicated prefix-only run ending immediately before start_query_pos
    prefix_ids = input_ids[:, :start_query_pos]
    pkv_pre_u, log_pre_u = chunked_prefill_with_cache(model, prefix_ids, prefill_chunk_size=prefill_chunk_size)
    conv_pre_u = _extract_conv_states(pkv_pre_u, model)
    if len(conv_pre_u) != len(conv_layers):
        raise RuntimeError(f"Expected {len(conv_layers)} conv states, extracted {len(conv_pre_u)}")
    kv_pre_u = {l: tuple(t.detach().clone() for t in _extract_layer_kv(pkv_pre_u, l)) for l in global_idxs}
    sw_pre_u = {l: tuple(t.detach().clone() for t in _extract_layer_kv(pkv_pre_u, l)) for l in sliding_layers}
    del pkv_pre_u

    with phase2c_query_kv_mask_context(
        model,
        masked_key_indices=masked_key_indices,
        start_query_pos=start_query_pos,
        target_layers=global_idxs,
        force_active_masked_path=force_active_masked_path,
    ) as st_pre:
        pkv_pre_m, log_pre_m = chunked_prefill_with_cache(model, prefix_ids, prefill_chunk_size=prefill_chunk_size)
        conv_pre_m = _extract_conv_states(pkv_pre_m, model)
        if len(conv_pre_m) != len(conv_layers):
            raise RuntimeError(f"Expected {len(conv_layers)} masked conv states, extracted {len(conv_pre_m)}")
        max_pre_only_kv = 0.0
        for l in global_idxs:
            km, vm = _extract_layer_kv(pkv_pre_m, l)
            max_pre_only_kv = max(
                max_pre_only_kv,
                float((kv_pre_u[l][0].float() - km.float()).abs().max().item()),
                float((kv_pre_u[l][1].float() - vm.float()).abs().max().item()),
            )
        max_pre_only_sw = 0.0
        for l in sliding_layers:
            km, vm = _extract_layer_kv(pkv_pre_m, l)
            max_pre_only_sw = max(
                max_pre_only_sw,
                float((sw_pre_u[l][0].float() - km.float()).abs().max().item()),
                float((sw_pre_u[l][1].float() - vm.float()).abs().max().item()),
            )
        max_pre_only_conv = 0.0
        for l, cu in conv_pre_u.items():
            cm = conv_pre_m[l]
            max_pre_only_conv = max(max_pre_only_conv, float((cu.float() - cm.float()).abs().max().item()))
        max_pre_only_logit = float((log_pre_u.float() - log_pre_m.float()).abs().max().item())
        del pkv_pre_m
    del kv_pre_u, sw_pre_u, conv_pre_u, conv_pre_m

    # 2. Full mixed-chunk run under real/empty mask: check retained body KV [0..start_query_pos-1],
    #    retained in-window sliding body KV, and ALL pre-question body hidden outputs in the mixed chunk
    last_dec = model.model.layers[-1]
    body_h_cap: dict[str, torch.Tensor] = {}

    def _capture_mixed_body_rows(tag: str):
        seen = {"offset": 0}

        def _hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            q_l = int(h.shape[1])
            s0 = seen["offset"]
            seen["offset"] += q_l
            # Capture EVERY pre-question body row inside the chunk containing start_query_pos (or last body token)
            if s0 < start_query_pos <= s0 + q_l:
                pre_q_cnt = start_query_pos - s0
                body_h_cap[tag] = h[0, :pre_q_cnt].detach().float().clone()

        return _hook

    h_u = last_dec.register_forward_hook(_capture_mixed_body_rows("unhooked"))
    try:
        pkv_full_u, _ = chunked_prefill_with_cache(model, input_ids, prefill_chunk_size=prefill_chunk_size)
    finally:
        h_u.remove()

    kv_full_u = {
        l: (
            _extract_layer_kv(pkv_full_u, l)[0][:, :, :start_query_pos, :].detach().clone(),
            _extract_layer_kv(pkv_full_u, l)[1][:, :, :start_query_pos, :].detach().clone(),
        )
        for l in global_idxs
    }
    sw_full_u: dict[int, tuple[int, torch.Tensor, torch.Tensor]] = {}
    for l in sliding_layers:
        ks, vs = _extract_layer_kv(pkv_full_u, l)
        cum_l = int(pkv_full_u.get_seq_length(l))
        ret_l = int(ks.shape[2])
        win_start = cum_l - ret_l
        overlap = max(0, min(ret_l, start_query_pos - win_start))
        if overlap > 0:
            sw_full_u[l] = (overlap, ks[:, :, :overlap, :].detach().clone(), vs[:, :, :overlap, :].detach().clone())
    del pkv_full_u

    h_m = last_dec.register_forward_hook(_capture_mixed_body_rows("masked"))
    try:
        with phase2c_query_kv_mask_context(
            model,
            masked_key_indices=masked_key_indices,
            start_query_pos=start_query_pos,
            target_layers=global_idxs,
            force_active_masked_path=force_active_masked_path,
        ) as st_full:
            pkv_full_m, _ = chunked_prefill_with_cache(model, input_ids, prefill_chunk_size=prefill_chunk_size)
            max_mixed_kv = 0.0
            seq_lens_ok = True
            for l in global_idxs:
                km, vm = _extract_layer_kv(pkv_full_m, l)
                if int(pkv_full_m.get_seq_length(l)) != prompt_len:
                    seq_lens_ok = False
                max_mixed_kv = max(
                    max_mixed_kv,
                    float((kv_full_u[l][0].float() - km[:, :, :start_query_pos, :].float()).abs().max().item()),
                    float((kv_full_u[l][1].float() - vm[:, :, :start_query_pos, :].float()).abs().max().item()),
                )
            max_mixed_sw = 0.0
            for l, (ov, ku, vu) in sw_full_u.items():
                km, vm = _extract_layer_kv(pkv_full_m, l)
                max_mixed_sw = max(
                    max_mixed_sw,
                    float((ku.float() - km[:, :, :ov, :].float()).abs().max().item()),
                    float((vu.float() - vm[:, :, :ov, :].float()).abs().max().item()),
                )
            del pkv_full_m
    finally:
        h_m.remove()
    del kv_full_u, sw_full_u

    if "unhooked" not in body_h_cap or "masked" not in body_h_cap:
        # start_query_pos coincided with a chunk boundary (no mixed body rows in query chunk); body checked by prefix-only
        max_mixed_body_hidden = 0.0
        n_mixed_body_rows_checked = 0
    else:
        max_mixed_body_hidden = float((body_h_cap["unhooked"] - body_h_cap["masked"]).abs().max().item())
        n_mixed_body_rows_checked = int(body_h_cap["unhooked"].shape[0])

    n_expected_chunks = (prompt_len + prefill_chunk_size - 1) // prefill_chunk_size
    single_update_ok = all(st_full["call_counts"][l] == n_expected_chunks for l in global_idxs) and seq_lens_ok

    passed = bool(
        max_pre_only_kv == 0.0
        and max_pre_only_sw == 0.0
        and max_pre_only_conv == 0.0
        and max_pre_only_logit == 0.0
        and max_mixed_kv == 0.0
        and max_mixed_sw == 0.0
        and max_mixed_body_hidden == 0.0
        and single_update_ok
    )
    return {
        "n_conv_layers_checked": len(conv_layers),
        "n_sliding_layers_checked": len(sliding_layers),
        "n_mixed_body_rows_checked": n_mixed_body_rows_checked,
        "prefix_only_max_kv_diff": max_pre_only_kv,
        "prefix_only_max_sliding_kv_diff": max_pre_only_sw,
        "prefix_only_max_conv_diff": max_pre_only_conv,
        "prefix_only_max_logit_diff": max_pre_only_logit,
        "prefix_only_composed_calls": st_pre["composed_mask_calls"],
        "mixed_chunk_max_pre_kv_diff": max_mixed_kv,
        "mixed_chunk_max_pre_sliding_kv_diff": max_mixed_sw,
        "mixed_chunk_max_body_hidden_diff": max_mixed_body_hidden,
        "single_update_per_layer_ok": single_update_ok,
        "full_call_counts": st_full["call_counts"],
        "full_last_seq_lengths": st_full["last_seq_lengths"],
        "passed": passed,
    }


@torch.no_grad()
def verify_phase2c_empty_mask_parity(
    *,
    model: Any,
    input_ids: torch.Tensor,
    start_query_pos: int,
    candidate_seqs: list[tuple[str, list[int]]],
    decode_steps: int = 16,
    prefill_chunk_size: int = 4096,
    max_abs_tol: float = 1e-4,
    target_layers: tuple[int, ...] | list[int] | None = None,
) -> dict[str, Any]:
    """
    Validate the ACTUAL composed-mask SDPA path with an EMPTY blocked-key vector
    (`force_active_masked_path=True`, NO bypass!) against unhooked SDPA on:
      1. Full-vocabulary prefill logits (`<= max_abs_tol`, identical top-1),
      2. Multi-token candidate scoring parity (`<= max_abs_tol`) & reversed order (`0.0` diff)
         using independent cache copies inside `score_candidates_from_preserved_cache`,
      3. `decode_steps` identical-prefix decode steps comparing FULL-VOCABULARY logits and top-1
         at EVERY single step (`<= max_abs_tol`),
      4. Dedicated prefix-only & mixed-chunk cache integrity checks (`0.0` diff),
      5. Guaranteed hook restoration and verified active-path invocation counts.
    """
    global_idxs = _resolve_global_layers(model, target_layers=target_layers)
    device = input_ids.device
    device_str = str(device)
    prompt_len = int(input_ids.shape[1])
    had_before = {l: ("forward" in model.model.layers[l].self_attn.__dict__) for l in global_idxs}

    # 1. Unhooked SDPA baseline prefill + candidates + deterministic decode trajectory
    pkv_u, logits_u = chunked_prefill_with_cache(model, input_ids, prefill_chunk_size=prefill_chunk_size)
    sc_u_fwd = score_candidates_from_preserved_cache(
        model=model, past_kv=pkv_u, last_logits=logits_u, prompt_len=prompt_len,
        candidate_token_seqs=candidate_seqs, device=device_str,
    )
    sc_u_rev = score_candidates_from_preserved_cache(
        model=model, past_kv=pkv_u, last_logits=logits_u, prompt_len=prompt_len,
        candidate_token_seqs=list(reversed(candidate_seqs)), device=device_str,
    )
    # Feed identical deterministic token prefixes at every decode step on both paths
    prefix_tokens: list[int] = [int(logits_u[0].argmax().item())]
    unhooked_step_logits: list[torch.Tensor] = [logits_u[0].float().detach().clone()]
    cur_kv_u = pkv_u
    for step in range(int(decode_steps)):
        nxt = torch.tensor([[prefix_tokens[-1]]], device=device, dtype=torch.long)
        pos = torch.tensor([[prompt_len + step]], device=device, dtype=torch.long)
        out_u = model(input_ids=nxt, position_ids=pos, past_key_values=cur_kv_u, use_cache=True)
        cur_kv_u = out_u.past_key_values
        lg_step = out_u.logits[0, -1].float().detach().clone()
        unhooked_step_logits.append(lg_step)
        prefix_tokens.append(int(lg_step.argmax().item()))
    del cur_kv_u, pkv_u

    # 2. Active empty-mask composed SDPA path (NO bypass!)
    with phase2c_query_kv_mask_context(
        model,
        masked_key_indices=[],
        start_query_pos=start_query_pos,
        target_layers=global_idxs,
        force_active_masked_path=True,
    ) as st:
        pkv_m, logits_m = chunked_prefill_with_cache(model, input_ids, prefill_chunk_size=prefill_chunk_size)
        sc_m_fwd = score_candidates_from_preserved_cache(
            model=model, past_kv=pkv_m, last_logits=logits_m, prompt_len=prompt_len,
            candidate_token_seqs=candidate_seqs, device=device_str,
        )
        sc_m_rev = score_candidates_from_preserved_cache(
            model=model, past_kv=pkv_m, last_logits=logits_m, prompt_len=prompt_len,
            candidate_token_seqs=list(reversed(candidate_seqs)), device=device_str,
        )

        max_prefill_diff = float((unhooked_step_logits[0] - logits_m[0].float()).abs().max().item())
        prefill_top1_ok = int(unhooked_step_logits[0].argmax().item()) == int(logits_m[0].argmax().item())

        max_decode_logit_diff = 0.0
        all_decode_top1_ok = True
        cur_kv_m = pkv_m
        for step in range(int(decode_steps)):
            # Feed the EXACT SAME token prefix as baseline!
            nxt = torch.tensor([[prefix_tokens[step]]], device=device, dtype=torch.long)
            pos = torch.tensor([[prompt_len + step]], device=device, dtype=torch.long)
            out_m = model(input_ids=nxt, position_ids=pos, past_key_values=cur_kv_m, use_cache=True)
            cur_kv_m = out_m.past_key_values
            lg_m = out_m.logits[0, -1].float()
            d_step = float((unhooked_step_logits[step + 1] - lg_m).abs().max().item())
            max_decode_logit_diff = max(max_decode_logit_diff, d_step)
            if int(unhooked_step_logits[step + 1].argmax().item()) != int(lg_m.argmax().item()):
                all_decode_top1_ok = False
        del cur_kv_m, pkv_m
    del unhooked_step_logits

    had_after = {l: ("forward" in model.model.layers[l].self_attn.__dict__) for l in global_idxs}
    hooks_restored = had_before == had_after

    max_cand_vs_u = 0.0
    max_cand_rev_u = 0.0
    max_cand_rev_m = 0.0
    for lbl, _ in candidate_seqs:
        for a, b in zip(sc_u_fwd[lbl]["token_logps"], sc_m_fwd[lbl]["token_logps"]):
            max_cand_vs_u = max(max_cand_vs_u, abs(a - b))
        for a, b in zip(sc_u_fwd[lbl]["token_logps"], sc_u_rev[lbl]["token_logps"]):
            max_cand_rev_u = max(max_cand_rev_u, abs(a - b))
        for a, b in zip(sc_m_fwd[lbl]["token_logps"], sc_m_rev[lbl]["token_logps"]):
            max_cand_rev_m = max(max_cand_rev_m, abs(a - b))

    cache_chk = verify_phase2c_cache_integrity(
        model=model,
        input_ids=input_ids,
        start_query_pos=start_query_pos,
        masked_key_indices=[],
        prefill_chunk_size=prefill_chunk_size,
        target_layers=global_idxs,
        force_active_masked_path=True,
    )

    active_fired = all(
        st["mixed_chunk_calls"][l] >= 1
        and st["composed_mask_calls"][l] >= 1
        and st["decode_key_select_calls"][l] >= int(decode_steps)
        and st["tail_only_calls"][l] >= int(decode_steps) + 2
        for l in global_idxs
    )
    passed = bool(
        max_prefill_diff <= max_abs_tol
        and prefill_top1_ok
        and max_decode_logit_diff <= max_abs_tol
        and all_decode_top1_ok
        and max_cand_vs_u <= max_abs_tol
        and max_cand_rev_u == 0.0
        and max_cand_rev_m == 0.0
        and cache_chk["passed"]
        and hooks_restored
        and active_fired
    )
    return {
        "decode_mode": st["decode_mode"],
        "max_prefill_logit_diff": max_prefill_diff,
        "prefill_top1_agree": prefill_top1_ok,
        "decode_steps_checked": int(decode_steps),
        "max_decode_step_logit_diff": max_decode_logit_diff,
        "all_decode_top1_agree": all_decode_top1_ok,
        "max_cand_logp_diff_vs_sdpa": max_cand_vs_u,
        "max_cand_order_reversal_diff_baseline": max_cand_rev_u,
        "max_cand_order_reversal_diff_empty_mask": max_cand_rev_m,
        "cache_integrity": cache_chk,
        "hooks_restored": hooks_restored,
        "active_path_fired_all_stages": active_fired,
        "composed_mask_calls": st["composed_mask_calls"],
        "decode_key_select_calls": st["decode_key_select_calls"],
        "mixed_chunk_calls": st["mixed_chunk_calls"],
        "tail_only_calls": st["tail_only_calls"],
        "tolerance": max_abs_tol,
        "passed": passed,
    }


@contextlib.contextmanager
def phase2c_six_layer_probe_context(
    model: Any,
    *,
    capture_positions: list[int],
    layout: dict[str, Any],
    target_layers: tuple[int, ...] | list[int] | None = None,
):
    """
    Zero-perturbation read-only streaming replay across all 6 global layers `[2, 6, 10, 14, 18, 22]`
    at `capture_positions`, normalizing softmax over EVERY causally visible token (header, prose,
    question, template, and record tokens) and capturing `gate_val`, pre/post-gate norms, masses,
    and peak-logit margins for all heads.
    """
    global_idxs = _resolve_global_layers(model, target_layers=target_layers)
    capture_set = {int(p) for p in capture_positions}
    partial_rope = float(
        getattr(model.config, "rope_parameters", {}).get("full_attention", {}).get("partial_rotary_factor", 0.5)
    )
    state: dict[str, Any] = {
        "target_layers": list(global_idxs),
        "call_counts": {i: 0 for i in global_idxs},
        "telemetry": {},
    }
    originals: dict[int, tuple[bool, Any]] = {}

    def _make_wrapped(layer_idx: int, mod: Any):
        mod_globals = mod.forward.__globals__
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

            for q_local, abs_pos in enumerate(abs_positions):
                if abs_pos in capture_set:
                    q_vec = query_states[0, :, q_local, :]
                    k_causal = key_states[0, :, : abs_pos + 1, :]
                    lt, lr, ln = decompose_qk_logits(
                        q_vec, k_causal, mod.scaling, partial_rotary_factor=partial_rope
                    )
                    per_head = measure_phase2b1_layer14_row(
                        logits_total=lt, logits_rot=lr, logits_nope=ln, layout=layout
                    )
                    pre_h = attn_output[0, q_local].float()
                    g_h = gate[0, q_local, :, 0].float()
                    post_h = pre_h * g_h.unsqueeze(-1)
                    pre_norms = torch.linalg.vector_norm(pre_h, dim=-1)
                    post_norms = torch.linalg.vector_norm(post_h, dim=-1)
                    for h_idx, h_row in enumerate(per_head):
                        h_row["gate_val"] = round(float(g_h[h_idx].item()), 6)
                        h_row["pre_gate_norm"] = round(float(pre_norms[h_idx].item()), 4)
                        h_row["post_gate_norm"] = round(float(post_norms[h_idx].item()), 4)
                    state["telemetry"].setdefault(layer_idx, {})[int(abs_pos)] = per_head

            gated_out = (attn_output * gate).reshape(*input_shape, -1).contiguous()
            return mod.o_proj(gated_out), attn_weights

        return _wrapped_forward

    for l_idx in global_idxs:
        mod = model.model.layers[l_idx].self_attn
        originals[l_idx] = ("forward" in mod.__dict__, mod.__dict__.get("forward"))
        mod.forward = _make_wrapped(l_idx, mod)

    try:
        yield state
    finally:
        for l_idx, (had_inst, orig_fwd) in originals.items():
            mod = model.model.layers[l_idx].self_attn
            if had_inst:
                mod.forward = orig_fwd
            else:
                mod.__dict__.pop("forward", None)

    missing = [i for i, cnt in state["call_counts"].items() if cnt == 0]
    if missing:
        raise RuntimeError(f"Six-layer probe hook never fired on global layer(s): {missing}")


@torch.no_grad()
def verify_phase2c_six_layer_probe_parity(
    *,
    model: Any,
    input_ids: torch.Tensor,
    layout: dict[str, Any],
    capture_positions: list[int],
    prefill_chunk_size: int = 4096,
    max_abs_tol: float = 1e-4,
    target_layers: tuple[int, ...] | list[int] | None = None,
) -> dict[str, Any]:
    global_idxs = _resolve_global_layers(model, target_layers=target_layers)
    had_before = {l: ("forward" in model.model.layers[l].self_attn.__dict__) for l in global_idxs}

    pkv_u, logits_u = chunked_prefill_with_cache(model, input_ids, prefill_chunk_size=prefill_chunk_size)
    del pkv_u

    with phase2c_six_layer_probe_context(
        model, capture_positions=capture_positions, layout=layout, target_layers=global_idxs
    ) as st:
        pkv_h, logits_h = chunked_prefill_with_cache(model, input_ids, prefill_chunk_size=prefill_chunk_size)
    del pkv_h

    had_after = {l: ("forward" in model.model.layers[l].self_attn.__dict__) for l in global_idxs}
    hooks_restored = had_before == had_after
    max_abs = float((logits_u[0].float() - logits_h[0].float()).abs().max().item())
    top1_agree = int(logits_u[0].argmax().item()) == int(logits_h[0].argmax().item())
    all_captured = all(set(st["telemetry"].get(l, {}).keys()) == {int(p) for p in capture_positions} for l in global_idxs)
    passed = bool(max_abs <= max_abs_tol and top1_agree and hooks_restored and all_captured)
    return {
        "target_layers": global_idxs,
        "max_abs_diff": max_abs,
        "top1_agree": top1_agree,
        "hooks_restored": hooks_restored,
        "all_layers_and_positions_captured": all_captured,
        "passed": passed,
    }


def summarize_phase2c_layer_heads(
    per_head_rows: list[dict[str, Any]],
    *,
    include_historical_l14_heads: bool = False,
) -> dict[str, Any]:
    """
    Declared layer summary across ALL heads (`16` heads on LFM3-1.7B), plus separate reporting
    of the historical six Layer-14 heads `(15, 12, 9, 2, 5, 14)` when `include_historical_l14_heads=True`.
    """
    out: dict[str, Any] = {
        "n_heads": len(per_head_rows),
        "req_val_mass": round(statistics.median(r["req_val_mass"] for r in per_head_rows), 8),
        "req_key_mass": round(statistics.median(r["req_key_mass"] for r in per_head_rows), 8),
        "alt_val_mass": round(statistics.median(r["alt_val_mass"] for r in per_head_rows), 8),
        "comp_val_pool_mass": round(statistics.median(r["comp_val_pool_mass"] for r in per_head_rows), 8),
        "bos_header_mass": round(statistics.median(r["regions"]["bos_header_mass"] for r in per_head_rows), 8),
        "final_question_mass": round(statistics.median(r["regions"]["final_question_mass"] for r in per_head_rows), 8),
        "query_key_mass": round(statistics.median(r["regions"]["query_key_mass"] for r in per_head_rows), 8),
        "req_minus_alt_val_total": round(statistics.median(r["req_minus_alt_val"]["total"] for r in per_head_rows), 6),
        "req_minus_alt_val_rot": round(statistics.median(r["req_minus_alt_val"]["rot"] for r in per_head_rows), 6),
        "req_minus_alt_val_nope": round(statistics.median(r["req_minus_alt_val"]["nope"] for r in per_head_rows), 6),
        "req_minus_max_comp_val_total": round(statistics.median(r["req_minus_max_comp_val"]["total"] for r in per_head_rows), 6),
        "req_minus_max_comp_val_rot": round(statistics.median(r["req_minus_max_comp_val"]["rot"] for r in per_head_rows), 6),
        "req_minus_max_comp_val_nope": round(statistics.median(r["req_minus_max_comp_val"]["nope"] for r in per_head_rows), 6),
        "median_target_token_rank_all_vals": round(
            statistics.median(r["req_minus_max_comp_val"]["target_rank_all_vals"] for r in per_head_rows), 2
        ),
        "n_heads_comp_nonhex": sum(1 for r in per_head_rows if not r["req_minus_max_comp_val"]["competitor_is_valid_hex"]),
        "gate_val_median": round(statistics.median(r["gate_val"] for r in per_head_rows), 6),
        "gate_val_mean": round(statistics.mean(r["gate_val"] for r in per_head_rows), 6),
        "pre_gate_norm_median": round(statistics.median(r["pre_gate_norm"] for r in per_head_rows), 4),
        "post_gate_norm_median": round(statistics.median(r["post_gate_norm"] for r in per_head_rows), 4),
    }
    if include_historical_l14_heads and len(per_head_rows) >= max(FROZEN_L14_HEADS) + 1:
        fh_rows = [per_head_rows[h] for h in FROZEN_L14_HEADS]
        hist = summarize_frozen_layer14_heads(per_head_rows)
        hist["gate_val_median"] = round(statistics.median(r["gate_val"] for r in fh_rows), 6)
        hist["gate_val_mean"] = round(statistics.mean(r["gate_val"] for r in fh_rows), 6)
        out["historical_l14_six_heads"] = hist
    return out


def compare_phase2c_with_phase2b1_layer14(
    *,
    phase2c_probe_rows: list[dict[str, Any]],
    phase2b1_probe_rows: list[dict[str, Any]],
    mass_tol: float = 1e-4,
    margin_tol: float = 1e-3,
) -> dict[str, Any]:
    """
    Match all 32 Stage-1 replay prompts to historical Phase 2B.1 `layer14_probe.jsonl`
    by `item_id`, `prompt_sha256`, `last_question_pos`, and `last_prompt_pos` (`phase2c_plan.md` line 103).
    Independently recomputes six-head summaries from raw per-head fields on both runs and compares
    shared per-head fields at stored precision.
    """
    hist_by_id = {r["item_id"]: r for r in phase2b1_probe_rows}
    missing: list[str] = []
    meta_mismatches: list[str] = []
    max_mass_diff = 0.0
    max_margin_diff = 0.0
    max_hist6_diff = 0.0
    rank_mismatches = 0
    matched_count = 0

    for pr in phase2c_probe_rows:
        iid = pr["item_id"]
        hr = hist_by_id.get(iid)
        if hr is None:
            missing.append(iid)
            continue
        if (
            pr["prompt_sha256"] != hr["prompt_sha256"]
            or int(pr["last_question_pos"]) != int(hr["last_question_pos"])
            or int(pr["last_prompt_pos"]) != int(hr["last_prompt_pos"])
        ):
            meta_mismatches.append(iid)
            continue
        matched_count += 1

        l14_new = pr["by_layer_all_heads"]["14"]
        for pos_key, hist_key in (("last_question", "all_heads_last_question"), ("last_prompt", "all_heads_last_prompt")):
            new_heads = l14_new[pos_key]
            old_heads = hr[hist_key]
            if len(new_heads) != len(old_heads):
                meta_mismatches.append(f"{iid}:{pos_key}:head_len")
                continue
            for nh, oh in zip(new_heads, old_heads):
                for fld in ("req_val_mass", "alt_val_mass", "req_key_mass", "alt_key_mass", "comp_val_pool_mass"):
                    max_mass_diff = max(max_mass_diff, abs(float(nh[fld]) - float(oh[fld])))
                for rfld in ("bos_header_mass", "final_question_mass", "query_key_mass"):
                    max_mass_diff = max(max_mass_diff, abs(float(nh["regions"][rfld]) - float(oh["regions"][rfld])))
                for mfld in ("req_minus_alt_val", "req_minus_max_comp_val"):
                    for comp in ("total", "rot", "nope"):
                        max_margin_diff = max(max_margin_diff, abs(float(nh[mfld][comp]) - float(oh[mfld][comp])))
                if int(nh["req_minus_max_comp_val"]["target_rank_all_vals"]) != int(oh["req_minus_max_comp_val"]["target_rank_all_vals"]):
                    rank_mismatches += 1

            # Independently recompute 6-head summaries from both runs
            s_new = summarize_frozen_layer14_heads(new_heads)
            s_old = summarize_frozen_layer14_heads(old_heads)
            for k in ("req_val_mass", "req_minus_alt_val_total", "req_minus_max_comp_val_total"):
                max_hist6_diff = max(max_hist6_diff, abs(float(s_new[k]) - float(s_old[k])))

    passed = bool(
        not missing
        and not meta_mismatches
        and matched_count == len(phase2c_probe_rows)
        and max_mass_diff <= mass_tol
        and max_margin_diff <= margin_tol
    )
    return {
        "n_expected": len(phase2c_probe_rows),
        "n_matched": matched_count,
        "missing_ids": missing,
        "meta_mismatches": meta_mismatches,
        "max_per_head_mass_diff": round(max_mass_diff, 8),
        "max_per_head_margin_diff": round(max_margin_diff, 6),
        "max_recomputed_hist6_diff": round(max_hist6_diff, 6),
        "target_token_rank_mismatches": rank_mismatches,
        "mass_tol": mass_tol,
        "margin_tol": margin_tol,
        "passed": passed,
    }


def load_phase2b1_saved_output_lengths(items_csv: Path) -> dict[str, int]:
    """Load exact saved Phase 2B.1 per-item output token counts for realistic full-output forecasting."""
    out: dict[str, int] = {}
    with items_csv.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out[row["item_id"]] = int(row["output_tokens"])
    return out


def project_phase2c1_budget(
    *,
    remaining_probe_count: int,
    remaining_cells: list[dict[str, Any]],
    saved_output_tokens_by_item: dict[str, int],
    probe_seconds_per_prompt: float,
    baseline_prefill_s: float,
    baseline_decode_s_per_tok: float,
    baseline_cand_s: float,
    masked_prefill_s: float,
    masked_decode_s_per_tok: float,
    masked_cand_s: float,
    elapsed_pod_seconds: float,
    rate_per_hr: float,
    authorized_limit_usd: float = 0.90,
    extra_cap_hit_tokens: int = 0,
    extra_overhead_seconds: float = 0.0,
    export_buffer_seconds: float = 180.0,
    shutdown_buffer_seconds: float = 60.0,
    unposted_charges_usd: float = 0.0,
) -> dict[str, Any]:
    """
    Full-output budget forecast (`phase2c_plan.md` lines 195-201):
      - Never uses 128 pilot tokens as output forecast; uses matched Phase 2B.1 saved output lengths
        (47,410 tokens across the full 24 UUID-dense + 16 structured cells) + optional extra cap-hit sensitivity.
      - Applies exact `projected_total_usd = billed_usd + rate * (1.25 * remaining_s + 180 + 60) / 3600`.
    """
    if rate_per_hr <= 0.0 or elapsed_pod_seconds < 0.0 or authorized_limit_usd <= 0.0:
        raise ValueError(
            f"Unverified/invalid budget inputs: rate_per_hr={rate_per_hr}, "
            f"elapsed_pod_seconds={elapsed_pod_seconds}, authorized_limit_usd={authorized_limit_usd}"
        )
    rem_probe_s = float(remaining_probe_count) * float(probe_seconds_per_prompt)
    rem_eval_s = 0.0
    total_proj_out_toks = 0
    for cell in remaining_cells:
        iid = cell["item_id"]
        if iid not in saved_output_tokens_by_item:
            raise KeyError(f"Missing saved Phase 2B.1 output length for {iid}")
        proj_tok = int(saved_output_tokens_by_item[iid])
        total_proj_out_toks += proj_tok
        if cell["arm"] == "baseline_unhooked":
            rem_eval_s += baseline_prefill_s + proj_tok * baseline_decode_s_per_tok + baseline_cand_s
        else:
            rem_eval_s += masked_prefill_s + proj_tok * masked_decode_s_per_tok + masked_cand_s
    if extra_cap_hit_tokens > 0:
        total_proj_out_toks += int(extra_cap_hit_tokens)
        rem_eval_s += float(extra_cap_hit_tokens) * max(baseline_decode_s_per_tok, masked_decode_s_per_tok)

    rem_total_s = rem_probe_s + rem_eval_s + float(extra_overhead_seconds)
    gate = check_phase2b1_budget_gate(
        authorized_limit_usd=authorized_limit_usd,
        all_in_usd_per_hr=rate_per_hr,
        elapsed_pod_seconds=elapsed_pod_seconds,
        projected_remaining_work_seconds=rem_total_s,
        export_buffer_seconds=export_buffer_seconds,
        shutdown_buffer_seconds=shutdown_buffer_seconds,
        contingency_factor=1.25,
        unposted_charges_usd=unposted_charges_usd,
    )
    return {
        "remaining_probe_count": int(remaining_probe_count),
        "remaining_cell_count": len(remaining_cells),
        "projected_output_tokens": total_proj_out_toks,
        "remaining_probe_seconds": round(rem_probe_s, 2),
        "remaining_eval_seconds": round(rem_eval_s, 2),
        **gate,
    }


def build_phase2c1_schedule(
    items: list[dict[str, Any]],
) -> tuple[list[tuple[str, list[dict[str, Any]]]], list[tuple[str, list[dict[str, Any]]]]]:
    """
    Build exact paired table-grouped schedules for reduced Phase 2C-1:
      - Stage 1 (`32` read-only six-layer prefills): `mid_0, mid_560, mid_1118, mid_structured` in manifest order.
      - Stage 2 (`40` paired generations + candidate pairs): 5 `(condition, arm)` cells per `(table, query)`,
        rotating cell order across the 4 tables and reversing on each table's second query.
    """
    base_sched = build_phase2b1_manifest_schedule(items, require_four_crossed_combos=True)
    stage1: list[tuple[str, list[dict[str, Any]]]] = []
    stage2: list[tuple[str, list[dict[str, Any]]]] = []

    for t_idx, (tid, grp) in enumerate(base_sched):
        s1_grp = [it for it in grp if it["condition"] in PHASE2C1_STAGE1_CONDITIONS]
        if len(s1_grp) != 8:
            raise ValueError(f"Expected 8 Stage-1 items on {tid}, got {len(s1_grp)}")
        stage1.append((tid, s1_grp))

        first_q = grp[0]["query_tag"]
        second_q = "q2" if first_q == "q1" else "q1"
        by_cq = {(it["condition"], it["query_tag"]): it for it in grp}

        n_cells = len(PHASE2C1_STAGE2_CELLS)
        rot = t_idx % n_cells
        q_first_cells = list(PHASE2C1_STAGE2_CELLS[rot:] + PHASE2C1_STAGE2_CELLS[:rot])
        q_second_cells = list(reversed(q_first_cells))

        s2_grp: list[dict[str, Any]] = []
        for q_tag, cell_list in ((first_q, q_first_cells), (second_q, q_second_cells)):
            for cond, arm in cell_list:
                it = by_cq[(cond, q_tag)]
                cell_id = f"{it['item_id']}__{arm}"
                s2_grp.append(
                    {
                        "cell_id": cell_id,
                        "item_id": it["item_id"],
                        "table_id": tid,
                        "table_index": int(it["table_index"]),
                        "condition": cond,
                        "arm": arm,
                        "query_tag": q_tag,
                        "sampling_seed": int(it["sampling_seed"]),
                        "candidate_score_order": list(it["candidate_score_order"]),
                        "prompt_sha256": it["prompt_sha256"],
                        "item_meta": it,
                    }
                )
        if len(s2_grp) != 10:
            raise ValueError(f"Expected 10 Stage-2 cells on {tid}, got {len(s2_grp)}")
        stage2.append((tid, s2_grp))

    return stage1, stage2


def evaluate_phase2c1_decision(
    *,
    valid_and_complete: bool,
    invalid_reasons: list[str] | None,
    mid1118_net_gain: int,
    mid1118_tables_improved: int,
    mid1118_mask_k1_switches: int,
    structured_net_gain: int,
    structured_tables_improved: int,
    structured_mask_k1_switches: int,
) -> dict[str, Any]:
    """Predeclared Phase 2C-1 ordered five-outcome decision rule (`phase2c_plan.md`)."""
    p_crit = {
        "net_gain_ge_4": bool(mid1118_net_gain >= 4),
        "tables_improved_ge_3": bool(mid1118_tables_improved >= 3),
        "k1_switches_ge_3": bool(mid1118_mask_k1_switches >= 3),
    }
    s_crit = {
        "net_gain_ge_4": bool(structured_net_gain >= 4),
        "tables_improved_ge_3": bool(structured_tables_improved >= 3),
        "k1_switches_ge_3": bool(structured_mask_k1_switches >= 3),
    }
    p_n = sum(p_crit.values())
    s_n = sum(s_crit.values())
    p_all = p_n == 3
    s_all = s_n == 3

    if not valid_and_complete:
        decision = "INVALID_OR_INCOMPLETE"
    elif p_all and s_all:
        decision = "ORACLE_RESCUE_ON_DEV_TABLES"
    elif p_all != s_all:
        decision = "CONDITION_SPECIFIC_ORACLE_RESCUE"
    elif p_n > 0:
        decision = "MIXED_ORACLE_RESULT"
    else:
        decision = "NO_DEMONSTRATED_RESCUE"

    return {
        "valid_and_complete": bool(valid_and_complete),
        "invalid_reasons": list(invalid_reasons or []),
        "primary_mid_1118": {
            "net_gain": int(mid1118_net_gain),
            "tables_improved": int(mid1118_tables_improved),
            "mask_k1_switches": int(mid1118_mask_k1_switches),
            "criteria": p_crit,
            "n_criteria_passed": p_n,
            "passed_all": p_all,
        },
        "secondary_mid_structured": {
            "net_gain": int(structured_net_gain),
            "tables_improved": int(structured_tables_improved),
            "mask_k1_switches": int(structured_mask_k1_switches),
            "criteria": s_crit,
            "n_criteria_passed": s_n,
            "passed_all": s_all,
        },
        "discordant_across_conditions": bool(p_all != s_all),
        "decision": decision,
        "stop_for_owner_review": True,
        "authorizes_training_or_deployment": False,
    }
