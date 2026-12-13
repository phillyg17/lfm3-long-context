"""
Phase 4 LFM3-1.7B 6-global-layer mechanistic telemetry & controlled causal patching (todo.md §8).

Key invariants:
  - Never materializes an O(L^2) attention matrix: computes exact float32 attention logits
    ONLY at explicitly requested query positions (O(|Q_sel| * L) memory, <20 MB even at 128K).
  - Exact verified LFM3-1.7B partial-RoPE channel split (`modeling_lfm3.py:105-164`):
      * ROT_CHANNELS  = [0..31, 64..95]  (64 rotated channels, rope_theta=1,000,000)
      * NOPE_CHANNELS = [32..63, 96..127] (64 unrotated content channels)
  - Captures per-head sigmoid `gate_proj` values, pre-gate norms, and post-gate norms.
  - Supports exact teacher-forced multi-token answer likelihood (cloning preserved patched
    `past_key_values` cleanly across candidates) plus full-vocabulary hook parity verification.
  - Supports controlled clean/corrupt activation & gate patching with mandatory identity,
    non-overlapping post-divergence irrelevant-position, and unrelated-head negative controls,
    as well as frozen head-set selection across dev groups.
"""

from __future__ import annotations

import contextlib
import copy
import math
from collections import defaultdict
from typing import Any

import torch

from lfm3_lc.runner import GLOBAL_LAYERS, get_global_attention_layer_indices

# Verified against LiquidAI/LFM3-1.7B modeling_lfm3.py:105-164 (head_dim=128, partial_rotary_factor=0.5)
ROT_CHANNELS: tuple[int, ...] = tuple(range(0, 32)) + tuple(range(64, 96))
NOPE_CHANNELS: tuple[int, ...] = tuple(range(32, 64)) + tuple(range(96, 128))


def get_partial_rope_channel_indices(head_dim: int, partial_rotary_factor: float = 0.5) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """
    Return exact `(rot_channels, nope_channels)` for LFM3's zero-tail partial-RoPE layout
    (`modeling_lfm3.py:108-120` & `rotate_half`: first `rope_angles` of each half are rotated).
    For LFM3-1.7B (`head_dim=128`, `partial_rotary_factor=0.5`), this equals `(ROT_CHANNELS, NOPE_CHANNELS)`.
    """
    if head_dim == 128 and abs(partial_rotary_factor - 0.5) < 1e-9:
        return ROT_CHANNELS, NOPE_CHANNELS
    half = head_dim // 2
    rope_angles = int(partial_rotary_factor * head_dim) // 2
    rot = tuple(range(0, rope_angles)) + tuple(range(half, half + rope_angles))
    nope = tuple(range(rope_angles, half)) + tuple(range(half + rope_angles, head_dim))
    return rot, nope


def decompose_qk_logits(
    q_vec: torch.Tensor,
    k_mat: torch.Tensor,
    scaling: float,
    *,
    partial_rotary_factor: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Decompose exact scaled dot-product attention logits into rotated (RoPE) and
    unrotated (NoPE) channel contributions for LFM3's partial-RoPE layout.

    Args:
        q_vec: (num_heads, head_dim) tensor at one query position
        k_mat: (num_heads, k_len, head_dim) tensor of causal keys
        scaling: 1 / sqrt(head_dim)
    Returns:
        (logits_total, logits_rot, logits_nope), each (num_heads, k_len) float32.
    """
    head_dim = int(q_vec.shape[-1])
    if head_dim % 2 != 0:
        raise ValueError(f"Expected even head_dim for partial-RoPE split, got {head_dim}")
    rot_ch, nope_ch = get_partial_rope_channel_indices(head_dim, partial_rotary_factor)
    rot_idx = torch.tensor(rot_ch, device=q_vec.device, dtype=torch.long)
    nope_idx = torch.tensor(nope_ch, device=q_vec.device, dtype=torch.long)

    q_f = q_vec.float()
    k_f = k_mat.float()
    num_q_heads = int(q_f.shape[0])
    num_k_heads = int(k_f.shape[0])
    if num_q_heads == num_k_heads:
        logits_rot = torch.einsum("hd,hkd->hk", q_f[:, rot_idx], k_f[:, :, rot_idx]) * float(scaling)
        logits_nope = torch.einsum("hd,hkd->hk", q_f[:, nope_idx], k_f[:, :, nope_idx]) * float(scaling)
    elif num_q_heads % num_k_heads == 0:
        # Memory-efficient GQA decomposition (avoids materializing 4x repeated float32 KV at 64K/128K)
        g = num_q_heads // num_k_heads
        q_rot = q_f[:, rot_idx].view(num_k_heads, g, -1)
        q_nope = q_f[:, nope_idx].view(num_k_heads, g, -1)
        logits_rot = torch.einsum("kgd,knd->kgn", q_rot, k_f[:, :, rot_idx]).reshape(num_q_heads, -1) * float(scaling)
        logits_nope = torch.einsum("kgd,knd->kgn", q_nope, k_f[:, :, nope_idx]).reshape(num_q_heads, -1) * float(scaling)
    else:
        raise ValueError(f"Incompatible Q/K head counts: {num_q_heads} vs {num_k_heads}")
    logits_total = logits_rot + logits_nope
    return logits_total, logits_rot, logits_nope


def _span_indices(spans: list[list[int]], max_len: int) -> list[int]:
    idx: list[int] = []
    for s, e in spans:
        lo = max(0, int(s))
        hi = min(max_len, int(e))
        if hi > lo:
            idx.extend(range(lo, hi))
    return sorted(set(idx))


def select_irrelevant_position(
    prompt_len: int,
    *,
    evidence_spans: list[list[int]],
    distractor_spans: list[list[int]],
    query_span: list[int] | None = None,
    first_diff_token_pos: int | None = None,
    margin: int = 16,
    sink_guard: int = 16,
) -> tuple[int, int]:
    """
    Choose a deterministic irrelevant haystack position strictly avoiding:
      - initial sink positions `[0, sink_guard)`
      - final query neighborhood `[prompt_len - margin, prompt_len)` and `query_span ± margin`
      - EVERY evidence and distractor span expanded by `±margin`
      - positions strictly before `first_diff_token_pos + margin` when a counterfactual pair exists
        (prevents selecting an earlier position where clean and corrupt activations are identical!).

    Returns:
      (chosen_pos, min_distance_to_any_evidence_or_distractor_span)
    Raises ValueError if no valid non-overlapping position exists.
    """
    forbidden: list[tuple[int, int]] = []
    raw_special: list[tuple[int, int]] = []
    for sp in list(evidence_spans) + list(distractor_spans):
        s, e = int(sp[0]), int(sp[1])
        raw_special.append((s, e))
        forbidden.append((s - margin, e + margin))
    if query_span is not None:
        qs, qe = int(query_span[0]), int(query_span[1])
        forbidden.append((qs - margin, qe + margin))

    lo_bound = max(sink_guard, (int(first_diff_token_pos) + margin) if first_diff_token_pos is not None else sink_guard)
    hi_bound = (int(query_span[0]) - margin) if query_span is not None else (prompt_len - max(margin, 16))
    hi_bound = min(hi_bound, prompt_len - 2)

    # O(M log M) interval merge so dense 64K/128K prompts with 2,000+ distractor spans run in <1 ms
    clipped = sorted((max(lo_bound, a), min(hi_bound, b)) for a, b in forbidden if b > lo_bound and a < hi_bound)
    merged: list[tuple[int, int]] = []
    for a, b in clipped:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))

    # Build allowed intervals [cur, a) inside [lo_bound, hi_bound)
    allowed_intervals: list[tuple[int, int]] = []
    cur = lo_bound
    for a, b in merged:
        if a > cur:
            allowed_intervals.append((cur, a))
        cur = max(cur, b)
    if cur < hi_bound:
        allowed_intervals.append((cur, hi_bound))

    if not allowed_intervals:
        raise ValueError(
            f"No valid non-overlapping irrelevant position found in [{lo_bound}, {hi_bound}) "
            f"(prompt_len={prompt_len}, first_diff={first_diff_token_pos}, n_forbidden={len(forbidden)})"
        )

    target_mid = (lo_bound + hi_bound) // 2
    best_pos: int | None = None
    best_key: tuple[int, int] | None = None
    for a, b in allowed_intervals:
        cand = min(max(target_mid, a), b - 1)
        key = (abs(cand - target_mid), cand)
        if best_key is None or key < best_key:
            best_key = key
            best_pos = cand
    assert best_pos is not None
    chosen = int(best_pos)

    if raw_special:
        min_dist = min(
            0 if (s <= chosen < e) else min(abs(chosen - s), abs(chosen - (e - 1)))
            for s, e in raw_special
        )
    else:
        min_dist = prompt_len
    return int(chosen), int(min_dist)


def summarize_query_row_metrics(
    *,
    logits_total: torch.Tensor,
    logits_rot: torch.Tensor,
    logits_nope: torch.Tensor,
    gate_vals: torch.Tensor,
    pre_gate_norms: torch.Tensor,
    post_gate_norms: torch.Tensor,
    evidence_spans: list[list[int]],
    distractor_spans: list[list[int]],
) -> list[dict[str, Any]]:
    """Compute per-head mechanistic metrics for one query position (shape: H x K)."""
    H, K = logits_total.shape
    probs = torch.softmax(logits_total, dim=-1)
    log_probs = torch.log_softmax(logits_total, dim=-1)
    raw_entropy = -(probs * log_probs).sum(dim=-1)
    denom = max(math.log(max(K, 2)), 1e-8)
    norm_entropy = raw_entropy / denom

    ev_idx = _span_indices(evidence_spans, K)
    dist_idx = _span_indices(distractor_spans, K)
    sink_end = min(4, K)
    local_start = max(0, K - 256)

    ev_t = torch.tensor(ev_idx, device=logits_total.device, dtype=torch.long) if ev_idx else None
    dist_t = torch.tensor(dist_idx, device=logits_total.device, dtype=torch.long) if dist_idx else None

    per_head: list[dict[str, Any]] = []
    for h in range(H):
        p_h = probs[h]
        lt_h = logits_total[h]
        lr_h = logits_rot[h]
        ln_h = logits_nope[h]

        sink_mass = float(p_h[:sink_end].sum().item())
        local_mass = float(p_h[local_start:].sum().item())

        if ev_t is not None and len(ev_t) > 0:
            ev_mass = float(p_h[ev_t].sum().item())
            ev_logits = lt_h[ev_t]
            peak_ev_rel = int(ev_logits.argmax().item())
            peak_ev_pos = int(ev_t[peak_ev_rel].item())
            top_ev_logit = float(lt_h[peak_ev_pos].item())
            top_ev_rot = float(lr_h[peak_ev_pos].item())
            top_ev_nope = float(ln_h[peak_ev_pos].item())
            span_masses = []
            for s, e in evidence_spans:
                lo, hi = max(0, int(s)), min(K, int(e))
                span_masses.append(round(float(p_h[lo:hi].sum().item()), 6) if hi > lo else 0.0)
        else:
            ev_mass = 0.0
            top_ev_logit = None
            top_ev_rot = None
            top_ev_nope = None
            span_masses = []

        if dist_t is not None and len(dist_t) > 0:
            dist_mass = float(p_h[dist_t].sum().item())
            dist_logits = lt_h[dist_t]
            peak_d_rel = int(dist_logits.argmax().item())
            peak_d_pos = int(dist_t[peak_d_rel].item())
            top_dist_logit = float(lt_h[peak_d_pos].item())
            top_dist_rot = float(lr_h[peak_d_pos].item())
            top_dist_nope = float(ln_h[peak_d_pos].item())
        else:
            dist_mass = 0.0
            top_dist_logit = None
            top_dist_rot = None
            top_dist_nope = None

        margin_total = (
            round(top_ev_logit - top_dist_logit, 4)
            if (top_ev_logit is not None and top_dist_logit is not None)
            else None
        )
        margin_rot = (
            round(top_ev_rot - top_dist_rot, 4)
            if (top_ev_rot is not None and top_dist_rot is not None)
            else None
        )
        margin_nope = (
            round(top_ev_nope - top_dist_nope, 4)
            if (top_ev_nope is not None and top_dist_nope is not None)
            else None
        )

        per_head.append(
            {
                "head": h,
                "norm_entropy": round(float(norm_entropy[h].item()), 6),
                "evidence_mass": round(ev_mass, 6),
                "evidence_span_masses": span_masses,
                "distractor_mass": round(dist_mass, 6),
                "sink_mass": round(sink_mass, 6),
                "local_mass_256": round(local_mass, 6),
                "top_ev_logit": round(top_ev_logit, 4) if top_ev_logit is not None else None,
                "top_ev_rot": round(top_ev_rot, 4) if top_ev_rot is not None else None,
                "top_ev_nope": round(top_ev_nope, 4) if top_ev_nope is not None else None,
                "top_dist_logit": round(top_dist_logit, 4) if top_dist_logit is not None else None,
                "margin_total": margin_total,
                "margin_rot": margin_rot,
                "margin_nope": margin_nope,
                "gate_val": round(float(gate_vals[h].item()), 6),
                "pre_gate_norm": round(float(pre_gate_norms[h].item()), 4),
                "post_gate_norm": round(float(post_gate_norms[h].item()), 4),
            }
        )
    return per_head


@contextlib.contextmanager
def global_layer_probe_and_patch_context(
    model: Any,
    *,
    capture_positions: list[int] | None = None,
    evidence_spans: list[list[int]] | None = None,
    distractor_spans: list[list[int]] | None = None,
    capture_raw_head_outputs: bool = False,
    patch_spec: dict[str, Any] | None = None,
    expected_global_layers: tuple[int, ...] | None = GLOBAL_LAYERS,
):
    """
    Hook all global attention layers (LFM3-1.7B: `[2, 6, 10, 14, 18, 22]`) for:
      1. Zero-perturbation telemetry capture at selected absolute query positions `capture_positions`
         (exact rotated/NoPE QK decomposition, entropy, margins, gate values, pre/post norms).
      2. Optional surgical activation or gate patching (`patch_spec`):
         - `mode`: `"head_post_gate"` | `"head_pre_gate"` | `"gate_only"` | `"gate_force_one"`
         - `position`: absolute query token position to patch
         - `layer_heads`: dict[int, list[int]] mapping global layer_idx -> list of head indices
         - `source_tensors`: dict[(layer_idx, pos), dict["pre_gate"|"post_gate"|"gate", Tensor]]
    Fails loudly if any global layer hook fails to fire or if a requested patch position was never visited.
    """
    global_idxs = get_global_attention_layer_indices(model.config, expected_layers=expected_global_layers)
    capture_set = set(int(p) for p in (capture_positions or []))
    ev_spans = evidence_spans or []
    dist_spans = distractor_spans or []
    partial_rope = float(
        getattr(model.config, "rope_parameters", {}).get("full_attention", {}).get("partial_rotary_factor", 0.5)
    )

    state: dict[str, Any] = {
        "global_layers": global_idxs,
        "call_counts": {i: 0 for i in global_idxs},
        "patch_applied_count": 0,
        "telemetry": {},  # (layer_idx, abs_pos) -> list[per-head dict]
        "raw_head_outputs": {},  # (layer_idx, abs_pos) -> {"pre_gate": (H,D), "post_gate": (H,D), "gate": (H,)}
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

            # Determine absolute positions without popping kwargs forwarded to attention_interface
            q_len = int(query_states.shape[2])
            k_len = int(key_states.shape[2])
            cache_position = kwargs.get("cache_position")
            position_ids = kwargs.get("position_ids")
            if cache_position is not None and len(cache_position) == q_len:
                abs_positions = [int(x) for x in cache_position.tolist()]
            elif position_ids is not None and position_ids.shape[-1] == q_len:
                abs_positions = [int(x) for x in position_ids[0].tolist()]
            else:
                chunk_start = k_len - q_len
                abs_positions = list(range(chunk_start, k_len))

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
            gate = torch.sigmoid(attn_module.gate_proj(hidden_states)).unsqueeze(-1)  # (B, q_len, num_heads, 1)

            if capture_set:
                num_q_heads = int(query_states.shape[1])
                num_kv_heads = int(key_states.shape[1])
                n_rep = num_q_heads // num_kv_heads
                for q_local, abs_pos in enumerate(abs_positions):
                    if abs_pos not in capture_set:
                        continue
                    q_vec = query_states[0, :, q_local, :]  # (H, D)
                    k_causal = key_states[0, :, : abs_pos + 1, :]  # (KV_H, K, D)
                    lt, lr, ln = decompose_qk_logits(
                        q_vec, k_causal, attn_module.scaling, partial_rotary_factor=partial_rope
                    )
                    pre_h = attn_output[0, q_local].float()
                    g_h = gate[0, q_local, :, 0].float()
                    post_h = pre_h * g_h.unsqueeze(-1)
                    state["telemetry"][(layer_idx, abs_pos)] = summarize_query_row_metrics(
                        logits_total=lt,
                        logits_rot=lr,
                        logits_nope=ln,
                        gate_vals=g_h,
                        pre_gate_norms=torch.linalg.vector_norm(pre_h, dim=-1),
                        post_gate_norms=torch.linalg.vector_norm(post_h, dim=-1),
                        evidence_spans=ev_spans,
                        distractor_spans=dist_spans,
                    )
                    if capture_raw_head_outputs:
                        state["raw_head_outputs"][(layer_idx, abs_pos)] = {
                            "pre_gate": attn_output[0, q_local].detach().clone(),
                            "gate": gate[0, q_local, :, 0].detach().clone(),
                            "post_gate": (attn_output[0, q_local] * gate[0, q_local]).detach().clone(),
                        }

            gated_out = attn_output * gate
            if patch_spec is not None:
                p_pos = int(patch_spec["position"])
                heads_for_layer = patch_spec["layer_heads"].get(layer_idx, [])
                if heads_for_layer and p_pos in abs_positions:
                    q_local = abs_positions.index(p_pos)
                    mode = patch_spec["mode"]
                    h_idx = torch.tensor(heads_for_layer, device=gated_out.device, dtype=torch.long)
                    if mode == "head_post_gate":
                        src = patch_spec["source_tensors"][(layer_idx, p_pos)]["post_gate"].to(
                            device=gated_out.device, dtype=gated_out.dtype
                        )
                        gated_out = gated_out.clone()
                        gated_out[0, q_local, h_idx, :] = src[h_idx, :]
                    elif mode == "head_pre_gate":
                        src_pre = patch_spec["source_tensors"][(layer_idx, p_pos)]["pre_gate"].to(
                            device=attn_output.device, dtype=attn_output.dtype
                        )
                        gated_out = gated_out.clone()
                        gated_out[0, q_local, h_idx, :] = src_pre[h_idx, :] * gate[0, q_local, h_idx, :]
                    elif mode == "gate_only":
                        src_g = patch_spec["source_tensors"][(layer_idx, p_pos)]["gate"].to(
                            device=gate.device, dtype=gate.dtype
                        )
                        gated_out = gated_out.clone()
                        gated_out[0, q_local, h_idx, :] = attn_output[0, q_local, h_idx, :] * src_g[h_idx].unsqueeze(-1)
                    elif mode == "gate_force_one":
                        gated_out = gated_out.clone()
                        gated_out[0, q_local, h_idx, :] = attn_output[0, q_local, h_idx, :]
                    else:
                        raise ValueError(f"Unknown patch mode: {mode!r}")
                    state["patch_applied_count"] += 1

            attn_out_flat = gated_out.reshape(*input_shape, -1).contiguous()
            attn_out_flat = attn_module.o_proj(attn_out_flat)
            return attn_out_flat, attn_weights

        return _wrapped_forward

    for idx in global_idxs:
        mod = model.model.layers[idx].self_attn
        originals[idx] = mod.forward
        mod.forward = _make_wrapped(idx, mod)

    try:
        yield state
    finally:
        for idx, orig in originals.items():
            model.model.layers[idx].self_attn.forward = orig

    missing = [i for i, cnt in state["call_counts"].items() if cnt == 0]
    if missing:
        raise RuntimeError(f"Mechanistic hook did not fire on global layer(s): {missing}")
    if patch_spec is not None:
        expected_layers = sum(1 for hlist in patch_spec["layer_heads"].values() if hlist)
        if expected_layers > 0 and state["patch_applied_count"] != expected_layers:
            raise RuntimeError(
                f"Expected patch to apply on {expected_layers} global layer(s) at pos={patch_spec['position']}, "
                f"but applied {state['patch_applied_count']} times!"
            )


@torch.no_grad()
def chunked_prefill_with_cache(
    model: Any,
    input_ids: torch.Tensor,
    *,
    prefill_chunk_size: int = 4096,
) -> tuple[Any, torch.Tensor]:
    """Run exact chunked prefill and return (past_key_values, last_token_logits)."""
    seq_len = int(input_ids.shape[1])
    device = input_ids.device
    past_key_values = None
    logits = None
    pos = 0
    while pos < seq_len:
        end = min(pos + prefill_chunk_size, seq_len)
        chunk = input_ids[:, pos:end]
        pos_ids = torch.arange(pos, end, device=device, dtype=torch.long).unsqueeze(0)
        out = model(
            input_ids=chunk,
            position_ids=pos_ids,
            past_key_values=past_key_values,
            use_cache=True,
            logits_to_keep=1,
        )
        past_key_values = out.past_key_values
        logits = out.logits[:, -1, :]
        pos = end
    assert logits is not None
    return past_key_values, logits


@torch.no_grad()
def verify_hook_full_logit_parity(
    model: Any,
    input_ids: torch.Tensor,
    *,
    prefill_chunk_size: int = 4096,
    evidence_spans: list[list[int]] | None = None,
    distractor_spans: list[list[int]] | None = None,
    max_abs_tol: float = 1e-4,
    expected_global_layers: tuple[int, ...] | None = GLOBAL_LAYERS,
) -> dict[str, Any]:
    """
    Compare FULL vocabulary last-token logits between unhooked and hooked telemetry prefill.
    Raises RuntimeError if max absolute diff across the entire vocabulary exceeds `max_abs_tol`
    or if top-1 argmax differs.
    """
    q_pos = int(input_ids.shape[1]) - 1
    pkv_u, unhooked_logits = chunked_prefill_with_cache(
        model, input_ids, prefill_chunk_size=prefill_chunk_size
    )
    del pkv_u
    with global_layer_probe_and_patch_context(
        model,
        capture_positions=[q_pos],
        evidence_spans=evidence_spans,
        distractor_spans=distractor_spans,
        capture_raw_head_outputs=True,
        expected_global_layers=expected_global_layers,
    ):
        pkv_h, hooked_logits = chunked_prefill_with_cache(
            model, input_ids, prefill_chunk_size=prefill_chunk_size
        )
    del pkv_h

    diff = (unhooked_logits[0].float() - hooked_logits[0].float()).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    top1_u = int(unhooked_logits[0].argmax().item())
    top1_h = int(hooked_logits[0].argmax().item())
    top1_match = top1_u == top1_h

    report = {
        "vocab_size": int(unhooked_logits.shape[-1]),
        "full_vocab_max_abs_logit_diff": max_abs,
        "full_vocab_mean_abs_logit_diff": mean_abs,
        "top1_token_unhooked": top1_u,
        "top1_token_hooked": top1_h,
        "top1_match": top1_match,
        "tolerance": max_abs_tol,
        "passed": bool(max_abs <= max_abs_tol and top1_match),
    }
    if not report["passed"]:
        raise RuntimeError(f"Full-vocab hook parity failed: {report}")
    return report


def _score_token_sequences_from_cache(
    model: Any,
    past_kv: Any,
    last_logits: torch.Tensor,
    prompt_len: int,
    candidate_token_seqs: dict[str, list[int]],
    device: torch.device,
) -> dict[str, dict[str, Any]]:
    """
    Compute exact teacher-forced multi-token log-likelihoods for all `candidate_token_seqs`
    starting from `(past_kv, last_logits)` while preserving `past_kv` across candidates via
    deep-copy cloning of the hybrid cache (conv + SWA + global KV states).
    """
    first_logp = torch.log_softmax(last_logits[0].float(), dim=-1)
    multi_keys = [k for k, ids in candidate_token_seqs.items() if len(ids) > 1]
    last_multi_key = multi_keys[-1] if multi_keys else None

    ans_scores: dict[str, dict[str, Any]] = {}
    for label, ans_ids in candidate_token_seqs.items():
        if not ans_ids:
            raise ValueError(f"Empty token sequence for candidate: {label!r}")

        tok_logps = [float(first_logp[ans_ids[0]].item())]
        if len(ans_ids) > 1:
            # Clone hybrid cache for all but the final multi-token candidate so mutations never leak.
            cand_kv = past_kv if label == last_multi_key else copy.deepcopy(past_kv)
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
            if label != last_multi_key:
                del cand_kv
            del cont_out, cont_lp, cont_in, cont_pos

        sum_lp = float(sum(tok_logps))
        mean_lp = sum_lp / len(tok_logps)
        ans_scores[label] = {
            "token_ids": list(ans_ids),
            "num_tokens": len(ans_ids),
            "token_logps": [round(x, 6) for x in tok_logps],
            "first_token_logp": round(tok_logps[0], 6),
            "sum_logp": round(sum_lp, 6),
            "mean_logp": round(mean_lp, 6),
        }
    return ans_scores


def decompose_multihop_chain_scores(
    tokenizer: Any,
    chain_vars: list[str],
    chain_score_entry: dict[str, Any],
    *,
    separator: str = ", ",
) -> dict[str, Any]:
    """
    Attribute exact per-token teacher-forced log-probabilities of `separator.join(chain_vars)`
    into:
      - `full_set_sum_logp`: total log-likelihood of the complete variable list
      - `root_sum_logp`: log-likelihood of `chain_vars[0]` (anchor/root variable)
      - `downstream_hops_sum_logp`: log-likelihood of all subsequent hops `", V_1, ..., V_h"`
      - `per_hop_sum_logp`: list of exact conditional log-likelihoods `[hop_0, hop_1, ..., hop_h]`
    """
    if not chain_vars:
        raise ValueError("chain_vars must be non-empty")
    full_str = separator.join(chain_vars)
    token_ids: list[int] = chain_score_entry["token_ids"]
    token_logps: list[float] = chain_score_entry["token_logps"]
    n_toks = len(token_ids)

    # Find exact token boundaries for each cumulative prefix `V_0`, `V_0, V_1`, ...
    boundaries = [0]
    if getattr(tokenizer, "is_fast", False):
        enc = tokenizer(full_str, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc["offset_mapping"]
        char_cursor = 0
        for i, v in enumerate(chain_vars):
            seg = v if i == 0 else (separator + v)
            char_cursor += len(seg)
            # First token starting at or after char_cursor
            end_tok = n_toks
            for t_i, (a, _b) in enumerate(offsets):
                if a >= char_cursor:
                    end_tok = t_i
                    break
            boundaries.append(max(boundaries[-1], min(n_toks, end_tok)))
        boundaries[-1] = n_toks
    else:
        for i in range(len(chain_vars)):
            prefix = separator.join(chain_vars[: i + 1])
            end_tok = len(tokenizer.encode(prefix, add_special_tokens=False))
            boundaries.append(max(boundaries[-1], min(n_toks, end_tok)))
        boundaries[-1] = n_toks

    per_hop_lp: list[float] = []
    for i in range(len(chain_vars)):
        lo, hi = boundaries[i], boundaries[i + 1]
        per_hop_lp.append(round(float(sum(token_logps[lo:hi])), 6))

    root_lp = per_hop_lp[0]
    downstream_lp = round(float(sum(per_hop_lp[1:])), 6) if len(per_hop_lp) > 1 else 0.0
    return {
        "chain_string": full_str,
        "variables": list(chain_vars),
        "token_boundaries": boundaries,
        "full_set_sum_logp": round(float(chain_score_entry["sum_logp"]), 6),
        "root_sum_logp": root_lp,
        "downstream_hops_sum_logp": downstream_lp,
        "per_hop_sum_logp": per_hop_lp,
    }


@torch.no_grad()
def score_candidate_answer_logprob(
    model: Any,
    tokenizer: Any,
    rendered_prompt: str,
    candidate_answers: list[str],
    *,
    device: torch.device,
    prefill_chunk_size: int = 4096,
    capture_positions: list[int] | None = None,
    evidence_spans: list[list[int]] | None = None,
    distractor_spans: list[list[int]] | None = None,
    capture_raw_head_outputs: bool = False,
    patch_spec: dict[str, Any] | None = None,
    expected_global_layers: tuple[int, ...] | None = GLOBAL_LAYERS,
) -> dict[str, Any]:
    """
    Compute exact teacher-forced multi-token log-likelihood for EVERY candidate answer string
    given `rendered_prompt`, optionally capturing global-layer telemetry and/or applying a
    causal patch at a target prompt position (with patched downstream cache states preserved
    into all continuation tokens!).
    """
    prompt_ids = tokenizer(rendered_prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    prompt_len = int(prompt_ids.shape[1])

    with global_layer_probe_and_patch_context(
        model,
        capture_positions=capture_positions,
        evidence_spans=evidence_spans,
        distractor_spans=distractor_spans,
        capture_raw_head_outputs=capture_raw_head_outputs,
        patch_spec=patch_spec,
        expected_global_layers=expected_global_layers,
    ) as hook_state:
        past_kv, last_logits = chunked_prefill_with_cache(
            model, prompt_ids, prefill_chunk_size=prefill_chunk_size
        )

    cand_tok_seqs: dict[str, list[int]] = {}
    for ans in candidate_answers:
        ans_ids = [int(x) for x in tokenizer.encode(ans, add_special_tokens=False)]
        if not ans_ids:
            raise ValueError(f"Empty token encoding for candidate answer: {ans!r}")
        cand_tok_seqs[ans] = ans_ids

    ans_scores = _score_token_sequences_from_cache(
        model, past_kv, last_logits, prompt_len, cand_tok_seqs, device
    )
    del past_kv, last_logits
    return {
        "prompt_tokens": prompt_len,
        "answer_scores": ans_scores,
        "telemetry": hook_state["telemetry"],
        "raw_head_outputs": hook_state["raw_head_outputs"],
        "call_counts": hook_state["call_counts"],
        "patch_applied_count": hook_state["patch_applied_count"],
    }


def select_top_and_bottom_heads(
    telemetry: dict[tuple[int, int], list[dict[str, Any]]],
    query_pos: int,
    *,
    top_k: int = 8,
) -> tuple[dict[int, list[int]], dict[int, list[int]], list[dict[str, Any]]]:
    """
    Rank all global heads by `evidence_mass` at `query_pos` on a single item and return
    `(top_k_layer_heads, bottom_k_layer_heads, full_ranked_list)`.
    """
    ranked: list[dict[str, Any]] = []
    for (layer_idx, pos), hlist in telemetry.items():
        if pos != query_pos:
            continue
        for h in hlist:
            ranked.append({"layer": layer_idx, **h})
    ranked.sort(key=lambda x: x["evidence_mass"], reverse=True)

    top_map: dict[int, list[int]] = {}
    for row in ranked[:top_k]:
        top_map.setdefault(row["layer"], []).append(row["head"])

    bot_map: dict[int, list[int]] = {}
    for row in ranked[-top_k:]:
        bot_map.setdefault(row["layer"], []).append(row["head"])

    return top_map, bot_map, ranked


def select_frozen_heads_across_items(
    item_telemetries: list[tuple[dict[tuple[int, int], list[dict[str, Any]]], int]],
    *,
    top_k: int = 8,
) -> tuple[dict[int, list[int]], dict[int, list[int]], list[dict[str, Any]]]:
    """
    Aggregate mean `evidence_mass` per `(layer, head)` across a set of search-group items
    and return ONE frozen `(top_k_layer_heads, bottom_k_layer_heads, ranked_summary)` to test
    without re-selection on reserved fresh dev groups (todo.md §8).
    """
    if not item_telemetries:
        raise ValueError("item_telemetries must be non-empty for frozen head selection")

    sums: dict[tuple[int, int], float] = defaultdict(float)
    counts: dict[tuple[int, int], int] = defaultdict(int)
    for telemetry, q_pos in item_telemetries:
        for (layer_idx, pos), hlist in telemetry.items():
            if pos != q_pos:
                continue
            for h in hlist:
                key = (int(layer_idx), int(h["head"]))
                sums[key] += float(h["evidence_mass"])
                counts[key] += 1

    ranked = [
        {
            "layer": l_idx,
            "head": h_idx,
            "mean_evidence_mass": round(sums[(l_idx, h_idx)] / counts[(l_idx, h_idx)], 6),
            "n_items": counts[(l_idx, h_idx)],
        }
        for (l_idx, h_idx) in sorted(sums.keys())
    ]
    ranked.sort(key=lambda x: x["mean_evidence_mass"], reverse=True)

    top_map: dict[int, list[int]] = {}
    for row in ranked[:top_k]:
        top_map.setdefault(row["layer"], []).append(row["head"])

    bot_map: dict[int, list[int]] = {}
    for row in ranked[-top_k:]:
        bot_map.setdefault(row["layer"], []).append(row["head"])

    return top_map, bot_map, ranked
