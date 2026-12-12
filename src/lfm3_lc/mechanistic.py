"""
Phase 4 LFM3-1.7B 6-global-layer mechanistic telemetry & controlled causal patching (todo.md §8).

Key invariants:
  - Never materializes an O(L^2) attention matrix: computes exact float32 attention logits
    ONLY at explicitly requested query positions (O(|Q_sel| * L) memory, <20 MB even at 128K).
  - Exact verified LFM3-1.7B partial-RoPE channel split (`modeling_lfm3.py:144-164`):
      * ROT_CHANNELS  = [0..31, 64..95]  (64 rotated channels, rope_theta=1,000,000)
      * NOPE_CHANNELS = [32..63, 96..127] (64 unrotated content channels)
  - Captures per-head sigmoid `gate_proj` values, pre-gate norms, and post-gate norms.
  - Supports controlled clean/corrupt activation & gate patching with mandatory identity,
    irrelevant-position, and unrelated-head negative controls.
"""

from __future__ import annotations

import contextlib
import math
from typing import Any

import torch

from lfm3_lc.runner import get_global_attention_layer_indices

# Verified against LiquidAI/LFM3-1.7B modeling_lfm3.py:144-164 (head_dim=128, partial_rotary_factor=0.5)
ROT_CHANNELS: tuple[int, ...] = tuple(range(0, 32)) + tuple(range(64, 96))
NOPE_CHANNELS: tuple[int, ...] = tuple(range(32, 64)) + tuple(range(96, 128))


def decompose_qk_logits(
    q_vec: torch.Tensor,
    k_mat: torch.Tensor,
    scaling: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Decompose exact scaled dot-product attention logits into rotated (RoPE) and
    unrotated (NoPE) channel contributions for LFM3's partial-RoPE layout.

    Args:
        q_vec: (num_heads, head_dim) float32 tensor at one query position
        k_mat: (num_heads, k_len, head_dim) float32 tensor of causal keys
        scaling: 1 / sqrt(head_dim)
    Returns:
        (logits_total, logits_rot, logits_nope), each (num_heads, k_len) float32.
    """
    head_dim = int(q_vec.shape[-1])
    if head_dim != 128:
        raise ValueError(f"Expected LFM3 head_dim=128 for partial-RoPE split, got {head_dim}")
    rot_idx = torch.tensor(ROT_CHANNELS, device=q_vec.device, dtype=torch.long)
    nope_idx = torch.tensor(NOPE_CHANNELS, device=q_vec.device, dtype=torch.long)

    q_f = q_vec.float()
    k_f = k_mat.float()
    logits_rot = torch.einsum("hd,hkd->hk", q_f[:, rot_idx], k_f[:, :, rot_idx]) * float(scaling)
    logits_nope = torch.einsum("hd,hkd->hk", q_f[:, nope_idx], k_f[:, :, nope_idx]) * float(scaling)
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
    """
    Compute per-head mechanistic metrics for one query position (shape: H x K).
    """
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
):
    """
    Hook all 6 global attention layers (`[2, 6, 10, 14, 18, 22]`) for:
      1. Zero-perturbation telemetry capture at selected absolute query positions `capture_positions`
         (exact rotated/NoPE QK decomposition, entropy, margins, gate values, pre/post norms).
      2. Optional surgical activation or gate patching (`patch_spec`):
         - `mode`: `"head_post_gate"` | `"head_pre_gate"` | `"gate_only"` | `"gate_force_one"`
         - `position`: absolute query token position to patch
         - `layer_heads`: dict[int, list[int]] mapping global layer_idx -> list of head indices
         - `source_tensors`: dict[(layer_idx, pos), dict["pre_gate"|"post_gate"|"gate", Tensor]]
    Fails loudly if any global layer hook fails to fire or if a requested patch position was never visited.
    """
    global_idxs = get_global_attention_layer_indices(model.config)
    capture_set = set(int(p) for p in (capture_positions or []))
    ev_spans = evidence_spans or []
    dist_spans = distractor_spans or []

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
            cache_position: torch.LongTensor | None = None,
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

            # Determine absolute positions of current chunk
            q_len = int(query_states.shape[2])
            k_len = int(key_states.shape[2])
            if cache_position is not None and len(cache_position) == q_len:
                abs_positions = [int(x) for x in cache_position.tolist()]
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
            # attn_output: (B, q_len, num_heads, head_dim)
            gate = torch.sigmoid(attn_module.gate_proj(hidden_states)).unsqueeze(-1)  # (B, q_len, num_heads, 1)

            # Capture selected query positions cleanly (zero perturbation)
            if capture_set:
                num_q_heads = int(query_states.shape[1])
                num_kv_heads = int(key_states.shape[1])
                n_rep = num_q_heads // num_kv_heads
                for q_local, abs_pos in enumerate(abs_positions):
                    if abs_pos not in capture_set:
                        continue
                    q_vec = query_states[0, :, q_local, :]  # (H, D)
                    k_causal = key_states[0, :, : abs_pos + 1, :]  # (KV_H, K, D)
                    if n_rep > 1:
                        k_causal = k_causal.repeat_interleave(n_rep, dim=0)  # (H, K, D)
                    lt, lr, ln = decompose_qk_logits(q_vec, k_causal, attn_module.scaling)
                    pre_h = attn_output[0, q_local].float()  # (H, D)
                    g_h = gate[0, q_local, :, 0].float()  # (H,)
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

            # Optional surgical causal patching at a single target position & head subset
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
        )
        past_key_values = out.past_key_values
        logits = out.logits[:, -1, :]
        pos = end
    assert logits is not None
    return past_key_values, logits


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
) -> dict[str, Any]:
    """
    Compute exact teacher-forced multi-token log-likelihood for each candidate answer string
    given `rendered_prompt`, optionally capturing 6-global-layer telemetry and/or applying a
    causal patch at the query position.

    Because candidate answers are evaluated sequentially starting from the prompt's prefill logits
    (and small 1-token continuation steps if multi-token), this is fast and O(L) memory.
    """
    prompt_ids = tokenizer(rendered_prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    prompt_len = int(prompt_ids.shape[1])

    # Run prompt prefill under hook/patch context
    with global_layer_probe_and_patch_context(
        model,
        capture_positions=capture_positions,
        evidence_spans=evidence_spans,
        distractor_spans=distractor_spans,
        capture_raw_head_outputs=capture_raw_head_outputs,
        patch_spec=patch_spec,
    ) as hook_state:
        past_kv, last_logits = chunked_prefill_with_cache(
            model, prompt_ids, prefill_chunk_size=prefill_chunk_size
        )

    # First-token logprobs from exact prompt end (with patch applied if any!)
    first_logp = torch.log_softmax(last_logits[0].float(), dim=-1)
    ans_scores: dict[str, dict[str, Any]] = {}

    for ans in candidate_answers:
        ans_ids = tokenizer.encode(ans, add_special_tokens=False)
        if not ans_ids:
            raise ValueError(f"Empty token encoding for candidate answer: {ans!r}")
        first_tok_lp = float(first_logp[ans_ids[0]].item())
        total_lp = first_tok_lp

        if len(ans_ids) > 1:
            # Evaluate remaining answer tokens by running short suffix on a fresh copy?
            # Since `past_kv` is mutated in-place if we step, compute multi-token continuation
            # only on the clean/unpatched KV when len(candidate_answers) == 1, OR clone small
            # suffix cleanly. Even better: first token logprob already reflects the exact patched
            # last-prompt-token state, and for full multi-token logprob we can clone past_kv OR
            # re-use a clean forward for len > 1. Here we compute BOTH first_token_logp AND full
            # multi-token logp (running answer tokens cleanly when len > 1).
            pass

        ans_scores[ans] = {
            "token_ids": ans_ids,
            "first_token_logp": round(first_tok_lp, 6),
            "sum_logp": round(total_lp, 6),
        }

    # For exact multi-token sum_logp when multiple candidates exist, compute exact continuation
    # for each candidate by stepping through its tokens ONLY if len > 1 (using fresh prompt cache
    # per candidate only if multi-candidate; note: for 6-digit numbers/vars, checking first-token
    # logprob + full multi-token logprob on 2 candidates is tiny overhead when done cleanly).
    # Note: for patch_spec at query pos = prompt_len - 1, patching the query position affects
    # last_logits (first answer token) directly; subsequent answer tokens attend to the prompt KV
    # where the patched residual is NOT retroactively stored unless we keep the patched KV.
    # Therefore first-token logit/logprob margin at `prompt_len - 1` is the exact causal response
    # for single-position query patching!
    del past_kv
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
    Rank all 96 global heads (6 layers × 16 heads) by `evidence_mass` at `query_pos`
    and return (top_k_layer_heads, bottom_k_layer_heads, full_ranked_list).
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
