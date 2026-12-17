"""
Retrieval v3 Phase 1 streaming mechanistic probe runner (todo_retrieval_followup.md line 54).

Adapts `src/lfm3_lc/mechanistic.py` for Phase 1 dense-UUID A/B positional contrasts:
  - Runs on the first 6 local 16K groups (`g000..g005`), variants A and B, BOTH arms (`baseline` and `scaled`).
  - Freezes historical Layer-14 heads `(15, 12, 9, 2, 5, 14)` BEFORE viewing results (verified valid in [0..15]).
  - Verifies full-vocabulary logit parity between instrumented probe hook and untouched model
    (BOTH `baseline` and `scaled` `c=0.10, L0=8192`) BEFORE recording any probe metrics!
  - Streams ONLY selected query rows (`last_question_pos` and `last_prompt_pos` / first answer prediction)
    across all 6 global layers (`2, 6, 10, 14, 18, 22`) — never materializes an O(L^2) attention matrix.
  - Strictly separates `bos_header` (`[0, first_row_start)`) from row 0 (`first_key`, `first_value`),
    `target_key`, `target_value`, `swap75_key`, `swap75_value`, and `strongest_competitor`.
  - Computes exact full `Q·K` margin (`target - competitor`) decomposed into RoPE (`margin_rot`) and
    NoPE (`margin_nope`) against the EXACT SAME competitor token (both strongest content competitor
    and first-row value/key).
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lfm3_lc.mechanistic import chunked_prefill_with_cache, decompose_qk_logits  # noqa: E402
from lfm3_lc.provenance import (  # noqa: E402
    checkpoint_manifest_hashes,
    execution_identity,
    sha256_json,
    write_new_json,
)
from lfm3_lc.retrieval_v3 import FROZEN_LAYER14_HEADS, load_phase1_dataset  # noqa: E402
from lfm3_lc.runner import (  # noqa: E402
    GLOBAL_LAYERS,
    Lfm3LocalRunner,
    causal_logit_scale,
    get_global_attention_layer_indices,
    global_logit_scale_intervention,
)

EXPECTED_FP = "877972c76376710f377f06b5"


def _span_idx(span: list[int], k_len: int) -> list[int]:
    lo = max(0, int(span[0]))
    hi = min(k_len, int(span[1]))
    return list(range(lo, hi)) if hi > lo else []


def summarize_phase1_query_row(
    *,
    logits_total: torch.Tensor,
    logits_rot: torch.Tensor,
    logits_nope: torch.Tensor,
    gate_vals: torch.Tensor,
    spans: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Compute per-head attention mass, rank, and exact RoPE/NoPE Q·K margins against the
    EXACT SAME competitor token across all named spans for one query position (H x K).
    """
    H, K = logits_total.shape
    probs = torch.softmax(logits_total, dim=-1)
    log_probs = torch.log_softmax(logits_total, dim=-1)
    norm_ent = -(probs * log_probs).sum(dim=-1) / max(math.log(max(K, 2)), 1e-8)

    named_spans = {
        "bos_header": _span_idx(spans["bos_header_span"], K),
        "first_key": _span_idx(spans["first_key_span"], K),
        "first_value": _span_idx(spans["first_value_span"], K),
        "target_key": _span_idx(spans["target_key_span"], K),
        "target_value": _span_idx(spans["target_value_span"], K),
        "swap75_key": _span_idx(spans["swap75_key_span"], K),
        "swap75_value": _span_idx(spans["swap75_value_span"], K),
    }
    first_content_start = int(spans["first_row_span"][0])
    query_start = int(spans["query_key_span"][0])
    # Content competitor pool = all key/value body tokens strictly after BOS/header and strictly before final query,
    # excluding the target row itself!
    tgt_row_lo, tgt_row_hi = int(spans["target_row_span"][0]), int(spans["target_row_span"][1])
    comp_mask = torch.zeros(K, dtype=torch.bool, device=logits_total.device)
    if first_content_start < min(query_start, K):
        comp_mask[first_content_start : min(query_start, K)] = True
    if tgt_row_lo < min(tgt_row_hi, K):
        comp_mask[tgt_row_lo : min(tgt_row_hi, K)] = False
    comp_indices = torch.nonzero(comp_mask, as_tuple=False).squeeze(-1)

    span_tensors = {
        name: torch.tensor(idxs, device=logits_total.device, dtype=torch.long) if idxs else None
        for name, idxs in named_spans.items()
    }
    tgt_all_idx = sorted(set(named_spans["target_key"] + named_spans["target_value"]))
    tgt_all_t = torch.tensor(tgt_all_idx, device=logits_total.device, dtype=torch.long) if tgt_all_idx else None

    per_head: list[dict[str, Any]] = []
    for h in range(H):
        p_h = probs[h]
        lt_h = logits_total[h]
        lr_h = logits_rot[h]
        ln_h = logits_nope[h]

        masses: dict[str, float] = {}
        peaks: dict[str, tuple[int, float, float, float] | None] = {}
        ranks_among_content: dict[str, int | None] = {}

        content_slice = lt_h[first_content_start : min(query_start, K)] if first_content_start < min(query_start, K) else lt_h[:0]

        for name, t_idx in span_tensors.items():
            if t_idx is not None and len(t_idx) > 0:
                masses[name] = round(float(p_h[t_idx].sum().item()), 6)
                rel = int(lt_h[t_idx].argmax().item())
                pos = int(t_idx[rel].item())
                pk = float(lt_h[pos].item())
                peaks[name] = (pos, pk, float(lr_h[pos].item()), float(ln_h[pos].item()))
                if name != "bos_header" and len(content_slice) > 0:
                    ranks_among_content[name] = int((content_slice > pk).sum().item()) + 1
                else:
                    ranks_among_content[name] = None
            else:
                masses[name] = 0.0
                peaks[name] = None
                ranks_among_content[name] = None

        # Strongest non-target content competitor (outside BOS/header and query)
        if len(comp_indices) > 0:
            c_rel = int(lt_h[comp_indices].argmax().item())
            c_pos = int(comp_indices[c_rel].item())
            comp_peak = (c_pos, float(lt_h[c_pos].item()), float(lr_h[c_pos].item()), float(ln_h[c_pos].item()))
            comp_mass_top1 = round(float(p_h[c_pos].item()), 6)
            # Identify if strongest competitor falls inside first_row or swap75_row
            f0, f1 = int(spans["first_row_span"][0]), int(spans["first_row_span"][1])
            s0, s1 = int(spans["swap75_row_span"][0]), int(spans["swap75_row_span"][1])
            if f0 <= c_pos < f1:
                comp_region = "first_row"
            elif s0 <= c_pos < s1:
                comp_region = "swap75_row"
            else:
                comp_region = "other_content_row"
        else:
            comp_peak = None
            comp_mass_top1 = 0.0
            comp_region = "none"

        # Combined target span peak (max over target_key U target_value)
        if tgt_all_t is not None and len(tgt_all_t) > 0:
            t_rel = int(lt_h[tgt_all_t].argmax().item())
            t_pos = int(tgt_all_t[t_rel].item())
            tgt_peak = (t_pos, float(lt_h[t_pos].item()), float(lr_h[t_pos].item()), float(ln_h[t_pos].item()))
        else:
            tgt_peak = None

        def _margin(a: tuple[int, float, float, float] | None, b: tuple[int, float, float, float] | None) -> dict[str, float] | None:
            if a is None or b is None:
                return None
            return {
                "total": round(a[1] - b[1], 4),
                "rot": round(a[2] - b[2], 4),
                "nope": round(a[3] - b[3], 4),
            }

        per_head.append(
            {
                "head": h,
                "norm_entropy": round(float(norm_ent[h].item()), 6),
                "gate_val": round(float(gate_vals[h].item()), 6),
                "masses": masses,
                "ranks_content_token": ranks_among_content,
                "strongest_competitor_pos": comp_peak[0] if comp_peak else None,
                "strongest_competitor_region": comp_region,
                "strongest_competitor_top1_mass": comp_mass_top1,
                "margin_target_vs_strongest_comp": _margin(tgt_peak, comp_peak),
                "margin_target_val_vs_strongest_comp": _margin(peaks["target_value"], comp_peak),
                "margin_target_val_vs_first_val": _margin(peaks["target_value"], peaks["first_value"]),
                "margin_target_key_vs_first_key": _margin(peaks["target_key"], peaks["first_key"]),
            }
        )
    return per_head


@contextlib.contextmanager
def phase1_streaming_probe_context(
    model: Any,
    *,
    capture_positions: list[int],
    spans: dict[str, Any],
    logit_scale_c: float = 0.0,
    logit_scale_l0: int = 8192,
):
    """
    Hook all 6 global attention layers for streaming selected-row probe capture,
    faithfully matching `global_logit_scale_intervention` when `logit_scale_c != 0.0`.
    """
    global_idxs = get_global_attention_layer_indices(model.config, expected_layers=GLOBAL_LAYERS)
    capture_set = {int(p) for p in capture_positions}
    partial_rope = float(
        getattr(model.config, "rope_parameters", {}).get("full_attention", {}).get("partial_rotary_factor", 0.5)
    )
    state: dict[str, Any] = {
        "global_layers": global_idxs,
        "call_counts": {i: 0 for i in global_idxs},
        "telemetry": {},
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
            pos_ids = kwargs.get("position_ids")
            if pos_ids is not None and pos_ids.shape[-1] == q_len:
                abs_positions = [int(x) for x in pos_ids[0].tolist()]
                vis = (pos_ids[:, -q_len:] + 1).to(query_states.device)
            else:
                chunk_start = k_len - q_len
                abs_positions = list(range(chunk_start, k_len))
                vis = torch.arange(chunk_start + 1, k_len + 1, device=query_states.device).unsqueeze(0).expand(query_states.shape[0], -1)

            if logit_scale_c != 0.0:
                s_t = causal_logit_scale(vis, c=logit_scale_c, l0=logit_scale_l0, max_scale=2.0).to(query_states.dtype)
                query_states = query_states * s_t[:, None, :, None]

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

            if capture_set:
                for q_local, abs_pos in enumerate(abs_positions):
                    if abs_pos not in capture_set:
                        continue
                    q_vec = query_states[0, :, q_local, :]
                    k_causal = key_states[0, :, : abs_pos + 1, :]
                    lt, lr, ln = decompose_qk_logits(
                        q_vec, k_causal, attn_module.scaling, partial_rotary_factor=partial_rope
                    )
                    g_h = gate[0, q_local, :, 0].float()
                    state["telemetry"][(layer_idx, abs_pos)] = summarize_phase1_query_row(
                        logits_total=lt,
                        logits_rot=lr,
                        logits_nope=ln,
                        gate_vals=g_h,
                        spans=spans,
                    )

            gated_out = (attn_output * gate).reshape(*input_shape, -1).contiguous()
            gated_out = attn_module.o_proj(gated_out)
            return gated_out, attn_weights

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
        raise RuntimeError(f"Phase 1 probe hook did not fire on global layers: {missing}")


@torch.no_grad()
def verify_probe_logit_parity(
    runner: Lfm3LocalRunner,
    rendered_prompt: str,
    spans: dict[str, Any],
    *,
    logit_scale_c: float,
    prefill_chunk: int = 4096,
    tol: float = 1e-4,
) -> dict[str, Any]:
    """Verify full-vocabulary logit parity between untouched runner and streaming probe hook."""
    enc = runner.tokenizer(rendered_prompt, return_tensors="pt", add_special_tokens=False)
    input_ids = enc["input_ids"].to(runner.device)

    ref_ctx = (
        global_logit_scale_intervention(runner.model, c=logit_scale_c, l0=8192, mode="scale")
        if logit_scale_c != 0.0
        else contextlib.nullcontext(None)
    )
    with ref_ctx:
        _, ref_logits = chunked_prefill_with_cache(runner.model, input_ids, prefill_chunk_size=prefill_chunk)
        ref_f = ref_logits[0].float().cpu()

    with phase1_streaming_probe_context(
        runner.model,
        capture_positions=[int(spans["last_question_pos"]), int(spans["last_prompt_pos"])],
        spans=spans,
        logit_scale_c=logit_scale_c,
        logit_scale_l0=8192,
    ):
        _, hook_logits = chunked_prefill_with_cache(runner.model, input_ids, prefill_chunk_size=prefill_chunk)
        hook_f = hook_logits[0].float().cpu()

    diff = (ref_f - hook_f).abs()
    max_diff = float(diff.max().item())
    mean_diff = float(diff.mean().item())
    top1_eq = int(ref_f.argmax().item()) == int(hook_f.argmax().item())
    top10_eq = ref_f.topk(10).indices.tolist() == hook_f.topk(10).indices.tolist()
    passed = (max_diff <= tol) and top1_eq
    return {
        "logit_scale_c": logit_scale_c,
        "max_abs_diff": max_diff,
        "mean_abs_diff": mean_diff,
        "top1_agree": top1_eq,
        "top10_agree": top10_eq,
        "tolerance": tol,
        "passed": passed,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Retrieval v3 Phase 1 streaming mechanistic probe runner.")
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, default=ROOT / "models/LFM3-1.7B")
    p.add_argument("--n-groups", type=int, default=6)
    p.add_argument("--variants", type=str, default="A,B")
    p.add_argument("--device", type=str, default="mps")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--prefill-chunk", type=int, default=4096)
    args = p.parse_args()

    ds_dir = args.dataset_dir if args.dataset_dir.is_absolute() else (ROOT / args.dataset_dir)
    out_dir = args.out_dir if args.out_dir.is_absolute() else (ROOT / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_p = out_dir / "probe_summary.json"
    records_p = out_dir / "probe_records.jsonl"
    if summary_p.exists() or records_p.exists():
        raise FileExistsError(f"Refusing to overwrite existing Phase 1 probe outputs in {out_dir}")

    ckpt = checkpoint_manifest_hashes(args.model_dir)
    if ckpt["checkpoint_fingerprint"] != EXPECTED_FP:
        raise ValueError(f"Unexpected checkpoint fingerprint: {ckpt['checkpoint_fingerprint']}")

    items, prompts, ds_meta = load_phase1_dataset(ds_dir)
    wanted_variants = {v.strip() for v in args.variants.split(",") if v.strip()}
    selected = [
        it for it in items if int(it["group_index"]) < int(args.n_groups) and it["variant"] in wanted_variants
    ]
    if not selected:
        raise ValueError("No probe items selected")

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    runner = Lfm3LocalRunner(
        args.model_dir,
        device=args.device,
        dtype=dtype_map[args.dtype],
        attn_implementation="sdpa",
    )
    n_heads = int(runner.model.config.num_attention_heads)
    if any(h < 0 or h >= n_heads for h in FROZEN_LAYER14_HEADS):
        raise ValueError(f"Frozen heads {FROZEN_LAYER14_HEADS} invalid for num_attention_heads={n_heads}")

    # Mandatory full-vocabulary logit parity verification BEFORE any probe recording!
    first_item = selected[0]
    first_rendered, _ = runner.render_prompt(prompts[first_item["item_id"]], enable_thinking=False)
    parity_base = verify_probe_logit_parity(
        runner, first_rendered, first_item["spans"], logit_scale_c=0.0, prefill_chunk=args.prefill_chunk
    )
    parity_scal = verify_probe_logit_parity(
        runner, first_rendered, first_item["spans"], logit_scale_c=0.10, prefill_chunk=args.prefill_chunk
    )
    print(f"[v3_probe] Parity baseline={parity_base} | scaled={parity_scal}", flush=True)
    if not (parity_base["passed"] and parity_scal["passed"]):
        raise RuntimeError(f"Probe logit parity failed! baseline={parity_base}, scaled={parity_scal}")

    exec_id = execution_identity(ROOT, entrypoint=Path(__file__), device=args.device)
    binding = {
        "schema_version": "retrieval_v3_phase1_probe_v1",
        "dataset_items_manifest_sha256": ds_meta["items_manifest_sha256"],
        "checkpoint_fingerprint": ckpt["checkpoint_fingerprint"],
        "frozen_layer14_heads": list(FROZEN_LAYER14_HEADS),
        "n_groups": args.n_groups,
        "variants": sorted(wanted_variants),
        "selected_item_ids": [it["item_id"] for it in selected],
        "device": args.device,
        "dtype": args.dtype,
        "prefill_chunk": args.prefill_chunk,
        "execution_identity": exec_id,
    }
    write_new_json(
        out_dir / "probe_manifest.json",
        {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "binding_sha256": sha256_json(binding),
            "binding": binding,
            "logit_parity": {"baseline": parity_base, "scaled": parity_scal},
        },
    )

    t0_all = time.perf_counter()
    total_passes = len(selected) * 2
    done = 0
    with records_p.open("w", encoding="utf-8") as out_fh:
        for it in selected:
            iid = it["item_id"]
            rendered, _ = runner.render_prompt(prompts[iid], enable_thinking=False)
            enc = runner.tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
            input_ids = enc["input_ids"].to(runner.device)
            q_pos = int(it["spans"]["last_question_pos"])
            ans_pos = int(it["spans"]["last_prompt_pos"])

            for arm in it["arm_order"]:
                c_val = 0.10 if arm == "scaled" else 0.0
                t0 = time.perf_counter()
                with phase1_streaming_probe_context(
                    runner.model,
                    capture_positions=[q_pos, ans_pos],
                    spans=it["spans"],
                    logit_scale_c=c_val,
                    logit_scale_l0=8192,
                ) as st:
                    _, last_logits = chunked_prefill_with_cache(
                        runner.model, input_ids, prefill_chunk_size=args.prefill_chunk
                    )
                    top1_id = int(last_logits[0].argmax().item())
                    top1_str = runner.tokenizer.decode([top1_id], skip_special_tokens=False)
                sec = time.perf_counter() - t0
                if args.device == "mps" and hasattr(torch, "mps"):
                    torch.mps.empty_cache()
                gc.collect()

                # Organize telemetry cleanly by position role -> global layer -> 16 heads
                by_role: dict[str, dict[str, Any]] = {}
                for role, pos in (("last_question_pos", q_pos), ("first_answer_pred_pos", ans_pos)):
                    by_role[role] = {
                        str(l_idx): st["telemetry"][(l_idx, pos)] for l_idx in GLOBAL_LAYERS
                    }

                rec = {
                    "item_id": iid,
                    "base_group_id": it["base_group_id"],
                    "group_index": int(it["group_index"]),
                    "variant": it["variant"],
                    "arm": arm,
                    "logit_scale_c": c_val,
                    "input_tokens": int(input_ids.shape[1]),
                    "last_question_pos": q_pos,
                    "first_answer_pred_pos": ans_pos,
                    "first_pred_top1_token_id": top1_id,
                    "first_pred_top1_token_str": top1_str,
                    "probe_seconds": round(sec, 3),
                    "telemetry_by_role": by_role,
                }
                out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_fh.flush()
                done += 1
                print(
                    f"[v3_probe {done:2d}/{total_passes}] {iid} ({arm:8s}) | in={rec['input_tokens']} "
                    f"sec={sec:5.1f}s top1={top1_str!r}",
                    flush=True,
                )

    summary = {
        "schema_version": "retrieval_v3_phase1_probe_summary_v1",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_passes": done,
        "total_seconds": round(time.perf_counter() - t0_all, 2),
        "frozen_layer14_heads": list(FROZEN_LAYER14_HEADS),
        "logit_parity": {"baseline": parity_base, "scaled": parity_scal},
        "records_path": str(records_p),
    }
    write_new_json(summary_p, summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
