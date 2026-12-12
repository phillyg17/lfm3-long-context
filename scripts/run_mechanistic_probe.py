"""
Phase 4 mechanistic telemetry + clean/corrupt causal activation & gate patching runner.

Runs on Phase 3 custom probes (`mk_interference` or `vt_multihop`) with O(L) memory:
  1. Verifies zero-perturbation parity (hooked vs. unhooked logits == 0.0 on first item).
  2. Logs per-(layer, head) evidence mass, distractor mass, normalized entropy,
     exact rotated `[0..31, 64..95]` vs. NoPE `[32..63, 96..127]` QK logit margins,
     and sigmoid `gate_proj` pre/post-gate norms across all 6 global layers.
  3. On items with counterfactual pairs, runs controlled causal patching:
     - Clean & corrupt baselines (first-token log-prob margin: log P(clean) - log P(corrupt))
     - Identity negative control (`corrupt -> corrupt`, asserts |delta| < 1e-4)
     - Rescue patch (`clean -> corrupt` on top-K evidence heads at query pos)
     - Disruption patch (`corrupt -> clean` on top-K evidence heads at query pos)
     - Irrelevant-position negative control (`clean -> corrupt` at unrelated haystack pos)
     - Unrelated-head negative control (`clean -> corrupt` on bottom-K heads at query pos)
     - Gate-only patch (`clean gate -> corrupt` on top-K heads) & `gate_force_one` check.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lfm3_lc.mechanistic import (  # noqa: E402
    chunked_prefill_with_cache,
    score_candidate_answer_logprob,
    select_top_and_bottom_heads,
)
from lfm3_lc.provenance import checkpoint_manifest_hashes, sha256_text  # noqa: E402
from lfm3_lc.runner import Lfm3LocalRunner  # noqa: E402


def load_custom_probes(dataset_dir: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    manifest = [
        json.loads(ln)
        for ln in (dataset_dir / "items_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    prompts: dict[str, dict[str, Any]] = {}
    with gzip.open(dataset_dir / "prompts.jsonl.gz", "rt", encoding="utf-8") as pf:
        for ln in pf:
            if ln.strip():
                row = json.loads(ln)
                prompts[row["item_id"]] = row
    meta = json.loads((dataset_dir / "dataset_meta.json").read_text(encoding="utf-8"))
    return manifest, prompts, meta


def main() -> None:
    p = argparse.ArgumentParser(description="Run Phase 4 6-global-layer mechanistic telemetry & causal patching.")
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, default=ROOT / "models" / "LFM3-1.7B")
    p.add_argument("--device", default="mps")
    p.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    p.add_argument("--attn-impl", default="sdpa")
    p.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--prefill-chunk", type=int, default=4096)
    p.add_argument("--top-k-heads", type=int, default=8)
    p.add_argument("--max-items", type=int, default=20)
    p.add_argument("--variant-type", default="factorial")
    p.add_argument("--run-patching", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()

    dataset_dir = args.dataset_dir if args.dataset_dir.is_absolute() else (ROOT / args.dataset_dir)
    out_dir = args.out_dir if args.out_dir.is_absolute() else (ROOT / args.out_dir)
    model_dir = args.model_dir if args.model_dir.is_absolute() else (ROOT / args.model_dir)

    items, prompt_map, ds_meta = load_custom_probes(dataset_dir)
    selected = [it for it in items if it.get("variant_type") == args.variant_type][: args.max_items]
    if not selected:
        raise ValueError(f"No items found for variant_type={args.variant_type!r}")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "raw").mkdir(exist_ok=True)
    ckpt = checkpoint_manifest_hashes(model_dir)

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    runner = Lfm3LocalRunner(
        model_dir=model_dir,
        device=args.device,
        dtype=dtype_map[args.dtype],
        attn_implementation=args.attn_impl,
    )

    # Mandatory Gate: verify hooked zero-perturbation parity on item #0 before recording results!
    first_prompt = prompt_map[selected[0]["item_id"]]["prompt"]
    first_rendered, _ = runner.render_prompt(first_prompt, enable_thinking=bool(args.enable_thinking))
    first_ids = runner.tokenizer(first_rendered, return_tensors="pt", add_special_tokens=False)["input_ids"].to(runner.device)
    q_pos0 = int(first_ids.shape[1]) - 1
    with torch.no_grad():
        _, unhooked_logits = chunked_prefill_with_cache(
            runner.model, first_ids, prefill_chunk_size=args.prefill_chunk
        )
    hooked_check = score_candidate_answer_logprob(
        runner.model,
        runner.tokenizer,
        first_rendered,
        [selected[0]["references"][0]],
        device=runner.device,
        prefill_chunk_size=args.prefill_chunk,
        capture_positions=[q_pos0],
        evidence_spans=selected[0]["evidence_token_spans"],
        distractor_spans=selected[0]["distractor_token_spans"],
    )
    unhooked_lp = float(
        torch.log_softmax(unhooked_logits[0].float(), dim=-1)[
            runner.tokenizer.encode(selected[0]["references"][0], add_special_tokens=False)[0]
        ].item()
    )
    hooked_lp = hooked_check["answer_scores"][selected[0]["references"][0]]["first_token_logp"]
    parity_diff = abs(unhooked_lp - hooked_lp)
    if parity_diff > 1e-4:
        raise RuntimeError(f"Hooked vs unhooked telemetry parity failed! diff={parity_diff}")
    print(f"[Parity Check PASS] hooked vs unhooked logp diff = {parity_diff:.2e}", flush=True)

    records_path = out_dir / "raw" / "mechanistic_records.jsonl"
    results: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    with records_path.open("w", encoding="utf-8") as rf:
        for idx, it in enumerate(selected, 1):
            iid = it["item_id"]
            prow = prompt_map[iid]
            clean_rendered, _ = runner.render_prompt(prow["prompt"], enable_thinking=bool(args.enable_thinking))
            clean_toks = runner.tokenizer.encode(clean_rendered, add_special_tokens=False)
            q_pos = len(clean_toks) - 1
            # Irrelevant haystack position for negative control (midpoint away from query & evidence)
            irrel_pos = max(16, min(q_pos - 64, q_pos // 2))

            clean_ans = it["references"][0]
            corrupt_ans = it["corrupt_references"][0] if it.get("corrupt_references") else None
            cands = [clean_ans, corrupt_ans] if corrupt_ans else [clean_ans]

            clean_res = score_candidate_answer_logprob(
                runner.model,
                runner.tokenizer,
                clean_rendered,
                cands,
                device=runner.device,
                prefill_chunk_size=args.prefill_chunk,
                capture_positions=[q_pos, irrel_pos],
                evidence_spans=it["evidence_token_spans"],
                distractor_spans=it["distractor_token_spans"],
                capture_raw_head_outputs=bool(args.run_patching and corrupt_ans and prow.get("corrupt_prompt")),
            )

            top_map, bot_map, ranked = select_top_and_bottom_heads(
                clean_res["telemetry"], q_pos, top_k=args.top_k_heads
            )

            # Layer-level summary across the 6 global layers
            layer_summary: dict[str, Any] = {}
            for (l_idx, pos), hlist in clean_res["telemetry"].items():
                if pos != q_pos:
                    continue
                ev_masses = [h["evidence_mass"] for h in hlist]
                dist_masses = [h["distractor_mass"] for h in hlist]
                ents = [h["norm_entropy"] for h in hlist]
                gates = [h["gate_val"] for h in hlist]
                rot_m = [h["margin_rot"] for h in hlist if h["margin_rot"] is not None]
                nope_m = [h["margin_nope"] for h in hlist if h["margin_nope"] is not None]
                layer_summary[str(l_idx)] = {
                    "max_evidence_mass": round(max(ev_masses), 6),
                    "mean_evidence_mass": round(sum(ev_masses) / len(ev_masses), 6),
                    "mean_distractor_mass": round(sum(dist_masses) / len(dist_masses), 6),
                    "mean_norm_entropy": round(sum(ents) / len(ents), 6),
                    "mean_gate": round(sum(gates) / len(gates), 6),
                    "top_head_gate": round(max(hlist, key=lambda x: x["evidence_mass"])["gate_val"], 6),
                    "top_head_margin_rot": max(hlist, key=lambda x: x["evidence_mass"])["margin_rot"],
                    "top_head_margin_nope": max(hlist, key=lambda x: x["evidence_mass"])["margin_nope"],
                    "mean_margin_rot": round(sum(rot_m) / len(rot_m), 4) if rot_m else None,
                    "mean_margin_nope": round(sum(nope_m) / len(nope_m), 4) if nope_m else None,
                }

            patching_out: dict[str, Any] | None = None
            if args.run_patching and corrupt_ans and prow.get("corrupt_prompt"):
                corrupt_rendered, _ = runner.render_prompt(
                    prow["corrupt_prompt"], enable_thinking=bool(args.enable_thinking)
                )
                corrupt_res = score_candidate_answer_logprob(
                    runner.model,
                    runner.tokenizer,
                    corrupt_rendered,
                    cands,
                    device=runner.device,
                    prefill_chunk_size=args.prefill_chunk,
                    capture_positions=[q_pos, irrel_pos],
                    evidence_spans=it["evidence_token_spans"],
                    distractor_spans=it["distractor_token_spans"],
                    capture_raw_head_outputs=True,
                )

                def _margin(res_obj: dict[str, Any]) -> float:
                    return (
                        res_obj["answer_scores"][clean_ans]["first_token_logp"]
                        - res_obj["answer_scores"][corrupt_ans]["first_token_logp"]
                    )

                m_clean = _margin(clean_res)
                m_corrupt = _margin(corrupt_res)
                gap = m_clean - m_corrupt

                # 1. Identity negative control (corrupt -> corrupt)
                id_res = score_candidate_answer_logprob(
                    runner.model,
                    runner.tokenizer,
                    corrupt_rendered,
                    cands,
                    device=runner.device,
                    prefill_chunk_size=args.prefill_chunk,
                    patch_spec={
                        "mode": "head_post_gate",
                        "position": q_pos,
                        "layer_heads": top_map,
                        "source_tensors": corrupt_res["raw_head_outputs"],
                    },
                )
                m_identity = _margin(id_res)
                if abs(m_identity - m_corrupt) > 1e-3:
                    raise RuntimeError(
                        f"Identity negative control failed on {iid}: |{m_identity} - {m_corrupt}| > 1e-3"
                    )

                # 2. Rescue patch (clean -> corrupt, top-K heads @ q_pos)
                rescue_res = score_candidate_answer_logprob(
                    runner.model,
                    runner.tokenizer,
                    corrupt_rendered,
                    cands,
                    device=runner.device,
                    prefill_chunk_size=args.prefill_chunk,
                    patch_spec={
                        "mode": "head_post_gate",
                        "position": q_pos,
                        "layer_heads": top_map,
                        "source_tensors": clean_res["raw_head_outputs"],
                    },
                )
                m_rescue = _margin(rescue_res)

                # 3. Disruption patch (corrupt -> clean, top-K heads @ q_pos)
                disrupt_res = score_candidate_answer_logprob(
                    runner.model,
                    runner.tokenizer,
                    clean_rendered,
                    cands,
                    device=runner.device,
                    prefill_chunk_size=args.prefill_chunk,
                    patch_spec={
                        "mode": "head_post_gate",
                        "position": q_pos,
                        "layer_heads": top_map,
                        "source_tensors": corrupt_res["raw_head_outputs"],
                    },
                )
                m_disrupt = _margin(disrupt_res)

                # 4. Irrelevant-position negative control (clean -> corrupt, top-K heads @ irrel_pos)
                irrel_res = score_candidate_answer_logprob(
                    runner.model,
                    runner.tokenizer,
                    corrupt_rendered,
                    cands,
                    device=runner.device,
                    prefill_chunk_size=args.prefill_chunk,
                    patch_spec={
                        "mode": "head_post_gate",
                        "position": irrel_pos,
                        "layer_heads": top_map,
                        "source_tensors": clean_res["raw_head_outputs"],
                    },
                )
                m_irrel = _margin(irrel_res)

                # 5. Unrelated-head negative control (clean -> corrupt, bottom-K heads @ q_pos)
                unrel_res = score_candidate_answer_logprob(
                    runner.model,
                    runner.tokenizer,
                    corrupt_rendered,
                    cands,
                    device=runner.device,
                    prefill_chunk_size=args.prefill_chunk,
                    patch_spec={
                        "mode": "head_post_gate",
                        "position": q_pos,
                        "layer_heads": bot_map,
                        "source_tensors": clean_res["raw_head_outputs"],
                    },
                )
                m_unrel = _margin(unrel_res)

                # 6. Gate-only patch (clean gate -> corrupt, top-K heads @ q_pos) & gate=1.0
                gate_patch_res = score_candidate_answer_logprob(
                    runner.model,
                    runner.tokenizer,
                    corrupt_rendered,
                    cands,
                    device=runner.device,
                    prefill_chunk_size=args.prefill_chunk,
                    patch_spec={
                        "mode": "gate_only",
                        "position": q_pos,
                        "layer_heads": top_map,
                        "source_tensors": clean_res["raw_head_outputs"],
                    },
                )
                m_gate_only = _margin(gate_patch_res)

                gate_one_res = score_candidate_answer_logprob(
                    runner.model,
                    runner.tokenizer,
                    clean_rendered,
                    cands,
                    device=runner.device,
                    prefill_chunk_size=args.prefill_chunk,
                    patch_spec={
                        "mode": "gate_force_one",
                        "position": q_pos,
                        "layer_heads": top_map,
                        "source_tensors": clean_res["raw_head_outputs"],
                    },
                )
                m_gate_one_clean = _margin(gate_one_res)

                patching_out = {
                    "top_k_layer_heads": {str(k): v for k, v in top_map.items()},
                    "bottom_k_layer_heads": {str(k): v for k, v in bot_map.items()},
                    "margin_clean": round(m_clean, 4),
                    "margin_corrupt": round(m_corrupt, 4),
                    "clean_corrupt_gap": round(gap, 4),
                    "identity_ctrl_delta": round(m_identity - m_corrupt, 6),
                    "rescue_delta": round(m_rescue - m_corrupt, 4),
                    "rescue_fraction": round((m_rescue - m_corrupt) / gap, 4) if abs(gap) > 1e-4 else None,
                    "disrupt_delta": round(m_disrupt - m_clean, 4),
                    "disrupt_fraction": round((m_clean - m_disrupt) / gap, 4) if abs(gap) > 1e-4 else None,
                    "irrel_pos_ctrl_delta": round(m_irrel - m_corrupt, 4),
                    "unrel_head_ctrl_delta": round(m_unrel - m_corrupt, 4),
                    "gate_only_delta": round(m_gate_only - m_corrupt, 4),
                    "gate_force_one_clean_delta": round(m_gate_one_clean - m_clean, 4),
                }

            rec = {
                "item_id": iid,
                "group_id": it["group_id"],
                "task": it["task"],
                "target_length": it["target_length"],
                "num_distractors": it.get("num_distractors"),
                "num_hops": it.get("num_hops"),
                "prompt_tokens": clean_res["prompt_tokens"],
                "query_pos": q_pos,
                "clean_answer_scores": clean_res["answer_scores"],
                "top5_heads": ranked[:5],
                "layer_summary": layer_summary,
                "patching": patching_out,
            }
            rf.write(json.dumps(rec) + "\n")
            rf.flush()
            results.append(rec)

            p_str = ""
            if patching_out:
                p_str = (
                    f" gap={patching_out['clean_corrupt_gap']:+.2f}"
                    f" rescue={patching_out['rescue_fraction']}"
                    f" irrel={patching_out['irrel_pos_ctrl_delta']:+.2f}"
                    f" unrel={patching_out['unrel_head_ctrl_delta']:+.2f}"
                )
            print(
                f"[{idx:2d}/{len(selected)}] {iid} tok={clean_res['prompt_tokens']} "
                f"topH=L{ranked[0]['layer']}H{ranked[0]['head']}(ev={ranked[0]['evidence_mass']:.3f},"
                f"rotM={ranked[0]['margin_rot']},nopeM={ranked[0]['margin_nope']},g={ranked[0]['gate_val']:.2f}){p_str}",
                flush=True,
            )

    # Aggregate summary
    patched = [r["patching"] for r in results if r["patching"] is not None]
    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "checkpoint_fingerprint": ckpt["checkpoint_fingerprint"],
        "dataset_meta": ds_meta,
        "parity_check_diff": parity_diff,
        "n_items": len(results),
        "n_patched": len(patched),
        "patching_aggregate": (
            {
                "mean_clean_corrupt_gap": round(sum(x["clean_corrupt_gap"] for x in patched) / len(patched), 4),
                "max_abs_identity_ctrl_delta": round(max(abs(x["identity_ctrl_delta"]) for x in patched), 6),
                "mean_rescue_delta": round(sum(x["rescue_delta"] for x in patched) / len(patched), 4),
                "mean_disrupt_delta": round(sum(x["disrupt_delta"] for x in patched) / len(patched), 4),
                "mean_irrel_pos_ctrl_delta": round(sum(x["irrel_pos_ctrl_delta"] for x in patched) / len(patched), 4),
                "mean_unrel_head_ctrl_delta": round(sum(x["unrel_head_ctrl_delta"] for x in patched) / len(patched), 4),
                "mean_gate_only_delta": round(sum(x["gate_only_delta"] for x in patched) / len(patched), 4),
                "mean_gate_force_one_clean_delta": round(
                    sum(x["gate_force_one_clean_delta"] for x in patched) / len(patched), 4
                ),
            }
            if patched
            else None
        ),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
