"""
Phase 4 mechanistic telemetry + clean/corrupt causal activation & gate patching runner.

Hardened invariants (todo.md §8 & §11):
  1. Immutable output directory: refuses to overwrite existing run manifests, records, or summaries.
  2. Strict SHA256 validation of loaded custom-probe datasets (`load_custom_probe_dataset`).
  3. Complete `run_manifest.json` with git SHA/dirty state, command, hardware/dtype/attn, patch &
     head-selection settings, checkpoint hashes, dataset hashes, and exact binding hash.
  4. Full-vocabulary hooked vs. unhooked logit parity verification (not single-token logp).
  5. Exact teacher-forced multi-token answer likelihood (`sum_logp` over all answer tokens with
     preserved patched caches), plus separate `first_token_logp` transparency.
  6. True multi-hop endpoint for `vt_multihop`: scores the COMPLETE requested variable list
     `", ".join(references)` with separate root (`references[0]`) and downstream-hop
     (`references[1:]`) likelihoods and patching margins.
  7. Non-overlapping, post-divergence irrelevant-position negative control (`select_irrelevant_position`),
     verifying clean vs. corrupt source L2 divergence > 0 so tautological identity controls cannot occur.
  8. Frozen head selection across semantic groups (`frozen_from_search_groups` default, or
     `load_frozen` via `--frozen-heads-json`); in-sample `per_item_diagnostic` requires explicit opt-in.
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lfm3_lc.custom_probes import load_custom_probe_dataset  # noqa: E402
from lfm3_lc.mechanistic import (  # noqa: E402
    decompose_multihop_chain_scores,
    score_candidate_answer_logprob,
    select_frozen_heads_across_items,
    select_irrelevant_position,
    select_top_and_bottom_heads,
    verify_hook_full_logit_parity,
)
from lfm3_lc.provenance import (  # noqa: E402
    checkpoint_manifest_hashes,
    execution_identity,
    validate_frozen_head_groups,
    sha256_file,
    sha256_json,
    sha256_text,
)
from lfm3_lc.runner import Lfm3LocalRunner  # noqa: E402


def git_status_info() -> dict[str, Any]:
    try:
        sha = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain"], text=True).strip())
        return {"git_head_sha": sha, "git_dirty": dirty}
    except Exception:  # noqa: BLE001
        return {"git_head_sha": "unknown", "git_dirty": None}


def _build_candidates_for_item(item: dict[str, Any]) -> tuple[str, str | None, list[str], bool]:
    """
    Build exact target strings to score via teacher-forced multi-token likelihood.
    Returns `(clean_ans, corrupt_ans, candidates, is_multihop)`.
    Safely handles `expect_missing=True` (empty `references`) without crashing.
    """
    if item.get("expect_missing") or not item.get("references"):
        clean_ans = "NOT_FOUND"
        forb = item.get("forbidden_values") or []
        alt = str(forb[0]) if forb else None
        cands = [clean_ans, alt] if (alt and alt != clean_ans) else [clean_ans]
        return clean_ans, None, cands, False

    refs = [str(r) for r in item["references"]]
    corrupt_refs = [str(r) for r in item["corrupt_references"]] if item.get("corrupt_references") else None
    is_multihop = len(refs) > 1

    clean_ans = ", ".join(refs) if is_multihop else refs[0]
    corrupt_ans = (
        (", ".join(corrupt_refs) if (is_multihop and corrupt_refs) else corrupt_refs[0])
        if corrupt_refs
        else None
    )
    cands = [clean_ans, corrupt_ans] if corrupt_ans else [clean_ans]
    return clean_ans, corrupt_ans, cands, is_multihop


def _summarize_layers(telemetry: dict[tuple[int, int], list[dict[str, Any]]], q_pos: int) -> dict[str, Any]:
    layer_summary: dict[str, Any] = {}
    for (l_idx, pos), hlist in telemetry.items():
        if pos != q_pos:
            continue
        ev_masses = [h["evidence_mass"] for h in hlist]
        dist_masses = [h["distractor_mass"] for h in hlist]
        ents = [h["norm_entropy"] for h in hlist]
        gates = [h["gate_val"] for h in hlist]
        rot_m = [h["margin_rot"] for h in hlist if h["margin_rot"] is not None]
        nope_m = [h["margin_nope"] for h in hlist if h["margin_nope"] is not None]
        top_h = max(hlist, key=lambda x: x["evidence_mass"])
        layer_summary[str(l_idx)] = {
            "max_evidence_mass": round(max(ev_masses), 6),
            "mean_evidence_mass": round(sum(ev_masses) / len(ev_masses), 6),
            "mean_distractor_mass": round(sum(dist_masses) / len(dist_masses), 6),
            "mean_norm_entropy": round(sum(ents) / len(ents), 6),
            "mean_gate": round(sum(gates) / len(gates), 6),
            "top_head_gate": round(top_h["gate_val"], 6),
            "top_head_margin_rot": top_h["margin_rot"],
            "top_head_margin_nope": top_h["margin_nope"],
            "mean_margin_rot": round(sum(rot_m) / len(rot_m), 4) if rot_m else None,
            "mean_margin_nope": round(sum(nope_m) / len(nope_m), 4) if nope_m else None,
        }
    return layer_summary


def _head_source_l2_diff(
    clean_raw: dict[tuple[int, int], dict[str, torch.Tensor]],
    corrupt_raw: dict[tuple[int, int], dict[str, torch.Tensor]],
    pos: int,
    layer_heads: dict[int, list[int]],
) -> float:
    """Measure L2 difference between clean and corrupt post-gate head outputs at `pos`."""
    sq_sum = 0.0
    for l_idx, heads in layer_heads.items():
        if not heads:
            continue
        c_t = clean_raw[(l_idx, pos)]["post_gate"][heads].float()
        x_t = corrupt_raw[(l_idx, pos)]["post_gate"][heads].float()
        sq_sum += float(((c_t - x_t) ** 2).sum().item())
    return float(sq_sum ** 0.5)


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
    p.add_argument("--max-items", type=int, default=60)
    p.add_argument("--lengths", type=int, nargs="+", default=None, help="Optional target_length filter")
    p.add_argument(
        "--variant-type",
        choices=["factorial", "short_evidence_control", "missing_evidence_control", "all"],
        default="factorial",
    )
    p.add_argument(
        "--selection-mode",
        choices=["frozen_from_search_groups", "load_frozen", "per_item_diagnostic"],
        default="frozen_from_search_groups",
        help=(
            "frozen_from_search_groups (default): select frozen heads on first half of semantic groups and "
            "evaluate patching on reserved fresh groups; load_frozen: load from --frozen-heads-json; "
            "per_item_diagnostic: in-sample per-item head selection (smoke/plumbing only)."
        ),
    )
    p.add_argument("--num-search-groups", type=int, default=None)
    p.add_argument("--frozen-heads-json", type=Path, default=None)
    p.add_argument("--run-patching", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()

    dataset_dir = args.dataset_dir if args.dataset_dir.is_absolute() else (ROOT / args.dataset_dir)
    out_dir = args.out_dir if args.out_dir.is_absolute() else (ROOT / args.out_dir)
    model_dir = args.model_dir if args.model_dir.is_absolute() else (ROOT / args.model_dir)

    # Immutable run protection (todo.md §3 & §11)
    manifest_path = out_dir / "run_manifest.json"
    summary_path = out_dir / "summary.json"
    records_path = out_dir / "raw" / "mechanistic_records.jsonl"
    for p_check in (manifest_path, summary_path, records_path):
        if p_check.exists():
            raise FileExistsError(
                f"Refusing to overwrite immutable mechanistic run artifact: {p_check}. Use a new --out-dir version."
            )

    items, prompt_map, ds_meta = load_custom_probe_dataset(dataset_dir)
    if args.variant_type == "all":
        filtered = list(items)
    else:
        filtered = [it for it in items if it.get("variant_type") == args.variant_type]
    if args.lengths is not None:
        len_set = set(int(x) for x in args.lengths)
        filtered = [it for it in filtered if int(it.get("target_length", -1)) in len_set]
    selected = filtered[: args.max_items]
    if not selected:
        raise ValueError(f"No items found for variant_type={args.variant_type!r}, lengths={args.lengths!r}")

    # Determine semantic-group partition for leakage-free frozen head selection
    unique_groups = list(dict.fromkeys(it["group_id"] for it in selected))
    frozen_top_map: dict[int, list[int]] | None = None
    frozen_bot_map: dict[int, list[int]] | None = None
    frozen_heads_sha: str | None = None

    if args.selection_mode == "load_frozen":
        if args.frozen_heads_json is None:
            raise ValueError("--frozen-heads-json is required when --selection-mode=load_frozen")
        fh_path = args.frozen_heads_json if args.frozen_heads_json.is_absolute() else (ROOT / args.frozen_heads_json)
        fh_data = json.loads(fh_path.read_text(encoding="utf-8"))
        frozen_top_map = {int(k): [int(h) for h in v] for k, v in fh_data["top_k_layer_heads"].items()}
        frozen_bot_map = {int(k): [int(h) for h in v] for k, v in fh_data["bottom_k_layer_heads"].items()}
        frozen_heads_sha = sha256_file(fh_path)
        eval_groups = list(unique_groups)
        search_groups = validate_frozen_head_groups(fh_data, eval_groups)
        leakage_free = True
    elif args.selection_mode == "frozen_from_search_groups":
        if len(unique_groups) < 2 and args.run_patching:
            raise ValueError(
                f"frozen_from_search_groups requires >=2 semantic groups (found {len(unique_groups)}: {unique_groups}). "
                "Provide >=2 groups, pass --frozen-heads-json with --selection-mode load_frozen, or explicitly opt into "
                "--selection-mode per_item_diagnostic for a 1-group plumbing smoke."
            )
        n_search = args.num_search_groups if args.num_search_groups is not None else max(1, len(unique_groups) // 2)
        if n_search <= 0 or n_search >= len(unique_groups):
            raise ValueError(f"Invalid --num-search-groups={n_search} for {len(unique_groups)} total groups")
        search_groups = unique_groups[:n_search]
        eval_groups = unique_groups[n_search:]
        leakage_free = True
    else:
        search_groups = []
        eval_groups = list(unique_groups)
        leakage_free = False

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "raw").mkdir(exist_ok=True)
    ckpt = checkpoint_manifest_hashes(model_dir)
    git_info = git_status_info()

    binding = {
        "execution_identity": execution_identity(ROOT, Path(__file__).resolve(), args.device),
        "schema_version": "mechanistic_probe_v2",
        "checkpoint_fingerprint": ckpt["checkpoint_fingerprint"],
        "dataset_items_manifest_sha256": ds_meta["items_manifest_sha256"],
        "dataset_prompts_gz_sha256": ds_meta["prompts_gz_sha256"],
        "selected_items_sha256": sha256_text("\n".join(it["item_id"] for it in selected)),
        "variant_type": args.variant_type,
        "enable_thinking": bool(args.enable_thinking),
        "dtype": args.dtype,
        "attn_implementation": args.attn_impl,
        "prefill_chunk_size": int(args.prefill_chunk),
        "top_k_heads": int(args.top_k_heads),
        "run_patching": bool(args.run_patching),
        "selection_mode": args.selection_mode,
        "search_groups": search_groups,
        "eval_groups": eval_groups,
        "frozen_heads_sha256": frozen_heads_sha,
    }
    binding_hash = sha256_json(binding)

    run_manifest = {
        "schema_version": "mechanistic_probe_v2",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        **git_info,
        "command": " ".join(sys.argv),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "device": args.device,
        "dtype": args.dtype,
        "attn_implementation": args.attn_impl,
        "checkpoint": ckpt,
        "dataset_meta": ds_meta,
        "selected_item_count": len(selected),
        "selected_item_ids": [it["item_id"] for it in selected],
        "head_selection": {
            "selection_mode": args.selection_mode,
            "head_selection_leakage_free": leakage_free,
            "search_groups": search_groups,
            "eval_groups": eval_groups,
            "top_k_heads": int(args.top_k_heads),
            "frozen_heads_json": str(args.frozen_heads_json) if args.frozen_heads_json else None,
            "frozen_heads_sha256": frozen_heads_sha,
        },
        "binding": binding,
        "binding_sha256": binding_hash,
    }
    manifest_path.write_text(json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8")

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    runner = Lfm3LocalRunner(
        model_dir=model_dir,
        device=args.device,
        dtype=dtype_map[args.dtype],
        attn_implementation=args.attn_impl,
    )

    # Mandatory Gate: verify FULL-VOCAB hooked vs. unhooked logit parity on item #0!
    first_prompt = prompt_map[selected[0]["item_id"]]["prompt"]
    first_rendered, _ = runner.render_prompt(first_prompt, enable_thinking=bool(args.enable_thinking))
    first_ids = runner.tokenizer(first_rendered, return_tensors="pt", add_special_tokens=False)["input_ids"].to(runner.device)
    parity_report = verify_hook_full_logit_parity(
        runner.model,
        first_ids,
        prefill_chunk_size=args.prefill_chunk,
        evidence_spans=selected[0]["evidence_token_spans"],
        distractor_spans=selected[0]["distractor_token_spans"],
        max_abs_tol=1e-4,
    )
    print(
        f"[Full-Vocab Parity PASS] vocab={parity_report['vocab_size']} "
        f"max_abs={parity_report['full_vocab_max_abs_logit_diff']:.2e} "
        f"mean_abs={parity_report['full_vocab_mean_abs_logit_diff']:.2e} "
        f"top1_match={parity_report['top1_match']}",
        flush=True,
    )

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    search_group_set = set(search_groups)
    search_telemetries: list[tuple[dict[tuple[int, int], list[dict[str, Any]]], int]] = []

    # Order execution: search-group items first (to freeze head selection), then eval-group items!
    ordered_items = [it for it in selected if it["group_id"] in search_group_set] + [
        it for it in selected if it["group_id"] not in search_group_set
    ]

    with records_path.open("w", encoding="utf-8") as rf:
        for idx, it in enumerate(ordered_items, 1):
            iid = it["item_id"]
            is_search_item = it["group_id"] in search_group_set

            # Freeze heads immediately once all search-group items finish
            if (
                args.selection_mode == "frozen_from_search_groups"
                and not is_search_item
                and frozen_top_map is None
            ):
                frozen_top_map, frozen_bot_map, frozen_ranked = select_frozen_heads_across_items(
                    search_telemetries, top_k=args.top_k_heads
                )
                frozen_payload = {
                    "created_at_utc": datetime.now(timezone.utc).isoformat(),
                    "search_groups": search_groups,
                    "n_search_items": len(search_telemetries),
                    "top_k_heads": int(args.top_k_heads),
                    "top_k_layer_heads": {str(k): v for k, v in frozen_top_map.items()},
                    "bottom_k_layer_heads": {str(k): v for k, v in frozen_bot_map.items()},
                    "top10_ranked": frozen_ranked[:10],
                }
                (out_dir / "frozen_head_selection.json").write_text(
                    json.dumps(frozen_payload, indent=2) + "\n", encoding="utf-8"
                )
                print(
                    f"[Frozen Heads Locked from {len(search_groups)} search group(s)] "
                    f"top_k={frozen_payload['top_k_layer_heads']}",
                    flush=True,
                )

            prow = prompt_map[iid]
            clean_rendered, _ = runner.render_prompt(prow["prompt"], enable_thinking=bool(args.enable_thinking))
            clean_toks = runner.tokenizer.encode(clean_rendered, add_special_tokens=False)
            prompt_len = len(clean_toks)
            q_pos = prompt_len - 1

            clean_ans, corrupt_ans, cands, is_multihop = _build_candidates_for_item(it)
            has_counterfactual = bool(corrupt_ans and prow.get("corrupt_prompt"))
            should_patch = bool(args.run_patching and has_counterfactual and not is_search_item)

            irrel_pos: int | None = None
            irrel_min_dist: int | None = None
            capture_positions = [q_pos]
            if should_patch:
                irrel_pos, irrel_min_dist = select_irrelevant_position(
                    prompt_len,
                    evidence_spans=it["evidence_token_spans"],
                    distractor_spans=it["distractor_token_spans"],
                    query_span=it.get("query_token_span"),
                    first_diff_token_pos=it.get("first_diff_token_pos"),
                    margin=16,
                )
                capture_positions.append(irrel_pos)

            clean_res = score_candidate_answer_logprob(
                runner.model,
                runner.tokenizer,
                clean_rendered,
                cands,
                device=runner.device,
                prefill_chunk_size=args.prefill_chunk,
                capture_positions=capture_positions,
                evidence_spans=it["evidence_token_spans"],
                distractor_spans=it["distractor_token_spans"],
                capture_raw_head_outputs=should_patch,
            )

            if is_search_item:
                search_telemetries.append((clean_res["telemetry"], q_pos))

            item_top_map, item_bot_map, ranked = select_top_and_bottom_heads(
                clean_res["telemetry"], q_pos, top_k=args.top_k_heads
            )
            layer_summary = _summarize_layers(clean_res["telemetry"], q_pos)

            # Separate root vs downstream-hop breakdown for multi-hop items
            multihop_clean_decomp = (
                decompose_multihop_chain_scores(
                    runner.tokenizer, it["references"], clean_res["answer_scores"][clean_ans]
                )
                if is_multihop
                else None
            )

            patching_out: dict[str, Any] | None = None
            if should_patch:
                assert corrupt_ans is not None and irrel_pos is not None
                active_top_map = frozen_top_map if frozen_top_map is not None else item_top_map
                active_bot_map = frozen_bot_map if frozen_bot_map is not None else item_bot_map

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

                # Verify irrelevant-position negative control is genuinely non-identical!
                irrel_l2_diff = _head_source_l2_diff(
                    clean_res["raw_head_outputs"], corrupt_res["raw_head_outputs"], irrel_pos, active_top_map
                )
                if irrel_l2_diff <= 1e-6:
                    raise RuntimeError(
                        f"Irrelevant-position control on {iid} at pos={irrel_pos} has identical clean/corrupt "
                        f"activations (L2 diff={irrel_l2_diff})! Check first_diff_token_pos={it.get('first_diff_token_pos')}."
                    )

                def _margins(res_obj: dict[str, Any]) -> dict[str, Any]:
                    s_clean = res_obj["answer_scores"][clean_ans]
                    s_corrupt = res_obj["answer_scores"][corrupt_ans]
                    out_m: dict[str, Any] = {
                        "sum_logp_margin": float(s_clean["sum_logp"] - s_corrupt["sum_logp"]),
                        "first_token_margin": float(s_clean["first_token_logp"] - s_corrupt["first_token_logp"]),
                    }
                    if is_multihop and it.get("corrupt_references"):
                        dc = decompose_multihop_chain_scores(runner.tokenizer, it["references"], s_clean)
                        dx = decompose_multihop_chain_scores(runner.tokenizer, it["corrupt_references"], s_corrupt)
                        out_m["root_margin"] = round(dc["root_sum_logp"] - dx["root_sum_logp"], 4)
                        out_m["downstream_hops_margin"] = round(
                            dc["downstream_hops_sum_logp"] - dx["downstream_hops_sum_logp"], 4
                        )
                        out_m["per_hop_margins"] = [
                            round(a - b, 4) for a, b in zip(dc["per_hop_sum_logp"], dx["per_hop_sum_logp"])
                        ]
                    return out_m

                m_clean_d = _margins(clean_res)
                m_corrupt_d = _margins(corrupt_res)
                m_clean = m_clean_d["sum_logp_margin"]
                m_corrupt = m_corrupt_d["sum_logp_margin"]
                gap = m_clean - m_corrupt

                def _run_patch(rendered_target: str, mode: str, pos: int, l_heads: dict[int, list[int]], src: Any) -> dict[str, Any]:
                    res = score_candidate_answer_logprob(
                        runner.model,
                        runner.tokenizer,
                        rendered_target,
                        cands,
                        device=runner.device,
                        prefill_chunk_size=args.prefill_chunk,
                        patch_spec={
                            "mode": mode,
                            "position": pos,
                            "layer_heads": l_heads,
                            "source_tensors": src,
                        },
                    )
                    return _margins(res)

                id_d = _run_patch(corrupt_rendered, "head_post_gate", q_pos, active_top_map, corrupt_res["raw_head_outputs"])
                if abs(id_d["sum_logp_margin"] - m_corrupt) > 1e-3:
                    raise RuntimeError(
                        f"Identity negative control failed on {iid}: "
                        f"|{id_d['sum_logp_margin']} - {m_corrupt}| > 1e-3"
                    )

                rescue_d = _run_patch(corrupt_rendered, "head_post_gate", q_pos, active_top_map, clean_res["raw_head_outputs"])
                disrupt_d = _run_patch(clean_rendered, "head_post_gate", q_pos, active_top_map, corrupt_res["raw_head_outputs"])
                irrel_d = _run_patch(corrupt_rendered, "head_post_gate", irrel_pos, active_top_map, clean_res["raw_head_outputs"])
                unrel_d = _run_patch(corrupt_rendered, "head_post_gate", q_pos, active_bot_map, clean_res["raw_head_outputs"])
                gate_d = _run_patch(corrupt_rendered, "gate_only", q_pos, active_top_map, clean_res["raw_head_outputs"])
                gate1_d = _run_patch(clean_rendered, "gate_force_one", q_pos, active_top_map, clean_res["raw_head_outputs"])

                patching_out = {
                    "endpoint_metric": "full_answer_sum_logp_margin",
                    "head_selection_source": "frozen" if frozen_top_map is not None else "per_item_diagnostic",
                    "top_k_layer_heads": {str(k): v for k, v in active_top_map.items()},
                    "bottom_k_layer_heads": {str(k): v for k, v in active_bot_map.items()},
                    "irrel_pos": irrel_pos,
                    "irrel_pos_min_dist_to_special": irrel_min_dist,
                    "irrel_pos_source_l2_diff": round(irrel_l2_diff, 4),
                    "margin_clean": round(m_clean, 4),
                    "margin_corrupt": round(m_corrupt, 4),
                    "clean_corrupt_gap": round(gap, 4),
                    "identity_ctrl_delta": round(id_d["sum_logp_margin"] - m_corrupt, 6),
                    "rescue_delta": round(rescue_d["sum_logp_margin"] - m_corrupt, 4),
                    "rescue_fraction": round((rescue_d["sum_logp_margin"] - m_corrupt) / gap, 4) if abs(gap) > 1e-4 else None,
                    "disrupt_delta": round(disrupt_d["sum_logp_margin"] - m_clean, 4),
                    "disrupt_fraction": round((m_clean - disrupt_d["sum_logp_margin"]) / gap, 4) if abs(gap) > 1e-4 else None,
                    "irrel_pos_ctrl_delta": round(irrel_d["sum_logp_margin"] - m_corrupt, 4),
                    "unrel_head_ctrl_delta": round(unrel_d["sum_logp_margin"] - m_corrupt, 4),
                    "gate_only_delta": round(gate_d["sum_logp_margin"] - m_corrupt, 4),
                    "gate_force_one_clean_delta": round(gate1_d["sum_logp_margin"] - m_clean, 4),
                    "first_token_margins": {
                        "clean": round(m_clean_d["first_token_margin"], 4),
                        "corrupt": round(m_corrupt_d["first_token_margin"], 4),
                        "rescue_delta": round(rescue_d["first_token_margin"] - m_corrupt_d["first_token_margin"], 4),
                        "disrupt_delta": round(disrupt_d["first_token_margin"] - m_clean_d["first_token_margin"], 4),
                    },
                }
                if is_multihop and "root_margin" in m_clean_d:
                    root_gap = m_clean_d["root_margin"] - m_corrupt_d["root_margin"]
                    hop_gap = m_clean_d["downstream_hops_margin"] - m_corrupt_d["downstream_hops_margin"]
                    patching_out["multihop_decomposition"] = {
                        "root_margin_clean": m_clean_d["root_margin"],
                        "root_margin_corrupt": m_corrupt_d["root_margin"],
                        "root_gap": round(root_gap, 4),
                        "root_rescue_delta": round(rescue_d["root_margin"] - m_corrupt_d["root_margin"], 4),
                        "root_disrupt_delta": round(disrupt_d["root_margin"] - m_clean_d["root_margin"], 4),
                        "downstream_hops_margin_clean": m_clean_d["downstream_hops_margin"],
                        "downstream_hops_margin_corrupt": m_corrupt_d["downstream_hops_margin"],
                        "downstream_hops_gap": round(hop_gap, 4),
                        "downstream_hops_rescue_delta": round(
                            rescue_d["downstream_hops_margin"] - m_corrupt_d["downstream_hops_margin"], 4
                        ),
                        "downstream_hops_disrupt_delta": round(
                            disrupt_d["downstream_hops_margin"] - m_clean_d["downstream_hops_margin"], 4
                        ),
                        "per_hop_margins_clean": m_clean_d["per_hop_margins"],
                        "per_hop_margins_corrupt": m_corrupt_d["per_hop_margins"],
                        "per_hop_margins_rescue": rescue_d["per_hop_margins"],
                        "per_hop_margins_disrupt": disrupt_d["per_hop_margins"],
                    }

            rec = {
                "item_id": iid,
                "group_id": it["group_id"],
                "partition_role_in_run": "head_search" if is_search_item else "eval",
                "task": it["task"],
                "variant_type": it["variant_type"],
                "target_length": it["target_length"],
                "distractor_density_pct": it.get("distractor_density_pct"),
                "num_distractors": it.get("num_distractors"),
                "num_hops": it.get("num_hops"),
                "expect_missing": bool(it.get("expect_missing", False)),
                "prompt_tokens": clean_res["prompt_tokens"],
                "query_pos": q_pos,
                "clean_target_string": clean_ans,
                "corrupt_target_string": corrupt_ans,
                "clean_answer_scores": clean_res["answer_scores"],
                "multihop_clean_decomposition": multihop_clean_decomp,
                "top5_heads": ranked[:5],
                "layer_summary": layer_summary,
                "patching": patching_out,
                "provenance_binding_sha256": binding_hash,
            }
            rf.write(json.dumps(rec) + "\n")
            rf.flush()
            results.append(rec)

            p_str = ""
            if patching_out:
                p_str = (
                    f" gap={patching_out['clean_corrupt_gap']:+.2f}"
                    f" rescue={patching_out['rescue_fraction']}"
                    f" irrel={patching_out['irrel_pos_ctrl_delta']:+.2f}(L2={patching_out['irrel_pos_source_l2_diff']:.2f})"
                    f" unrel={patching_out['unrel_head_ctrl_delta']:+.2f}"
                )
            elif is_search_item:
                p_str = " [head-search]"
            print(
                f"[{idx:2d}/{len(ordered_items)}] {iid} tok={clean_res['prompt_tokens']} "
                f"topH=L{ranked[0]['layer']}H{ranked[0]['head']}(ev={ranked[0]['evidence_mass']:.3f},"
                f"rotM={ranked[0]['margin_rot']},nopeM={ranked[0]['margin_nope']},g={ranked[0]['gate_val']:.2f}){p_str}",
                flush=True,
            )
            if runner.device.type == "cuda":
                torch.cuda.empty_cache()
            elif runner.device.type == "mps":
                torch.mps.empty_cache()
            gc.collect()

    patched = [r["patching"] for r in results if r["patching"] is not None]
    mh_patched = [x["multihop_decomposition"] for x in patched if "multihop_decomposition" in x]

    by_cell_recs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        if r.get("distractor_density_pct") is not None:
            ck = f"L{r['target_length']}_dens{r['distractor_density_pct']}"
        elif r.get("num_distractors") is not None:
            ck = f"L{r['target_length']}_d{r['num_distractors']}"
        elif r.get("num_hops") is not None:
            ck = f"L{r['target_length']}_h{r['num_hops']}"
        else:
            ck = f"L{r['target_length']}"
        by_cell_recs[ck].append(r)

    def _agg_cell_telemetry(recs: list[dict[str, Any]]) -> dict[str, Any]:
        layers = sorted(recs[0]["layer_summary"].keys(), key=int)
        per_layer: dict[str, Any] = {}
        for l_str in layers:
            vals = [r["layer_summary"][l_str] for r in recs if l_str in r["layer_summary"]]
            rot_ms = [v["top_head_margin_rot"] for v in vals if v["top_head_margin_rot"] is not None]
            nope_ms = [v["top_head_margin_nope"] for v in vals if v["top_head_margin_nope"] is not None]
            per_layer[l_str] = {
                "mean_max_evidence_mass": round(sum(v["max_evidence_mass"] for v in vals) / len(vals), 6),
                "mean_distractor_mass": round(sum(v["mean_distractor_mass"] for v in vals) / len(vals), 6),
                "mean_norm_entropy": round(sum(v["mean_norm_entropy"] for v in vals) / len(vals), 6),
                "mean_gate": round(sum(v["mean_gate"] for v in vals) / len(vals), 6),
                "mean_top_head_gate": round(sum(v["top_head_gate"] for v in vals) / len(vals), 6),
                "mean_top_head_margin_rot": round(sum(rot_ms) / len(rot_ms), 4) if rot_ms else None,
                "mean_top_head_margin_nope": round(sum(nope_ms) / len(nope_ms), 4) if nope_ms else None,
            }
        cell_patched = [r["patching"] for r in recs if r["patching"] is not None]
        return {
            "n_items": len(recs),
            "n_patched": len(cell_patched),
            "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in recs) / len(recs), 1),
            "mean_clean_sum_logp": round(
                sum(r["clean_answer_scores"][r["clean_target_string"]]["sum_logp"] for r in recs) / len(recs), 4
            ),
            "per_layer": per_layer,
            "mean_rescue_delta": (
                round(sum(p["rescue_delta"] for p in cell_patched) / len(cell_patched), 4) if cell_patched else None
            ),
            "mean_disrupt_delta": (
                round(sum(p["disrupt_delta"] for p in cell_patched) / len(cell_patched), 4) if cell_patched else None
            ),
            "mean_irrel_pos_ctrl_delta": (
                round(sum(p["irrel_pos_ctrl_delta"] for p in cell_patched) / len(cell_patched), 4) if cell_patched else None
            ),
            "mean_unrel_head_ctrl_delta": (
                round(sum(p["unrel_head_ctrl_delta"] for p in cell_patched) / len(cell_patched), 4) if cell_patched else None
            ),
        }

    by_cell_summary = {ck: _agg_cell_telemetry(recs) for ck, recs in sorted(by_cell_recs.items())}

    summary: dict[str, Any] = {
        "schema_version": "mechanistic_probe_v2",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "checkpoint_fingerprint": ckpt["checkpoint_fingerprint"],
        "binding_sha256": binding_hash,
        "dataset_meta": ds_meta,
        "full_vocab_parity_check": parity_report,
        "head_selection_mode": args.selection_mode,
        "head_selection_leakage_free": leakage_free,
        "n_items": len(results),
        "n_search_items": len(search_telemetries),
        "n_patched": len(patched),
        "mechanistic_records_jsonl_sha256": sha256_file(records_path),
        "by_cell_telemetry": by_cell_summary,
        "patching_aggregate": (
            {
                "endpoint_metric": "full_answer_sum_logp_margin",
                "mean_clean_corrupt_gap": round(sum(x["clean_corrupt_gap"] for x in patched) / len(patched), 4),
                "max_abs_identity_ctrl_delta": round(max(abs(x["identity_ctrl_delta"]) for x in patched), 6),
                "mean_rescue_delta": round(sum(x["rescue_delta"] for x in patched) / len(patched), 4),
                "mean_disrupt_delta": round(sum(x["disrupt_delta"] for x in patched) / len(patched), 4),
                "mean_irrel_pos_ctrl_delta": round(sum(x["irrel_pos_ctrl_delta"] for x in patched) / len(patched), 4),
                "min_irrel_pos_source_l2_diff": round(min(x["irrel_pos_source_l2_diff"] for x in patched), 4),
                "mean_unrel_head_ctrl_delta": round(sum(x["unrel_head_ctrl_delta"] for x in patched) / len(patched), 4),
                "mean_gate_only_delta": round(sum(x["gate_only_delta"] for x in patched) / len(patched), 4),
                "mean_gate_force_one_clean_delta": round(
                    sum(x["gate_force_one_clean_delta"] for x in patched) / len(patched), 4
                ),
            }
            if patched
            else None
        ),
        "multihop_patching_aggregate": (
            {
                "n_multihop_patched": len(mh_patched),
                "mean_root_gap": round(sum(x["root_gap"] for x in mh_patched) / len(mh_patched), 4),
                "mean_root_rescue_delta": round(sum(x["root_rescue_delta"] for x in mh_patched) / len(mh_patched), 4),
                "mean_root_disrupt_delta": round(sum(x["root_disrupt_delta"] for x in mh_patched) / len(mh_patched), 4),
                "mean_downstream_hops_gap": round(
                    sum(x["downstream_hops_gap"] for x in mh_patched) / len(mh_patched), 4
                ),
                "mean_downstream_hops_rescue_delta": round(
                    sum(x["downstream_hops_rescue_delta"] for x in mh_patched) / len(mh_patched), 4
                ),
                "mean_downstream_hops_disrupt_delta": round(
                    sum(x["downstream_hops_disrupt_delta"] for x in mh_patched) / len(mh_patched), 4
                ),
            }
            if mh_patched
            else None
        ),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
