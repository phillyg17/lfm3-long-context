#!/usr/bin/env python3
"""
Phase 1B Section C.6 Extended 6-Global-Layer Streaming Probe Runner (MPS BF16, Baseline Only).

Extends the corrected Probe v2 design without modifying `run_retrieval_v3_probe.py` or
`run_retrieval_v3_probe_v2.py`:
  - Streams selected query rows across all 6 global layers (`[2, 6, 10, 14, 18, 22]`),
    preserving frozen Layer-14 heads `(15, 12, 9, 2, 5, 14)` and full causal softmax normalization.
  - Strictly separates:
      1. Prompt positions: `last_question_pos`, `last_prompt_pos` (= predicts first direct UUID token)
      2. Teacher-forced direct-UUID prefix steps:
         - `tf_gold_after_tok0` (pos = prompt_len, predicting token 1 of requested value)
         - `tf_alt_after_tok0` (pos = prompt_len, predicting token 1 of alternate value)
         - `tf_shared_distinguish_pred` (if `first_distinguishing_token_idx > 0`: pos = prompt_len + d - 1)
      3. Natural-generation replay steps (replaying saved `generated_token_ids` from a cloned
         prompt cache ONLY when a proposed UUID is present in the saved free generation):
         - `nat_first_uuid_pred` (step predicting first token of natural proposed UUID)
         - `nat_first_distinguish_pred` (step predicting first distinguishing token vs paired UUID)
         - `nat_after_tok0` (step right after first token of natural proposed UUID)
  - Tracks: `bos_header`, `final_question`, `query_key`, `requested` (key/value/row),
    `alternate` (key/value/row), `first` (row 1), and `actual_wrong` (where traceable from the
    saved natural generation; otherwise explicitly marked None/unavailable).
  - Verifies full-vocabulary logit parity before capturing any probe data.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lfm3_lc.mechanistic import chunked_prefill_with_cache  # noqa: E402
from lfm3_lc.phase1b import (  # noqa: E402
    build_phase1b_span_layout,
    clone_hybrid_cache,
    first_distinguishing_token_index,
    load_phase1b_dataset,
    locate_natural_uuid_token_span,
    phase1b_streaming_probe_context,
    summarize_frozen_layer14_role,
    verify_phase1b_probe_parity,
)
from lfm3_lc.provenance import (  # noqa: E402
    checkpoint_manifest_hashes,
    execution_identity,
    sha256_file,
    sha256_json,
    write_new_json,
)
from lfm3_lc.retrieval_v3 import (  # noqa: E402
    FROZEN_LAYER14_HEADS,
    grade_phase1_item_offline,
    parse_prompt_rows,
)
from lfm3_lc.runner import GLOBAL_LAYERS, Lfm3LocalRunner  # noqa: E402

EXPECTED_FP = "877972c76376710f377f06b5"


def _clear_mps(device: str) -> None:
    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device.startswith("mps") and hasattr(torch, "mps"):
        torch.mps.empty_cache()


@torch.no_grad()
def _replay_from_cloned_cache(
    *,
    model: Any,
    base_pkv: Any,
    prompt_len: int,
    prefix_token_ids: list[int],
    capture_positions: list[int],
    layout: dict[str, Any],
    device: torch.device | str,
    chunk_size: int = 1024,
) -> dict[tuple[int, int], list[dict[str, Any]]]:
    """Feed `prefix_token_ids` starting at `prompt_len` on an independent cache clone and capture telemetry."""
    if not prefix_token_ids:
        return {}
    cand_kv = clone_hybrid_cache(base_pkv)
    seq = torch.tensor([prefix_token_ids], device=device, dtype=torch.long)
    with phase1b_streaming_probe_context(
        model,
        capture_positions=capture_positions,
        layout=layout,
    ) as st:
        pos = 0
        n = len(prefix_token_ids)
        while pos < n:
            end = min(pos + chunk_size, n)
            chunk = seq[:, pos:end]
            pos_ids = torch.arange(prompt_len + pos, prompt_len + end, device=device, dtype=torch.long).unsqueeze(0)
            out = model(
                input_ids=chunk,
                position_ids=pos_ids,
                past_key_values=cand_kv,
                use_cache=True,
                logits_to_keep=1,
            )
            cand_kv = out.past_key_values
            del out
            pos = end
    del cand_kv, seq
    _clear_mps(str(device))
    return st["telemetry"]


def _pack_layers(telemetry: dict[tuple[int, int], list[dict[str, Any]]], pos: int) -> dict[str, list[dict[str, Any]]]:
    return {str(l): telemetry[(l, pos)] for l in GLOBAL_LAYERS}


def run_phase1b_probe(
    *,
    dataset_dir: Path,
    eval_responses_paths: list[Path],
    model_dir: Path,
    protocol_path: Path,
    out_dir: Path,
    lengths: list[str],
    device: str = "mps",
    dtype_str: str = "bfloat16",
    attn_impl: str = "sdpa",
    prefill_chunk: int = 4096,
    resume: bool = False,
) -> dict[str, Any]:
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if not protocol_path.is_file():
        raise FileNotFoundError(f"Frozen protocol required: {protocol_path}")

    items, prompts, ds_meta = load_phase1b_dataset(dataset_dir)
    selected = [it for it in items if it["length_label"] in set(lengths)]
    len_rank = {l: i for i, l in enumerate(lengths)}
    selected.sort(key=lambda x: (len_rank[x["length_label"]], int(x["table_index"]), x["query_tag"]))

    # Load saved natural generations from eval response files
    eval_by_id: dict[str, dict[str, Any]] = {}
    eval_hashes: dict[str, str] = {}
    for ep in eval_responses_paths:
        eval_hashes[str(ep)] = sha256_file(ep)
        for ln in ep.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            eval_by_id[r["item_id"]] = r

    missing_eval = [it["item_id"] for it in selected if it["item_id"] not in eval_by_id]
    if missing_eval:
        raise RuntimeError(f"Missing saved eval generations for probe items: {missing_eval[:5]}")

    ckpt = checkpoint_manifest_hashes(model_dir)
    if ckpt["checkpoint_fingerprint"] != EXPECTED_FP:
        raise ValueError(f"Unexpected checkpoint fingerprint: {ckpt['checkpoint_fingerprint']}")

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = out_dir / "probe_manifest.json"
    summary_p = out_dir / "probe_summary.json"
    records_p = out_dir / "probe_records.jsonl"
    medians_p = out_dir / "layer14_medians.csv"
    if summary_p.exists():
        raise FileExistsError(f"Refusing to overwrite completed probe summary: {summary_p}")

    exec_id = execution_identity(ROOT, entrypoint=Path(__file__), device=device)
    binding = {
        "schema_version": "retrieval_v3_phase1b_probe_v1",
        "protocol_sha256": sha256_file(protocol_path),
        "dataset_items_manifest_sha256": ds_meta["items_manifest_sha256"],
        "dataset_prompts_gz_sha256": ds_meta["prompts_gz_sha256"],
        "eval_responses_sha256": eval_hashes,
        "lengths": list(lengths),
        "selected_item_ids": [it["item_id"] for it in selected],
        "frozen_layer14_heads": list(FROZEN_LAYER14_HEADS),
        "checkpoint_fingerprint": ckpt["checkpoint_fingerprint"],
        "device": device,
        "dtype": dtype_str,
        "attn_implementation": attn_impl,
        "prefill_chunk": int(prefill_chunk),
        "execution_identity": exec_id,
    }
    binding_sha = sha256_json(binding)

    done_ids: set[str] = set()
    if records_p.exists():
        if not resume:
            raise FileExistsError(f"Refusing to overwrite existing probe records without --resume: {records_p}")
        prev_man = json.loads(manifest_p.read_text(encoding="utf-8"))
        if prev_man.get("binding_sha256") != binding_sha:
            raise ValueError("Resume binding mismatch on probe")
        for ln in records_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_ids.add(json.loads(ln)["item_id"])

    pending = [it for it in selected if it["item_id"] not in done_ids]
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    runner = Lfm3LocalRunner(
        model_dir, device=device, dtype=dtype_map[dtype_str], attn_implementation=attn_impl
    )

    # Mandatory full-vocab logit parity check on first selected item before writing manifest/records
    parity = None
    if not manifest_p.exists():
        it0 = selected[0]
        raw0 = prompts[it0["item_id"]]
        rend0, _ = runner.render_prompt(raw0, enable_thinking=False)
        pairs0, qk0 = parse_prompt_rows(raw0)
        lay0 = build_phase1b_span_layout(
            tokenizer=runner.tokenizer,
            rendered_prompt=rend0,
            rows=pairs0,
            requested_row_1based=int(it0["requested_row_1based"]),
            alternate_row_1based=int(it0["alternate_row_1based"]),
            query_key=qk0,
        )
        ids0 = runner.tokenizer(rend0, return_tensors="pt", add_special_tokens=False).input_ids.to(runner.device)
        parity = verify_phase1b_probe_parity(
            model=runner.model,
            input_ids=ids0,
            layout=lay0,
            capture_positions=[lay0["last_question_pos"], lay0["last_prompt_pos"]],
            prefill_chunk_size=prefill_chunk,
        )
        del ids0
        _clear_mps(device)
        if not parity["passed"]:
            raise RuntimeError(f"Phase 1B probe full-vocab logit parity FAILED: {parity}")
        print(f"[PROBE PARITY] PASSED max_abs_diff={parity['max_abs_diff']} top1={parity['top1_agree']}", flush=True)
        write_new_json(
            manifest_p,
            {"binding": binding, "binding_sha256": binding_sha, "logit_parity": parity},
        )
    else:
        parity = json.loads(manifest_p.read_text(encoding="utf-8"))["logit_parity"]

    t0_all = time.perf_counter()
    with records_p.open("a", encoding="utf-8") as stream:
        for idx, it in enumerate(pending, 1):
            iid = it["item_id"]
            raw_prompt = prompts[iid]
            rendered, _ = runner.render_prompt(raw_prompt, enable_thinking=False)
            pairs, q_key = parse_prompt_rows(raw_prompt)
            ev = eval_by_id[iid]

            # Grade natural generation offline to trace any actual wrong row & locate natural UUID span
            grade = grade_phase1_item_offline(
                raw_generation=ev["raw_generation"],
                hit_cap=bool(ev["hit_cap"]),
                stop_reason=str(ev["stop_reason"]),
                item_meta={**it, "variant": it["query_tag"]},
                prompt_text=raw_prompt,
                generated_token_ids=ev["generated_token_ids"],
                tokenizer=runner.tokenizer,
            )
            wrong_row_1based: int | None = None
            if grade["final_answer_correct"] == 0 and grade["uuid_source_row_1based"] is not None:
                # Only tag actual_wrong_row if it is a traceable row in the table (including alternate or other row)
                wrong_row_1based = int(grade["uuid_source_row_1based"])

            layout = build_phase1b_span_layout(
                tokenizer=runner.tokenizer,
                rendered_prompt=rendered,
                rows=pairs,
                requested_row_1based=int(it["requested_row_1based"]),
                alternate_row_1based=int(it["alternate_row_1based"]),
                query_key=q_key,
                actual_wrong_row_1based=wrong_row_1based,
            )

            prompt_ids = runner.tokenizer(rendered, return_tensors="pt", add_special_tokens=False).input_ids.to(runner.device)
            prompt_len = int(prompt_ids.shape[1])
            assert prompt_len == layout["input_tokens"]

            t_start = time.perf_counter()
            prompt_roles = {
                "last_question_pos": layout["last_question_pos"],
                "last_prompt_pos": layout["last_prompt_pos"],
            }
            with phase1b_streaming_probe_context(
                runner.model,
                capture_positions=list(prompt_roles.values()),
                layout=layout,
            ) as st_prompt:
                base_pkv, last_logits = chunked_prefill_with_cache(
                    runner.model, prompt_ids, prefill_chunk_size=prefill_chunk
                )
            top1_prompt = int(last_logits[0].argmax().item())
            del last_logits

            prompt_telemetry = {
                role: _pack_layers(st_prompt["telemetry"], pos)
                for role, pos in prompt_roles.items()
            }

            # --- Teacher-forced direct-UUID prefix steps (STRICTLY SEPARATE from natural generation) ---
            gold_val_ids = list(it["value1_token_ids"]) if it["query_tag"] == "q1" else list(it["value2_token_ids"])
            alt_val_ids = list(it["value2_token_ids"]) if it["query_tag"] == "q1" else list(it["value1_token_ids"])
            dist_idx = int(it["first_distinguishing_token_idx"])

            tf_telemetry: dict[str, dict[str, list[dict[str, Any]]]] = {}
            tf_positions: dict[str, int] = {}

            # Note: `last_prompt_pos` (prompt_len - 1) already predicts token 0 of direct UUID
            # (which IS the first distinguishing token when dist_idx == 0!).
            # If dist_idx > 0, replay shared prefix up to dist_idx - 1 to capture the exact step predicting dist_idx.
            if dist_idx > 0:
                shared_prefix = gold_val_ids[:dist_idx]
                dist_pred_pos = prompt_len + dist_idx - 1
                t_shared = _replay_from_cloned_cache(
                    model=runner.model,
                    base_pkv=base_pkv,
                    prompt_len=prompt_len,
                    prefix_token_ids=shared_prefix,
                    capture_positions=[dist_pred_pos],
                    layout=layout,
                    device=runner.device,
                )
                tf_telemetry["tf_shared_distinguish_pred"] = _pack_layers(t_shared, dist_pred_pos)
                tf_positions["tf_shared_distinguish_pred"] = dist_pred_pos

            # Also capture step right after teacher-forcing token 0 of gold vs alt (predicting token 1)
            t_g0 = _replay_from_cloned_cache(
                model=runner.model,
                base_pkv=base_pkv,
                prompt_len=prompt_len,
                prefix_token_ids=gold_val_ids[:1],
                capture_positions=[prompt_len],
                layout=layout,
                device=runner.device,
            )
            tf_telemetry["tf_gold_after_tok0"] = _pack_layers(t_g0, prompt_len)
            tf_positions["tf_gold_after_tok0"] = prompt_len

            t_a0 = _replay_from_cloned_cache(
                model=runner.model,
                base_pkv=base_pkv,
                prompt_len=prompt_len,
                prefix_token_ids=alt_val_ids[:1],
                capture_positions=[prompt_len],
                layout=layout,
                device=runner.device,
            )
            tf_telemetry["tf_alt_after_tok0"] = _pack_layers(t_a0, prompt_len)
            tf_positions["tf_alt_after_tok0"] = prompt_len

            # --- Natural generation replay steps (STRICTLY SEPARATE; replayed ONLY when needed) ---
            nat_telemetry: dict[str, dict[str, list[dict[str, Any]]]] = {}
            nat_positions: dict[str, int] = {}
            nat_meta: dict[str, Any] = {
                "replayed": False,
                "extracted_uuid": grade["extracted_uuid"],
                "response_mode": grade["response_mode"],
                "uuid_source_kind": grade["uuid_source_kind"],
                "actual_wrong_row_1based": wrong_row_1based,
            }
            if grade["extracted_uuid"] is not None:
                loc = locate_natural_uuid_token_span(
                    tokenizer=runner.tokenizer,
                    generated_token_ids=ev["generated_token_ids"],
                    raw_generation=ev["raw_generation"],
                    target_uuid=grade["extracted_uuid"],
                    occurrence="last",
                )
                if loc is not None:
                    g_start = loc["gen_tok_start"]
                    nat_span_ids = loc["span_token_ids"]
                    # Compare natural proposed UUID against gold_val (if wrong) or alt_val (if correct)
                    ref_cmp = alt_val_ids if grade["final_answer_correct"] == 1 else gold_val_ids
                    try:
                        d_nat = first_distinguishing_token_index(nat_span_ids, ref_cmp)
                    except ValueError:
                        d_nat = 0

                    first_pred_pos = prompt_len + g_start - 1
                    dist_pred_pos = prompt_len + g_start + d_nat - 1
                    after_tok0_pos = prompt_len + g_start

                    nat_meta.update(
                        {
                            "gen_tok_start": g_start,
                            "gen_tok_end": loc["gen_tok_end"],
                            "d_nat_vs_paired": d_nat,
                            "nat_first_uuid_pred_pos": first_pred_pos,
                            "nat_first_distinguish_pred_pos": dist_pred_pos,
                            "nat_after_tok0_pos": after_tok0_pos,
                        }
                    )

                    # Reuse prompt telemetry if first_pred_pos == last_prompt_pos (g_start == 0)
                    need_replay_pos = sorted(
                        {p for p in (first_pred_pos, dist_pred_pos, after_tok0_pos) if p >= prompt_len}
                    )
                    replayed_tel: dict[tuple[int, int], list[dict[str, Any]]] = {}
                    if need_replay_pos:
                        max_gen_needed = max(need_replay_pos) - prompt_len + 1
                        prefix_ids = [int(x) for x in ev["generated_token_ids"][:max_gen_needed]]
                        replayed_tel = _replay_from_cloned_cache(
                            model=runner.model,
                            base_pkv=base_pkv,
                            prompt_len=prompt_len,
                            prefix_token_ids=prefix_ids,
                            capture_positions=need_replay_pos,
                            layout=layout,
                            device=runner.device,
                        )
                        nat_meta["replayed"] = True
                        nat_meta["replayed_gen_tokens"] = len(prefix_ids)

                    def _get_pos_layers(pos: int) -> dict[str, list[dict[str, Any]]]:
                        if pos == layout["last_prompt_pos"]:
                            return prompt_telemetry["last_prompt_pos"]
                        return _pack_layers(replayed_tel, pos)

                    nat_telemetry["nat_first_uuid_pred"] = _get_pos_layers(first_pred_pos)
                    nat_positions["nat_first_uuid_pred"] = first_pred_pos
                    nat_telemetry["nat_first_distinguish_pred"] = _get_pos_layers(dist_pred_pos)
                    nat_positions["nat_first_distinguish_pred"] = dist_pred_pos
                    nat_telemetry["nat_after_tok0"] = _get_pos_layers(after_tok0_pos)
                    nat_positions["nat_after_tok0"] = after_tok0_pos

            del base_pkv, prompt_ids
            _clear_mps(device)
            sec = time.perf_counter() - t_start

            record = {
                "item_id": iid,
                "table_id": it["table_id"],
                "table_index": int(it["table_index"]),
                "length_label": it["length_label"],
                "base_group_id": it["base_group_id"],
                "query_tag": it["query_tag"],
                "prompt_sha256": it["prompt_sha256"],
                "binding_sha256": binding_sha,
                "input_tokens": prompt_len,
                "first_distinguishing_token_idx": dist_idx,
                "first_pred_top1_token_id": top1_prompt,
                "probe_seconds": round(sec, 3),
                "landmarks": layout["landmarks"],
                "prompt_positions": prompt_roles,
                "teacher_forced_positions": tf_positions,
                "natural_positions": nat_positions,
                "natural_meta": nat_meta,
                "prompt_telemetry": prompt_telemetry,
                "teacher_forced_telemetry": tf_telemetry,
                "natural_telemetry": nat_telemetry,
            }
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
            print(
                f"[phase1b_probe] {len(done_ids) + idx}/{len(selected)} {iid} | "
                f"in={prompt_len} nat_replay={nat_meta['replayed']} wrong_row={wrong_row_1based} sec={sec:.1f}s",
                flush=True,
            )

    # Build compact frozen Layer-14 medians CSV across ALL saved records
    all_recs = [json.loads(ln) for ln in records_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if {r["item_id"] for r in all_recs} != {it["item_id"] for it in selected}:
        raise RuntimeError("Incomplete probe records")

    csv_fields = [
        "item_id", "table_id", "length_label", "query_tag", "source_stream", "role", "abs_pos",
        "bos_header_mass", "final_question_mass", "query_key_mass", "generated_prefix_mass",
        "uuid_any_margin", "uuid_key_margin", "uuid_val_margin",
        "req_minus_alt_key", "req_minus_alt_val",
        "req_key_mass", "req_val_mass", "alt_key_mass", "alt_val_mass",
        "first_val_mass", "actual_wrong_val_mass", "actual_wrong_row_mass",
    ]
    with medians_p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=csv_fields)
        w.writeheader()
        for r in all_recs:
            for stream_name, tel_key, pos_key in (
                ("prompt", "prompt_telemetry", "prompt_positions"),
                ("teacher_forced", "teacher_forced_telemetry", "teacher_forced_positions"),
                ("natural", "natural_telemetry", "natural_positions"),
            ):
                for role, layers in r[tel_key].items():
                    s = summarize_frozen_layer14_role(layers)
                    w.writerow(
                        {
                            "item_id": r["item_id"],
                            "table_id": r["table_id"],
                            "length_label": r["length_label"],
                            "query_tag": r["query_tag"],
                            "source_stream": stream_name,
                            "role": role,
                            "abs_pos": r[pos_key][role],
                            **s,
                        }
                    )

    summary = {
        "schema_version": "retrieval_v3_phase1b_probe_summary_v1",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_passes": len(all_recs),
        "lengths": list(lengths),
        "logit_parity": parity,
        "total_seconds": round(time.perf_counter() - t0_all, 2),
        "binding_sha256": binding_sha,
        "records_sha256": sha256_file(records_p),
        "medians_sha256": sha256_file(medians_p),
    }
    write_new_json(summary_p, summary)
    print(f"[DONE] Phase 1B probe complete -> {summary_p}", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 1B Section C.6 extended 6-global-layer streaming probe.")
    p.add_argument("--dataset-dir", type=Path, default=ROOT / "data/retrieval_v3/phase1b/eval_nested")
    p.add_argument("--eval-responses", type=Path, nargs="+", required=True)
    p.add_argument("--model-dir", type=Path, default=ROOT / "models/LFM3-1.7B")
    p.add_argument("--protocol", type=Path, default=ROOT / "protocols/retrieval_v3_phase1b.md")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--lengths", nargs="+", required=True)
    p.add_argument("--device", type=str, default="mps")
    p.add_argument("--dtype", type=str, default="bfloat16")
    p.add_argument("--attn-impl", type=str, default="sdpa")
    p.add_argument("--prefill-chunk", type=int, default=4096)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    run_phase1b_probe(
        dataset_dir=args.dataset_dir if args.dataset_dir.is_absolute() else (ROOT / args.dataset_dir),
        eval_responses_paths=[ep if ep.is_absolute() else (ROOT / ep) for ep in args.eval_responses],
        model_dir=args.model_dir if args.model_dir.is_absolute() else (ROOT / args.model_dir),
        protocol_path=args.protocol if args.protocol.is_absolute() else (ROOT / args.protocol),
        out_dir=args.out_dir if args.out_dir.is_absolute() else (ROOT / args.out_dir),
        lengths=args.lengths,
        device=args.device,
        dtype_str=args.dtype,
        attn_impl=args.attn_impl,
        prefill_chunk=args.prefill_chunk,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
