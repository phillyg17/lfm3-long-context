"""
Comprehensive hermetic unit tests for the Phase 2C-1 matched prose control
(`todo_retrieval_phase2c1_control.md` §4):
  1. 10/10 alignment proof against parent §4 input hashes & parent §5 full 64-char dense mask
     hashes, zero retained token ID mismatches, q1==q2 mask hashes, q1!=q2 query preservation,
     and rejection of passing mid_0 to the 1,120-line dense parser or relabeling prose as dense.
  2. Corrupt/shifted indices, mismatched retained token IDs, inclusion of either target line,
     BOS/header overlap, and question/template overlap rejection.
  3. Future-token leakage, rolling sliding-window & conv cache boundaries, non-bypass empty
     restriction parity, Option A temporary decode selection vs explicit eager reference matrix,
     candidate-order reversal invariance, and hook teardown on exceptions.
  4. Paired 16-cell schedule, `derive_group_seed` pairing, table-parity arm alternation & q2
     reversal, missing/duplicate cells, stale hashes, baseline-hook rejection, answer-priming
     rejection, DRAFT protocol refusal, and 2-shard assembly verification.
  5. All five predeclared outcomes (`INVALID_OR_INCOMPLETE`, `BASELINE_INCONCLUSIVE`,
     `SUBSTANTIAL_MASKING_HARM`, `PROSE_RETRIEVAL_PRESERVED`, `MIXED`) + secondary outcomes
     (64 recomputed prefix gaps, conditional suffix logps, separated exact key mentions vs
     scorer query_key labels, labeled manual missing-text judgments, labeled historical context)
     tested end-to-end in temporary directories.
  6. Predeclared per-arm forecast, budget stops (study $0.75, Phase 2 $2.75, v3 $8.25, $4
     reserve, timeout exposure, timeout fit, unverified pricing/pending), and restart
     immutability (resumed process cannot clear stop_flag, alter forecast/timeouts, or lose
     earlier cost records).
  7. Static AST verification of `scripts/modal_phase2c1_control.py` with zero remote service
     imports (`modal` never imported).
"""

from __future__ import annotations

import ast
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_retrieval_v3_phase2c1_control import analyze_phase2c1_control_run  # noqa: E402
from lfm3_lc.mechanistic import chunked_prefill_with_cache  # noqa: E402
from lfm3_lc.phase1b import score_candidates_from_preserved_cache  # noqa: E402
from lfm3_lc.phase2b import compute_candidate_prefix_gaps, load_phase2b_dataset  # noqa: E402
from lfm3_lc.phase2c import (  # noqa: E402
    build_phase2c_line_mask_spec,
    compose_sdpa_oracle_mask,
    phase2c_query_kv_mask_context,
    verify_phase2c_cache_integrity,
    verify_phase2c_empty_mask_parity,
)
from lfm3_lc.phase2c1_control import (  # noqa: E402
    CONTROL_ARMS,
    SHARD_TABLE_GROUPS,
    EXPECTED_CHECKPOINT_FINGERPRINT,
    PARENT_PHASE2C1_EXPECTED_MASKS,
    BudgetStopActiveError,
    PolicyMutationError,
    build_locked_control_budget_policy,
    build_phase2c1_control_alignment_audit,
    build_phase2c1_control_mask_spec,
    build_phase2c1_control_schedule,
    build_phase2c1_control_shards,
    compute_conditional_suffix_logps,
    compute_phase2c1_control_forecast,
    evaluate_and_record_control_budget_gate,
    evaluate_phase2c1_control_decision,
    finalize_control_job,
    init_or_load_control_journal,
    record_control_billing_baseline,
    record_control_billing_sync,
    record_control_job_start,
    save_control_journal,
    verify_phase2c1_control_retained_tokens,
)
from lfm3_lc.provenance import sha256_file, sha256_json  # noqa: E402
from lfm3_lc.retrieval_v3 import derive_group_seed  # noqa: E402
from lfm3_lc.runner import GLOBAL_LAYERS  # noqa: E402
from run_retrieval_v3_phase2c1_control_eval import (  # noqa: E402
    assemble_and_verify_phase2c1_control_shards,
    run_phase2c1_control_eval,
    verify_phase2c1_control_eval_rows,
)


def _make_tiny_lfm3(*, dtype: torch.dtype = torch.bfloat16):
    """Real tiny Lfm3ForCausalLM with conv [0,4], global full_attention [1,3], rolling sliding_attention [2] (W=16)."""
    cfg = AutoConfig.from_pretrained(str(ROOT / "models/LFM3-1.7B"), local_files_only=True, trust_remote_code=True)
    cfg.vocab_size = 256
    cfg.pad_token_id = 0
    cfg.bos_token_id = 1
    cfg.eos_token_id = 2
    cfg.max_position_embeddings = 512
    cfg.hidden_size = 64
    cfg.intermediate_size = 128
    cfg.num_hidden_layers = 5
    cfg.num_attention_heads = 4
    cfg.num_key_value_heads = 2
    cfg.head_dim = 16
    cfg.sliding_window = 16
    cfg.layer_types = ["conv", "full_attention", "sliding_attention", "full_attention", "conv"]
    cfg.tie_word_embeddings = True
    torch.manual_seed(29)
    return AutoModelForCausalLM.from_config(cfg, trust_remote_code=True).to(dtype=dtype).eval()


def _make_passing_pilot_report(path: Path) -> Path:
    doc = {
        "schema_version": "retrieval_v3_phase2c1_control_pilot_v1",
        "timing_seed": 322000,
        "timing_mask_sha256": PARENT_PHASE2C1_EXPECTED_MASKS[("timing_64k", "phase2b1_timing_64k_t000")]["mask_sha256"],
        "checkpoint_fingerprint": EXPECTED_CHECKPOINT_FINGERPRINT,
        "device": "cuda", "gpu_name": "NVIDIA A10G", "dtype": "bfloat16",
        "attn_implementation": "sdpa", "prefill_chunk_size": 4096, "pilot_decode_steps": 128,
        "checks": {
            "empty_mask_active_path_parity": {
                "max_prefill_logit_diff": 0.0,
                "prefill_top1_agree": True,
                "decode_steps_checked": 128,
                "max_decode_step_logit_diff": 0.0,
                "all_decode_top1_agree": True,
                "max_cand_logp_diff_vs_sdpa": 0.0,
                "max_cand_order_reversal_diff_baseline": 0.0,
                "max_cand_order_reversal_diff_empty_mask": 0.0,
                "active_path_fired_all_stages": True,
                "hooks_restored": True,
                "cache_integrity": {"passed": True},
                "passed": True,
            },
            "real_mask_cache_integrity": {
                "n_conv_layers_checked": 13, "n_sliding_layers_checked": 5,
                "n_mixed_body_rows_checked": 2210, "single_update_per_layer_ok": True,
                "prefix_only_max_kv_diff": 0.0,
                "prefix_only_max_sliding_kv_diff": 0.0,
                "prefix_only_max_conv_diff": 0.0,
                "prefix_only_max_logit_diff": 0.0,
                "mixed_chunk_max_pre_kv_diff": 0.0,
                "mixed_chunk_max_pre_sliding_kv_diff": 0.0,
                "mixed_chunk_max_body_hidden_diff": 0.0,
                "passed": True,
            },
            "active_cand_order_reversal_zero": True,
            "active_path_coverage_verified": True,
            "all_passed": True,
        },
        "measured_speeds_by_arm": {
            "baseline_unhooked": {"prefill_s": 8.9, "cand_s": 9.1, "decode_s_per_tok": 0.0296},
            "mask_prose_keep_two": {"prefill_s": 9.0, "cand_s": 9.2, "decode_s_per_tok": 0.0304},
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return path


def _build_synthetic_assembled_run(
    *,
    dest_dir: Path,
    protocol_path: Path,
    pilot_path: Path,
    dev_items: list[dict],
    correct_map: dict[tuple[str, str, str], str],
    device: str = "cuda",
    include_only_shard0: bool = False,
) -> dict:
    """
    Build a complete (or shard_0-only partial) synthetic assembled Phase 2C-1 prose control run.
    `correct_map[(table_id, arm, query_tag)]` selects synthetic generation behavior:
      - "correct": returns exact target gold value
      - "query_key": returns queried key (scorer query_key label + exact key mention)
      - "clarification_with_key": asks for clarification mentioning queried key (exact key mention, NOT query_key label)
      - "cap_hit": hits 4,096 token cap
      - "wrong_alt": returns alternate value
    """
    schedule = build_phase2c1_control_schedule(dev_items)
    flat_cells = [c for _, grp in schedule for c in grp]
    flat_ids = [c["cell_id"] for c in flat_cells]
    binding = {
        "schema_version": "retrieval_v3_phase2c1_control_eval_v1",
        "protocol_path": protocol_path.name,
        "schedule_sha256": sha256_json(flat_ids),
        "protocol_sha256": sha256_file(protocol_path),
        "pilot_report_sha256": sha256_file(pilot_path),
        "device": device,
        "max_new_tokens": 4096,
        "condition": "mid_0",
        "arms": list(CONTROL_ARMS),
    }
    binding_sha = sha256_json(binding)
    mask_summary = {}
    for c in flat_cells:
        cid = c["cell_id"]
        n_in = int(c["item_meta"]["spans"]["input_tokens"])
        vis = int(c["expected_visible_prompt_tokens"])
        mask_summary[cid] = {
            "arm": c["arm"],
            "n_masked_tokens": 0 if c["arm"] == "baseline_unhooked" else (n_in - vis),
            "n_visible_prompt_tokens": vis,
            "mask_sha256": c["expected_mask_sha256"],
            "reference_dense_item_id": c["reference_dense_item_id"],
        }

    dest_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = dest_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    active_cells = [c for c in flat_cells if (not include_only_shard0 or c["shard_id"] == "shard_0")]
    gen_rows = []
    cand_rows = []
    for c in active_cells:
        cid = c["cell_id"]
        it = c["item_meta"]
        arm = c["arm"]
        mode = correct_map[(c["table_id"], arm, c["query_tag"])]
        if mode == "correct":
            raw_gen = it["references"][0]
            hit_cap = False
            stop_reason = "eos"
            out_tok = 23
        elif mode == "query_key":
            raw_gen = f"Answer: {it['target_key']}"
            hit_cap = False
            stop_reason = "eos"
            out_tok = 150
        elif mode == "clarification_with_key":
            raw_gen = (
                f"I could not find the special magic uuid for {it['target_key']} in the text. "
                f"Examples of UUID format are 11111111-2222-3333-4444-555555555555 or "
                f"aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee; please provide the missing passage."
            )
            hit_cap = False
            stop_reason = "eos"
            out_tok = 1800
        elif mode == "cap_hit":
            raw_gen = "Searching for the answer..." * 100
            hit_cap = True
            stop_reason = "length"
            out_tok = 4096
        elif mode == "wrong_alt":
            raw_gen = it["alternate_value"]
            hit_cap = False
            stop_reason = "eos"
            out_tok = 40
        else:
            raise ValueError(mode)

        n_in = int(it["spans"]["input_tokens"])
        vis = int(c["expected_visible_prompt_tokens"])
        is_masked = arm == "mask_prose_keep_two"
        gen_rows.append(
            {
                "cell_id": cid,
                "shard_id": c["shard_id"],
                "item_id": c["item_id"],
                "reference_dense_item_id": c["reference_dense_item_id"],
                "table_id": c["table_id"],
                "table_index": c["table_index"],
                "generator_seed": c["generator_seed"],
                "condition": "mid_0",
                "arm": arm,
                "query_tag": c["query_tag"],
                "input_tokens": n_in,
                "question_start": int(it["spans"]["question_start"]),
                "n_masked_tokens": (n_in - vis) if is_masked else 0,
                "n_visible_prompt_tokens": vis,
                "mask_sha256": c["expected_mask_sha256"],
                "enable_thinking": False,
                "assistant_prefix": "",
                "max_new_tokens": 4096,
                "output_tokens": out_tok,
                "generated_token_ids": [1] * out_tok,
                "raw_generation": raw_gen,
                "stop_reason": stop_reason,
                "hit_cap": hit_cap,
                "seed_used": int(c["sampling_seed"]),
                "device": device,
                "prompt_sha256": c["prompt_sha256"],
                "rendered_sha256": c["rendered_sha256"],
                "provenance_binding_sha256": binding_sha,
                "hook_call_counts": {str(l): 20 for l in GLOBAL_LAYERS} if is_masked else {},
                "composed_mask_calls": {str(l): 1 for l in GLOBAL_LAYERS} if is_masked else {},
                "decode_key_select_calls": {str(l): max(1, out_tok - 1) for l in GLOBAL_LAYERS} if is_masked else {},
                "prefill_seconds": 9.0,
                "ttft_seconds": 9.03,
                "decode_seconds": round(out_tok * 0.03, 3),
                "decode_tok_per_s": 33.3,
                "total_seconds": round(9.0 + out_tok * 0.03, 3),
                "memory_measurements": {
                    "cuda_peak_allocated_mb": 5473.0 if is_masked else 5362.0,
                    "cuda_peak_reserved_mb": 7830.0,
                    "process_peak_rss_mb": 7100.0,
                },
            }
        )

        # Synthetic candidate token_logps matching candidate length
        v_len = len(it["value1_token_ids"])
        if c["query_tag"] == "q1":
            v1_lps = ([-0.01] + [-0.0001] * (v_len - 1)) if mode == "correct" else ([-12.0, -0.2] + [-0.0001] * (v_len - 2))
            v2_lps = ([-15.0] + [-0.01] * (v_len - 1)) if mode == "correct" else ([-11.5, -0.3] + [-0.0002] * (v_len - 2))
        else:
            v2_lps = ([-0.01] + [-0.0001] * (v_len - 1)) if mode == "correct" else ([-12.0, -0.2] + [-0.0001] * (v_len - 2))
            v1_lps = ([-15.0] + [-0.01] * (v_len - 1)) if mode == "correct" else ([-11.5, -0.3] + [-0.0002] * (v_len - 2))
        pgaps = compute_candidate_prefix_gaps(v1_token_logps=v1_lps, v2_token_logps=v2_lps)
        cand_rows.append(
            {
                "cell_id": cid,
                "shard_id": c["shard_id"],
                "item_id": c["item_id"],
                "reference_dense_item_id": c["reference_dense_item_id"],
                "table_id": c["table_id"],
                "table_index": c["table_index"],
                "condition": "mid_0",
                "arm": arm,
                "query_tag": c["query_tag"],
                "candidate_score_order": list(c["candidate_score_order"]),
                "mask_sha256": c["expected_mask_sha256"],
                "input_tokens": n_in,
                "prefill_seconds_cand": 9.0,
                "score_seconds_cand": 0.2,
                "total_cand_seconds": 9.2,
                "cuda_peak_allocated_mb": 5472.0 if is_masked else 5362.0,
                "cuda_peak_reserved_mb": 7830.0,
                "hook_call_counts": {str(l): 18 for l in GLOBAL_LAYERS} if is_masked else {},
                "v1": {"token_logps": v1_lps, "sum_logp": round(sum(v1_lps), 8)},
                "v2": {"token_logps": v2_lps, "sum_logp": round(sum(v2_lps), 8)},
                "prefix_gaps": pgaps,
                "device": device,
                "prompt_sha256": c["prompt_sha256"],
                "provenance_binding_sha256": binding_sha,
            }
        )

    resp_p = raw_dir / "responses.jsonl"
    cand_p = raw_dir / "candidate_scores.jsonl"
    resp_p.write_text("".join(json.dumps(r) + "\n" for r in gen_rows), encoding="utf-8")
    cand_p.write_text("".join(json.dumps(r) + "\n" for r in cand_rows), encoding="utf-8")

    man = {
        "schema_version": "retrieval_v3_phase2c1_control_manifest_v1",
        "binding_sha256": binding_sha,
        "binding": binding,
        "scheduled_cells": flat_ids,
        "mask_summary": mask_summary,
    }
    (dest_dir / "run_manifest.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    if not include_only_shard0:
        op_sum = {
            "schema_version": "retrieval_v3_phase2c1_control_operational_summary_v1",
            "binding_sha256": binding_sha,
            "binding": binding,
            "n_cells": len(gen_rows),
            "responses_jsonl_sha256": sha256_file(resp_p),
            "candidate_scores_jsonl_sha256": sha256_file(cand_p),
            "note": "Operational summary only.",
        }
        (dest_dir / "summary.json").write_text(json.dumps(op_sum, indent=2) + "\n", encoding="utf-8")
        _synthetic_shards(dest_dir / "shards", man, gen_rows, cand_rows)
        _synthetic_receipts(dest_dir, pilot_path)
    return {"binding_sha256": binding_sha, "gen_rows": gen_rows, "cand_rows": cand_rows}


def _synthetic_shards(root, man, gen_rows, cand_rows):
    for name, tables in SHARD_TABLE_GROUPS.items():
        d = root / name
        (d / "raw").mkdir(parents=True)
        (d / "run_manifest.json").write_text(json.dumps({**man, "shard": name}))
        info = dict(shard_completed=True, shard=name, tables=list(tables), n_cells=8, binding_sha256=man["binding_sha256"])
        for stem, rows in (("responses", gen_rows), ("candidate_scores", cand_rows)):
            raw = d / "raw" / (stem + ".jsonl")
            raw.write_text("".join(json.dumps(r) + "\n" for r in rows if r["shard_id"] == name))
            info[stem + "_jsonl_sha256"] = sha256_file(raw)
        info["observed_output_tokens_by_arm"] = {
            a: [r["output_tokens"] for r in gen_rows if r["arm"] == a and r["shard_id"] == name] for a in CONTROL_ARMS
        }
        (d / "shard_summary.json").write_text(json.dumps(info))


def _synthetic_receipts(run, pilot):
    jp = run / "journal.json"
    pol = build_locked_control_budget_policy()
    init_or_load_control_journal(jp, run_id="synthetic", policy=pol)
    record_control_billing_baseline(
        jp, baseline_out_path=run / "baseline.json", monthly_total_billed_usd=12.0,
        verified_remaining_promo_usd=15.0, pending_charges_usd=0.0, phase2_prior_usd=1.15,
        overall_v3_prior_usd=1.67, pricing_verified=True, pending_verified=True, rate_usd_per_sec=pol["rate_usd_per_sec"])
    for i, name in enumerate(("pilot", "shard_0", "shard_1")):
        timeout = 720 if i else 450
        gate = evaluate_and_record_control_budget_gate(
            jp, expected_policy=pol, next_job_name=name, next_job_timeout_seconds=timeout,
            next_job_cells_by_arm={a: 4 if i else 0 for a in CONTROL_ARMS},
            remaining_cells_by_arm={a: 4 if i == 2 else 8 for a in CONTROL_ARMS},
            n_remaining_jobs=3-i, include_pilot=i==0)
        jid, _ = record_control_job_start(
            jp, expected_policy=pol, job_name=name, timeout_seconds=timeout,
            timeout_exposure_usd=gate["forecast"]["next_job_timeout_exposure_usd"], n_cells=8 if i else 2)
        receipt = run / "shards" / name / "shard_summary.json" if i else pilot
        finalize_control_job(
            jp, job_id=jid, status="completed", wall_seconds=200, est_wall_usd=.0673,
            artifact_sha256=sha256_file(receipt),
            observed_output_tokens_by_arm=json.loads(receipt.read_text()).get("observed_output_tokens_by_arm"))
        record_control_billing_sync(
            jp, stage=f"phase2c1_control_{name}_post", monthly_total_billed_usd=12+.0673*(i+1),
            verified_remaining_promo_usd=15-.0673*(i+1), pending_charges_usd=0.)
    return jp


class TestPhase2C1Control(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data_root = ROOT / "data/retrieval_v3/phase2b1"
        cls.model_dir = ROOT / "models/LFM3-1.7B"
        cls.tok = AutoTokenizer.from_pretrained(str(cls.model_dir), local_files_only=True, trust_remote_code=True)
        cls.dev_items, cls.dev_prompts, _ = load_phase2b_dataset(cls.data_root / "dev_64k")
        cls.timing_items, cls.timing_prompts, _ = load_phase2b_dataset(cls.data_root / "timing_64k")

    def test_01_alignment_10_pairs_and_parent_hashes(self) -> None:
        audit = build_phase2c1_control_alignment_audit(
            data_root=self.data_root,
            tokenizer=self.tok,
            repo_root=ROOT,
            verify_historical_context_files=True,
        )
        self.assertTrue(audit["all_passed"])
        self.assertEqual(audit["n_pairs_verified"], 10)
        self.assertEqual(audit["n_tables_verified"], 5)

        for row in audit["by_table"]:
            exp = PARENT_PHASE2C1_EXPECTED_MASKS[(row["split"], row["table_id"])]
            self.assertEqual(row["mask_sha256"], exp["mask_sha256"])
            self.assertEqual(row["visible_prompt_tokens"], exp["visible_prompt_tokens"])
            self.assertTrue(row["q1_q2_mask_equal"])
            self.assertTrue(row["q1_q2_query_differs"])
            self.assertEqual(row["retained_id_mismatches_q1"], 0)
            self.assertEqual(row["retained_id_mismatches_q2"], 0)

        # Never pass mid_0 prose to the 1,120-line dense parser
        mid0_t = next(it for it in self.timing_items if it["condition"] == "mid_0" and it["query_tag"] == "q1")
        rend_mid0 = self.tok.apply_chat_template(
            [{"role": "user", "content": self.timing_prompts[mid0_t["item_id"]]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        with self.assertRaises(ValueError):
            build_phase2c_line_mask_spec(
                tokenizer=self.tok, rendered_prompt=rend_mid0, item_meta=mid0_t, arm="mask_all_1118"
            )

        # Never accept relabeled prose metadata pretending to be dense
        relabelled = copy.deepcopy(mid0_t)
        relabelled["condition"] = "mid_1118"
        with self.assertRaises(ValueError):
            build_phase2c_line_mask_spec(
                tokenizer=self.tok, rendered_prompt=rend_mid0, item_meta=relabelled, arm="mask_all_1118"
            )
        # And build_phase2c1_control_mask_spec rejects passing dense as prose
        mid1118_t = next(it for it in self.timing_items if it["condition"] == "mid_1118" and it["query_tag"] == "q1")
        with self.assertRaises(ValueError):
            build_phase2c1_control_mask_spec(
                tokenizer=self.tok,
                prose_prompt_text=self.timing_prompts[mid1118_t["item_id"]],
                prose_item_meta=mid1118_t,
                dense_prompt_text=self.timing_prompts[mid1118_t["item_id"]],
                dense_item_meta=mid1118_t,
            )

    def test_02_corrupt_shifted_indices_mismatched_retained_ids_and_target_inclusion(self) -> None:
        # Synthetic clean 60-token sequence:
        # BOS/header [0, 6), target1 [15, 22), target2 [35, 42), question/template [52, 60)
        dense_ids = list(range(100, 160))
        prose_ids = list(dense_ids)
        # Body non-target tokens differ between prose and dense (prose vs dense distractors)
        target_spans = [[15, 22], [35, 42]]
        bos_span = [0, 6]
        q_start = 52
        target_set = set(range(15, 22)) | set(range(35, 42))
        blocked_ok = sorted(set(range(6, 52)) - target_set)
        for idx in blocked_ok:
            prose_ids[idx] = 900 + idx  # prose body differs from dense body!

        proof = verify_phase2c1_control_retained_tokens(
            prose_ids=prose_ids,
            dense_ids=dense_ids,
            blocked_indices=blocked_ok,
            bos_header_span=bos_span,
            target_line_spans=target_spans,
            question_start=q_start,
        )
        self.assertEqual(proof["n_retained_id_mismatches"], 0)
        self.assertEqual(proof["n_visible_prompt_tokens"], 6 + 7 + 7 + 8)

        # 1. Shifted indices (+1 and -1)
        with self.assertRaises(ValueError):
            verify_phase2c1_control_retained_tokens(
                prose_ids=prose_ids, dense_ids=dense_ids,
                blocked_indices=[i + 1 for i in blocked_ok],
                bos_header_span=bos_span, target_line_spans=target_spans, question_start=q_start,
            )
        with self.assertRaises(ValueError):
            verify_phase2c1_control_retained_tokens(
                prose_ids=prose_ids, dense_ids=dense_ids,
                blocked_indices=[i - 1 for i in blocked_ok],
                bos_header_span=bos_span, target_line_spans=target_spans, question_start=q_start,
            )

        # 2. Corrupt indices: missing one body index, duplicate index, unsorted, out-of-range
        for bad_idx in (
            blocked_ok[:-1],
            blocked_ok + [blocked_ok[-1]],
            list(reversed(blocked_ok)),
            blocked_ok + [99],
        ):
            with self.assertRaises(ValueError):
                verify_phase2c1_control_retained_tokens(
                    prose_ids=prose_ids, dense_ids=dense_ids,
                    blocked_indices=bad_idx,
                    bos_header_span=bos_span, target_line_spans=target_spans, question_start=q_start,
                )

        # 3. Inclusion of either target (target 1 or target 2), BOS/header, or question/template
        for forbidden_tok in (15, 21, 35, 41, 0, 5, 52, 59):
            bad_inc = sorted(set(blocked_ok) | {forbidden_tok})
            with self.assertRaises(ValueError):
                verify_phase2c1_control_retained_tokens(
                    prose_ids=prose_ids, dense_ids=dense_ids,
                    blocked_indices=bad_inc,
                    bos_header_span=bos_span, target_line_spans=target_spans, question_start=q_start,
                )

        # 4. Mismatched retained token ID (same span lengths, single retained ID mutated!)
        for retained_pos in (2, 18, 38, 55):
            mut_prose = list(prose_ids)
            mut_prose[retained_pos] += 1
            with self.assertRaises(ValueError):
                verify_phase2c1_control_retained_tokens(
                    prose_ids=mut_prose, dense_ids=dense_ids,
                    blocked_indices=blocked_ok,
                    bos_header_span=bos_span, target_line_spans=target_spans, question_start=q_start,
                )

    def test_03_future_leakage_rolling_cache_empty_mask_decode_selection_and_teardown(self) -> None:
        model = _make_tiny_lfm3(dtype=torch.bfloat16)
        # seq_len=48 > sliding_window=16, chunk_size=16 -> 3 chunks [0..16), [16..32), [32..48)
        # start_query_pos=42 -> chunk 3 is mixed: 10 body rows [32..42) + 6 query rows [42..48)
        ids = torch.randint(10, 200, (1, 48), dtype=torch.long)
        start_q = 42
        # Keep BOS [0..4), target1 [18..22), target2 [26..30), question [42..48)
        blocked = sorted(set(range(4, start_q)) - set(range(18, 22)) - set(range(26, 30)))
        cands = [("v1", [12, 34, 56, 78, 90]), ("v2", [23, 45, 67, 89, 101])]

        # 3a. Rolling cache boundaries (conv + rolling sliding window + global + mixed chunk body rows)
        for m_idx, force_empty in ((blocked, False), ([], True)):
            chk = verify_phase2c_cache_integrity(
                model=model,
                input_ids=ids,
                start_query_pos=start_q,
                masked_key_indices=m_idx,
                prefill_chunk_size=16,
                target_layers=[1, 3],
                force_active_masked_path=force_empty,
            )
            self.assertTrue(chk["passed"], chk)
            self.assertEqual(chk["n_conv_layers_checked"], 2)
            self.assertEqual(chk["n_sliding_layers_checked"], 1)
            self.assertEqual(chk["n_mixed_body_rows_checked"], 10)  # positions 32..41
            self.assertEqual(chk["prefix_only_max_kv_diff"], 0.0)
            self.assertEqual(chk["prefix_only_max_sliding_kv_diff"], 0.0)
            self.assertEqual(chk["prefix_only_max_conv_diff"], 0.0)
            self.assertEqual(chk["prefix_only_max_logit_diff"], 0.0)
            self.assertEqual(chk["mixed_chunk_max_pre_kv_diff"], 0.0)
            self.assertEqual(chk["mixed_chunk_max_pre_sliding_kv_diff"], 0.0)
            self.assertEqual(chk["mixed_chunk_max_body_hidden_diff"], 0.0)
            self.assertTrue(chk["single_update_per_layer_ok"])

        # 3b. Non-bypass empty restriction parity (mixed chunk + cands + 8 decode steps + reversal)
        par = verify_phase2c_empty_mask_parity(
            model=model,
            input_ids=ids,
            start_query_pos=start_q,
            candidate_seqs=cands,
            decode_steps=8,
            prefill_chunk_size=16,
            max_abs_tol=1e-4,
            target_layers=[1, 3],
        )
        self.assertTrue(par["passed"], par)
        self.assertLessEqual(par["max_prefill_logit_diff"], 1e-4)
        self.assertLessEqual(par["max_decode_step_logit_diff"], 1e-4)
        self.assertTrue(par["all_decode_top1_agree"])
        self.assertLessEqual(par["max_cand_logp_diff_vs_sdpa"], 1e-4)
        self.assertEqual(par["max_cand_order_reversal_diff_baseline"], 0.0)
        self.assertEqual(par["max_cand_order_reversal_diff_empty_mask"], 0.0)
        self.assertEqual(par["decode_key_select_calls"], {1: 8, 3: 8})
        self.assertEqual(par["mixed_chunk_calls"], {1: 1, 3: 1})
        self.assertTrue(par["hooks_restored"])

        # 3c. Future-token leakage test under active mask (mutate tokens 45, 46, 47; check pos 44)
        ids_mut = ids.clone()
        ids_mut[0, 45] = (int(ids[0, 45]) + 5) % 200 + 10
        ids_mut[0, 46] = (int(ids[0, 46]) + 11) % 200 + 10
        ids_mut[0, 47] = (int(ids[0, 47]) + 17) % 200 + 10
        with phase2c_query_kv_mask_context(model, masked_key_indices=blocked, start_query_pos=start_q, target_layers=[1, 3]):
            lg_a = model(input_ids=ids, use_cache=False).logits[0, 44].float()
            lg_b = model(input_ids=ids_mut, use_cache=False).logits[0, 44].float()
        self.assertLessEqual(float((lg_a - lg_b).abs().max().item()), 1e-5)

        # Also verify compose_sdpa_oracle_mask blocks future tokens on absent, bool, and additive masks
        b_vec = torch.zeros(8, dtype=torch.bool)
        b_vec[2:4] = True
        m_none = compose_sdpa_oracle_mask(
            attention_mask=None, abs_positions=[4, 5, 6, 7], k_len=8,
            start_query_pos=6, blocked_key_vec=b_vec, batch_size=1, device=torch.device("cpu"),
        )
        self.assertFalse(bool(m_none[0, 0, 2, 7].item()))  # pos 6 cannot see future pos 7
        self.assertFalse(bool(m_none[0, 0, 2, 2].item()))  # pos 6 cannot see blocked pos 2

        # 3d. Candidate-order reversal under real mask (0.0 diff, preserved cache unmutated)
        with phase2c_query_kv_mask_context(model, masked_key_indices=blocked, start_query_pos=start_q, target_layers=[1, 3]):
            pkv_m, log_m = chunked_prefill_with_cache(model, ids, prefill_chunk_size=16)
            sc12 = score_candidates_from_preserved_cache(
                model=model, past_kv=pkv_m, last_logits=log_m, prompt_len=48,
                candidate_token_seqs=cands, device="cpu",
            )
            sc21 = score_candidates_from_preserved_cache(
                model=model, past_kv=pkv_m, last_logits=log_m, prompt_len=48,
                candidate_token_seqs=list(reversed(cands)), device="cpu",
            )
            self.assertEqual(int(pkv_m.get_seq_length(1)), 48)
            self.assertEqual(int(pkv_m.get_seq_length(3)), 48)
            for lbl in ("v1", "v2"):
                self.assertEqual(sc12[lbl]["token_logps"], sc21[lbl]["token_logps"])

        # 3e. Temporary decode selection (Option A) vs independent float32 eager reference matrix
        model_f32 = _make_tiny_lfm3(dtype=torch.float32)
        dec_toks = torch.tensor([[19, 31, 43, 59, 71]], dtype=torch.long)
        full_ids = torch.cat([ids, dec_toks], dim=1)
        pkv_u_ref, _ = chunked_prefill_with_cache(model_f32, ids, prefill_chunk_size=16)
        u_pre_k1 = pkv_u_ref.layers[1].keys[:, :, :start_q, :].clone()
        del pkv_u_ref

        with phase2c_query_kv_mask_context(model_f32, masked_key_indices=blocked, start_query_pos=start_q, target_layers=[1, 3]) as st_a:
            pkv_a, log_pre = chunked_prefill_with_cache(model_f32, ids, prefill_chunk_size=16)
            opt_logits = [log_pre[0].clone()]
            cur_kv = pkv_a
            for step in range(5):
                out_s = model_f32(
                    input_ids=dec_toks[:, step : step + 1],
                    position_ids=torch.tensor([[48 + step]], dtype=torch.long),
                    past_key_values=cur_kv,
                    use_cache=True,
                )
                cur_kv = out_s.past_key_values
                opt_logits.append(out_s.logits[0, -1].clone())
            # Full KV cache still retains full unmodified pre-question body KV (temporary selection only!)
            self.assertEqual(int(cur_kv.get_seq_length(1)), 53)
            self.assertEqual(int(cur_kv.get_seq_length(3)), 53)
            self.assertTrue(torch.equal(cur_kv.layers[1].keys[:, :, :start_q, :], u_pre_k1))
        self.assertEqual(st_a["decode_key_select_calls"], {1: 5, 3: 5})

        T = int(full_ids.shape[1])
        q_i = torch.arange(T).unsqueeze(1)
        k_i = torch.arange(T).unsqueeze(0)
        b_mask = torch.zeros(T, dtype=torch.bool)
        b_mask[blocked] = True
        ref_vis = (k_i <= q_i) & (~((q_i >= start_q) & b_mask.unsqueeze(0)))
        ref_add = torch.where(ref_vis, 0.0, float("-inf")).unsqueeze(0).unsqueeze(0)
        max_blocked_prob = {1: 0.0, 3: 0.0}
        for li in (1, 3):
            mod = model_f32.model.layers[li].self_attn
            ar = mod.forward.__globals__["apply_rotary_pos_emb"]
            rkv = mod.forward.__globals__["repeat_kv"]

            def _mk_ref(l_idx, m, apply_rot, rep_kv):
                def _rf(hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
                    in_sh = hidden_states.shape[:-1]
                    h_sh = (*in_sh, -1, m.head_dim)
                    q = m.q_norm(m.q_proj(hidden_states).view(*h_sh)).transpose(1, 2)
                    k = m.k_norm(m.k_proj(hidden_states).view(*h_sh)).transpose(1, 2)
                    v = m.v_proj(hidden_states).view(*h_sh).transpose(1, 2)
                    cos, sin = position_embeddings
                    q, k = apply_rot(q, k, cos, sin)
                    kr = rep_kv(k, m.num_key_value_groups)
                    vr = rep_kv(v, m.num_key_value_groups)
                    probs = F.softmax(torch.matmul(q, kr.transpose(2, 3)) * m.scaling + ref_add, dim=-1)
                    max_blocked_prob[l_idx] = max(max_blocked_prob[l_idx], float(probs[:, :, start_q:, blocked].max().item()))
                    attn_o = torch.matmul(probs, vr).transpose(1, 2).contiguous()
                    gate = torch.sigmoid(m.gate_proj(hidden_states)).unsqueeze(-1)
                    return m.o_proj((attn_o * gate).reshape(*in_sh, -1).contiguous()), probs
                return _rf

            mod.forward = _mk_ref(li, mod, ar, rkv)
        try:
            ref_logits = model_f32(input_ids=full_ids, use_cache=False).logits[0].clone()
        finally:
            for li in (1, 3):
                model_f32.model.layers[li].self_attn.__dict__.pop("forward", None)

        self.assertEqual(max_blocked_prob[1], 0.0)
        self.assertEqual(max_blocked_prob[3], 0.0)
        for step_i, lg_opt in enumerate(opt_logits):
            self.assertLessEqual(float((lg_opt - ref_logits[47 + step_i]).abs().max().item()), 1e-4)

        # 3f. Teardown on exceptions
        for li in (1, 3):
            self.assertNotIn("forward", model.model.layers[li].self_attn.__dict__)
        with self.assertRaises(RuntimeError):
            with phase2c_query_kv_mask_context(model, masked_key_indices=blocked, start_query_pos=start_q, target_layers=[1, 3]):
                raise RuntimeError("forced_exception_teardown")
        for li in (1, 3):
            self.assertNotIn("forward", model.model.layers[li].self_attn.__dict__)

    def test_04_paired_schedule_row_verifier_stale_hashes_and_shard_assembly(self) -> None:
        sched = build_phase2c1_control_schedule(self.dev_items)
        self.assertEqual(len(sched), 4)
        flat = [c for _, g in sched for c in g]
        self.assertEqual(len(flat), 16)
        self.assertEqual(len({c["cell_id"] for c in flat}), 16)

        # Verify table-parity alternation, q2 reversal, original query_order, paired seeds & candidate orders
        expected_first_arms = ["baseline_unhooked", "mask_prose_keep_two", "baseline_unhooked", "mask_prose_keep_two"]
        expected_q_orders = [["q1", "q2"], ["q1", "q2"], ["q2", "q1"], ["q2", "q1"]]
        for t_idx, (tid, grp) in enumerate(sched):
            self.assertEqual(grp[0]["query_order"], expected_q_orders[t_idx])
            self.assertEqual([c["query_tag"] for c in grp[:2]], [expected_q_orders[t_idx][0]] * 2)
            self.assertEqual([c["query_tag"] for c in grp[2:]], [expected_q_orders[t_idx][1]] * 2)
            self.assertEqual(grp[0]["arm"], expected_first_arms[t_idx])
            self.assertEqual([c["arm"] for c in grp[2:]], list(reversed([c["arm"] for c in grp[:2]])))
            # Paired arms share exact seed == derive_group_seed(base_group_id, 42) and exact candidate order
            exp_seed = derive_group_seed(grp[0]["base_group_id"], run_seed=42)
            self.assertEqual(grp[0]["sampling_seed"], exp_seed)
            self.assertEqual(grp[0]["sampling_seed"], grp[1]["sampling_seed"])
            self.assertEqual(grp[0]["candidate_score_order"], grp[1]["candidate_score_order"])
            self.assertEqual(grp[2]["candidate_score_order"], grp[3]["candidate_score_order"])

        shards = build_phase2c1_control_shards(sched)
        self.assertEqual(len(shards["shard_0"]), 8)
        self.assertEqual(len(shards["shard_1"]), 8)
        self.assertEqual({c["table_id"] for c in shards["shard_0"]}, {"phase2b1_dev_64k_t000", "phase2b1_dev_64k_t001"})
        self.assertEqual({c["table_id"] for c in shards["shard_1"]}, {"phase2b1_dev_64k_t002", "phase2b1_dev_64k_t003"})

        # Reject corrupted sampling_seed in manifest
        bad_items = copy.deepcopy(self.dev_items)
        for it in bad_items:
            if it["table_id"] == "phase2b1_dev_64k_t000":
                it["sampling_seed"] += 1
        with self.assertRaises(ValueError):
            build_phase2c1_control_schedule(bad_items)

        # Build valid synthetic rows and test all verifier failure modes + 2-shard assembly
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            proto_p = td_p / "retrieval_v3_phase2c1_control.md"
            proto_p.write_text("# Frozen test protocol\n", encoding="utf-8")
            draft_p = td_p / "retrieval_v3_phase2c1_control_DRAFT.md"
            draft_p.write_text("# Draft protocol\n", encoding="utf-8")
            pilot_p = _make_passing_pilot_report(td_p / "pilot.json")

            # Runner refuses DRAFT protocol and missing pilot for scored execution
            with self.assertRaises(ValueError):
                run_phase2c1_control_eval(
                    data_root=self.data_root, model_dir=self.model_dir,
                    protocol_path=draft_p, out_dir=td_p / "out_draft",
                    device="cpu", pilot_report=pilot_p, dry_run=False,
                )
            with self.assertRaises(FileNotFoundError):
                run_phase2c1_control_eval(
                    data_root=self.data_root, model_dir=self.model_dir,
                    protocol_path=proto_p, out_dir=td_p / "out_nopilot",
                    device="cpu", pilot_report=td_p / "missing_pilot.json", dry_run=False,
                )

            cmap = {(c["table_id"], c["arm"], c["query_tag"]): "correct" for c in flat}
            syn = _build_synthetic_assembled_run(
                dest_dir=td_p / "full", protocol_path=proto_p, pilot_path=pilot_p,
                dev_items=self.dev_items, correct_map=cmap, device="cuda",
            )
            cells_by_id = {c["cell_id"]: c for c in flat}
            exp_ids = [c["cell_id"] for c in flat]
            exp_msha = {c["cell_id"]: c["expected_mask_sha256"] for c in flat}
            good_g = syn["gen_rows"]
            good_c = syn["cand_rows"]
            b_sha = syn["binding_sha256"]

            verify_phase2c1_control_eval_rows(
                gen_rows=good_g, cand_rows=good_c, cells_by_id=cells_by_id,
                expected_cell_ids=exp_ids, expected_mask_sha_by_cell=exp_msha,
                expected_binding_sha=b_sha, expected_device="cuda",
            )

            # Find one baseline index and one masked index
            b_idx = next(i for i, r in enumerate(good_g) if r["arm"] == "baseline_unhooked")
            m_idx = next(i for i, r in enumerate(good_g) if r["arm"] == "mask_prose_keep_two")

            bad_gen_cases = [
                good_g[:-1],  # missing cell
                good_g + [good_g[0]],  # duplicate cell
                list(reversed(good_g)),  # wrong order
                [({**r, "provenance_binding_sha256": "stale"} if i == 0 else r) for i, r in enumerate(good_g)],
                [({**r, "prompt_sha256": "stale_prompt"} if i == 0 else r) for i, r in enumerate(good_g)],
                [({**r, "mask_sha256": "wrong_mask"} if i == m_idx else r) for i, r in enumerate(good_g)],
                [({**r, "seed_used": 999} if i == 0 else r) for i, r in enumerate(good_g)],
                [({**r, "hook_call_counts": {"14": 1}} if i == b_idx else r) for i, r in enumerate(good_g)],
                [({**r, "hook_call_counts": {"14": 1}} if i == m_idx else r) for i, r in enumerate(good_g)],
                [({**r, "assistant_prefix": "Answer:"} if i == 0 else r) for i, r in enumerate(good_g)],
                [({**r, "enable_thinking": True} if i == 0 else r) for i, r in enumerate(good_g)],
                [({**r, "condition": "mid_1118"} if i == 0 else r) for i, r in enumerate(good_g)],
                [({**r, "device": "mps"} if i == 0 else r) for i, r in enumerate(good_g)],
                [({**r, "final_answer_correct": 1} if i == 0 else r) for i, r in enumerate(good_g)],
            ]
            for bg in bad_gen_cases:
                with self.assertRaises(ValueError):
                    verify_phase2c1_control_eval_rows(
                        gen_rows=bg, cand_rows=good_c, cells_by_id=cells_by_id,
                        expected_cell_ids=exp_ids, expected_mask_sha_by_cell=exp_msha,
                        expected_binding_sha=b_sha, expected_device="cuda",
                    )

            # Candidate order mismatch & missing cand row
            bad_c_order = copy.deepcopy(good_c)
            bad_c_order[0]["candidate_score_order"] = list(reversed(bad_c_order[0]["candidate_score_order"]))
            for bc in (good_c[:-1], bad_c_order):
                with self.assertRaises(ValueError):
                    verify_phase2c1_control_eval_rows(
                        gen_rows=good_g, cand_rows=bc, cells_by_id=cells_by_id,
                        expected_cell_ids=exp_ids, expected_mask_sha_by_cell=exp_msha,
                        expected_binding_sha=b_sha, expected_device="cuda",
                    )

            # Two-shard assembly test (success + cross-shard mismatch rejection)
            man_doc = json.loads((td_p / "full/run_manifest.json").read_text(encoding="utf-8"))
            sh0_dir = td_p / "shards/shard_0"
            sh1_dir = td_p / "shards/shard_1"
            _synthetic_shards(td_p / "shards", man_doc, good_g, good_c)
            asm = assemble_and_verify_phase2c1_control_shards(
                data_root=self.data_root,
                shard_dirs=[sh0_dir, sh1_dir],
                dest_dir=td_p / "assembled",
                expected_protocol_sha256=sha256_file(proto_p),
                expected_pilot_sha256=sha256_file(pilot_p),
                expected_device="cuda",
            )
            self.assertEqual(asm["n_cells"], 16)
            self.assertTrue((td_p / "assembled/summary.json").is_file())

            # Tamper shard_1 binding -> assembly must refuse
            sh1_man = json.loads((sh1_dir / "run_manifest.json").read_text(encoding="utf-8"))
            sh1_man["binding_sha256"] = "tampered_sha"
            (sh1_dir / "run_manifest.json").write_text(json.dumps(sh1_man), encoding="utf-8")
            with self.assertRaises(ValueError):
                assemble_and_verify_phase2c1_control_shards(
                    data_root=self.data_root,
                    shard_dirs=[sh0_dir, sh1_dir],
                    dest_dir=td_p / "assembled_fail",
                    expected_protocol_sha256=sha256_file(proto_p),
                    expected_pilot_sha256=sha256_file(pilot_p),
                    expected_device="cuda",
                )

    def test_05_all_five_outcomes_and_synthetic_e2e_analysis(self) -> None:
        # 5a. Pure decision-rule boundary checks across all 5 outcomes
        self.assertEqual(
            evaluate_phase2c1_control_decision(
                valid_and_complete=False, invalid_reasons=["budget_stop"],
                baseline_correct=8, masked_correct=8,
                item_wins=0, item_losses=0, item_both_1=8, item_both_0=0,
                tables_improved=0, tables_declined=0, tables_tied=4,
            )["decision"],
            "INVALID_OR_INCOMPLETE",
        )
        self.assertEqual(
            evaluate_phase2c1_control_decision(
                valid_and_complete=True, invalid_reasons=[],
                baseline_correct=6, masked_correct=6,
                item_wins=0, item_losses=0, item_both_1=6, item_both_0=2,
                tables_improved=0, tables_declined=0, tables_tied=4,
            )["decision"],
            "BASELINE_INCONCLUSIVE",
        )
        self.assertEqual(
            evaluate_phase2c1_control_decision(
                valid_and_complete=True, invalid_reasons=[],
                baseline_correct=8, masked_correct=4,
                item_wins=0, item_losses=4, item_both_1=4, item_both_0=0,
                tables_improved=0, tables_declined=3, tables_tied=1,
            )["decision"],
            "SUBSTANTIAL_MASKING_HARM",
        )
        # Boundary: net=-4 but only 2 tables declined -> MIXED (NOT substantial harm!)
        self.assertEqual(
            evaluate_phase2c1_control_decision(
                valid_and_complete=True, invalid_reasons=[],
                baseline_correct=8, masked_correct=4,
                item_wins=0, item_losses=4, item_both_1=4, item_both_0=0,
                tables_improved=0, tables_declined=2, tables_tied=2,
            )["decision"],
            "MIXED",
        )
        self.assertEqual(
            evaluate_phase2c1_control_decision(
                valid_and_complete=True, invalid_reasons=[],
                baseline_correct=8, masked_correct=7,
                item_wins=0, item_losses=1, item_both_1=7, item_both_0=0,
                tables_improved=0, tables_declined=1, tables_tied=3,
            )["decision"],
            "PROSE_RETRIEVAL_PRESERVED",
        )
        self.assertEqual(
            evaluate_phase2c1_control_decision(
                valid_and_complete=True, invalid_reasons=[],
                baseline_correct=7, masked_correct=7,
                item_wins=1, item_losses=1, item_both_1=6, item_both_0=0,
                tables_improved=1, tables_declined=1, tables_tied=2,
            )["decision"],
            "PROSE_RETRIEVAL_PRESERVED",
        )
        # Boundary: baseline=7, masked=6 -> MIXED
        self.assertEqual(
            evaluate_phase2c1_control_decision(
                valid_and_complete=True, invalid_reasons=[],
                baseline_correct=7, masked_correct=6,
                item_wins=0, item_losses=1, item_both_1=6, item_both_0=1,
                tables_improved=0, tables_declined=1, tables_tied=3,
            )["decision"],
            "MIXED",
        )

        # Conditional suffix logp sanity check
        slp = compute_conditional_suffix_logps(
            v1_token_logps=[-1.0, -0.5, -0.1, -0.05],
            v2_token_logps=[-5.0, -2.0, -0.2, -0.1],
            query_tag="q2",
        )
        self.assertAlmostEqual(slp["k1_target_logp"], -5.0, places=6)
        self.assertAlmostEqual(slp["suffix_tok1_end_target_logp"], -2.3, places=6)
        self.assertAlmostEqual(slp["suffix_tok2_end_target_logp"], -0.3, places=6)

        # 5b. Full synthetic end-to-end analyzer runs across ALL 5 outcomes in a temp dir
        tables = [f"phase2b1_dev_64k_t00{i}" for i in range(4)]
        hist_summary = ROOT / "results/retrieval_v3/phase2c1/analysis_summary.json"

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            proto_p = td_p / "retrieval_v3_phase2c1_control.md"
            proto_p.write_text("# Frozen synthetic protocol\n", encoding="utf-8")
            pilot_p = _make_passing_pilot_report(td_p / "pilot_pass.json")

            proto_p.write_text(f"Frozen synthetic protocol\nPilot SHA256 {sha256_file(pilot_p)}\n")
            # Scenario 1: PROSE_RETRIEVAL_PRESERVED (8/8 vs 8/8) + manual diagnostic annotation check
            cmap_pres = {(t, arm, q): "correct" for t in tables for arm in CONTROL_ARMS for q in ("q1", "q2")}
            run1 = td_p / "run_preserved"
            _build_synthetic_assembled_run(
                dest_dir=run1, protocol_path=proto_p, pilot_path=pilot_p,
                dev_items=self.dev_items, correct_map=cmap_pres,
            )
            manual_p = td_p / "manual.json"
            manual_p.write_text(
                json.dumps(
                    {
                        "judgments": [
                            {
                                "cell_id": "phase2b1_dev_64k_t000_mid_0_q1__mask_prose_keep_two",
                                "item_id": "phase2b1_dev_64k_t000_mid_0_q1",
                                "arm": "mask_prose_keep_two",
                                "judgment_label": "missing_text_claim",
                                "manual_note": "Synthetic manual diagnostic check",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            res1 = analyze_phase2c1_control_run(
                data_root=self.data_root, run_dir=run1,
                reports_dir=td_p / "rep_preserved", out_json=td_p / "out_preserved.json",
                protocol_path=proto_p, journal_path=run1 / "journal.json", pilot_report_path=pilot_p,
                historical_phase2c1_summary=hist_summary, manual_annotations_path=manual_p,
            )
            self.assertEqual(res1["decision"]["decision"], "PROSE_RETRIEVAL_PRESERVED")
            self.assertEqual(res1["n_scored_cells"], 16)
            self.assertEqual(res1["n_recomputed_prefix_gaps"], 64)
            self.assertEqual(res1["prefix_gap_mismatches"], 0)
            self.assertTrue(res1["historical_context_only"]["context_only_never_paired_with_fresh_control_arms"])
            self.assertTrue(res1["manual_missing_text_judgments"]["is_manual_diagnostic"])
            self.assertFalse(res1["manual_missing_text_judgments"]["overrides_primary_interpretation"])
            self.assertEqual(res1["manual_missing_text_judgments"]["n_judgments"], 1)
            self.assertTrue(Path(res1["artifacts"]["items_csv"]).is_file())
            self.assertTrue(Path(res1["artifacts"]["tables_csv"]).is_file())
            self.assertTrue(Path(res1["artifacts"]["figure_png"]).is_file())

            # Scenario 2: SUBSTANTIAL_MASKING_HARM (8/8 base vs 1/8 masked; key mentions separated from query_key labels + cap hit)
            cmap_harm = {(t, "baseline_unhooked", q): "correct" for t in tables for q in ("q1", "q2")}
            masked_modes = [
                "correct", "query_key", "clarification_with_key", "cap_hit",
                "query_key", "clarification_with_key", "wrong_alt", "clarification_with_key",
            ]
            for idx, (t, q) in enumerate([(t, q) for t in tables for q in ("q1", "q2")]):
                cmap_harm[(t, "mask_prose_keep_two", q)] = masked_modes[idx]
            run2 = td_p / "run_harm"
            _build_synthetic_assembled_run(
                dest_dir=run2, protocol_path=proto_p, pilot_path=pilot_p,
                dev_items=self.dev_items, correct_map=cmap_harm,
            )
            res2 = analyze_phase2c1_control_run(
                data_root=self.data_root, run_dir=run2,
                reports_dir=td_p / "rep_harm", out_json=td_p / "out_harm.json",
                protocol_path=proto_p, journal_path=run2 / "journal.json", pilot_report_path=pilot_p,
                historical_phase2c1_summary=hist_summary,
            )
            self.assertEqual(res2["decision"]["decision"], "SUBSTANTIAL_MASKING_HARM")
            self.assertEqual(res2["primary_contrast_masked_minus_baseline"]["net_diff"], -7)
            self.assertEqual(res2["primary_contrast_masked_minus_baseline"]["tables_declined"], 4)
            m_arm = res2["by_arm"]["mask_prose_keep_two"]
            # 2 query_key + 3 clarification_with_key = 5 exact key mentions, while only 2 scorer query_key labels!
            self.assertEqual(m_arm["exact_key_mentions"], 5)
            self.assertEqual(m_arm["scorer_query_key_labels"], 2)
            self.assertEqual(m_arm["cap_hits"], 1)

            # Scenario 3: BASELINE_INCONCLUSIVE (6/8 base vs 6/8 masked)
            cmap_inc = {(t, arm, q): "correct" for t in tables for arm in CONTROL_ARMS for q in ("q1", "q2")}
            cmap_inc[(tables[0], "baseline_unhooked", "q1")] = "wrong_alt"
            cmap_inc[(tables[1], "baseline_unhooked", "q2")] = "cap_hit"
            cmap_inc[(tables[0], "mask_prose_keep_two", "q1")] = "wrong_alt"
            cmap_inc[(tables[1], "mask_prose_keep_two", "q2")] = "cap_hit"
            run3 = td_p / "run_inconclusive"
            _build_synthetic_assembled_run(
                dest_dir=run3, protocol_path=proto_p, pilot_path=pilot_p,
                dev_items=self.dev_items, correct_map=cmap_inc,
            )
            res3 = analyze_phase2c1_control_run(
                data_root=self.data_root, run_dir=run3,
                reports_dir=td_p / "rep_inc", out_json=td_p / "out_inc.json",
                protocol_path=proto_p, journal_path=run3 / "journal.json", pilot_report_path=pilot_p,
            )
            self.assertEqual(res3["decision"]["decision"], "BASELINE_INCONCLUSIVE")

            # Scenario 4: MIXED (8/8 base vs 5/8 masked -> net -3)
            cmap_mix = {(t, arm, q): "correct" for t in tables for arm in CONTROL_ARMS for q in ("q1", "q2")}
            for t in tables[:3]:
                cmap_mix[(t, "mask_prose_keep_two", "q2")] = "wrong_alt"
            run4 = td_p / "run_mixed"
            _build_synthetic_assembled_run(
                dest_dir=run4, protocol_path=proto_p, pilot_path=pilot_p,
                dev_items=self.dev_items, correct_map=cmap_mix,
            )
            res4 = analyze_phase2c1_control_run(
                data_root=self.data_root, run_dir=run4,
                reports_dir=td_p / "rep_mix", out_json=td_p / "out_mix.json",
                protocol_path=proto_p, journal_path=run4 / "journal.json", pilot_report_path=pilot_p,
            )
            self.assertEqual(res4["decision"]["decision"], "MIXED")

            # Scenario 5a: INVALID_OR_INCOMPLETE via budget stop flag in journal (even with 16/16 cells)
            j_path = td_p / "stopped_journal.json"
            pol = build_locked_control_budget_policy()
            init_or_load_control_journal(j_path, run_id="syn_stop", policy=pol)
            record_control_billing_baseline(
                j_path, baseline_out_path=td_p / "bl.json",
                monthly_total_billed_usd=12.93, verified_remaining_promo_usd=17.07,
                pending_charges_usd=0.0, phase2_prior_usd=1.15, overall_v3_prior_usd=1.67,
                pricing_verified=True, pending_verified=True, rate_usd_per_sec=pol["rate_usd_per_sec"],
            )
            # Trigger stop with unverified pricing
            evaluate_and_record_control_budget_gate(
                j_path, expected_policy=pol, next_job_name="shard_1",
                next_job_timeout_seconds=720,
                next_job_cells_by_arm={"baseline_unhooked": 4, "mask_prose_keep_two": 4},
                remaining_cells_by_arm={"baseline_unhooked": 4, "mask_prose_keep_two": 4},
                n_remaining_jobs=1, pricing_verified=False,
            )
            res5a = analyze_phase2c1_control_run(
                data_root=self.data_root, run_dir=run1,
                reports_dir=td_p / "rep_inv_stop", out_json=td_p / "out_inv_stop.json",
                protocol_path=proto_p, pilot_report_path=pilot_p, journal_path=j_path,
            )
            self.assertEqual(res5a["decision"]["decision"], "INVALID_OR_INCOMPLETE")
            self.assertTrue(res5a["budget_reconciliation"]["stop_flag"])

            # Scenario 5b: INVALID_OR_INCOMPLETE via incomplete schedule (shard_0 only, 8/16 cells; retains partials!)
            run5b = td_p / "run_partial"
            _build_synthetic_assembled_run(
                dest_dir=run5b, protocol_path=proto_p, pilot_path=pilot_p,
                dev_items=self.dev_items, correct_map=cmap_pres, include_only_shard0=True,
            )
            res5b = analyze_phase2c1_control_run(
                data_root=self.data_root, run_dir=run5b,
                reports_dir=td_p / "rep_inv_part", out_json=td_p / "out_inv_part.json",
                protocol_path=proto_p, pilot_report_path=pilot_p,
            )
            self.assertEqual(res5b["decision"]["decision"], "INVALID_OR_INCOMPLETE")
            self.assertEqual(res5b["n_scored_cells"], 8)
            self.assertTrue(res5b["partial_records_retained"])
            self.assertTrue(Path(res5b["artifacts"]["items_csv"]).is_file())

            # Scenario 5c: INVALID_OR_INCOMPLETE via failed pilot parity check
            bad_pilot_p = td_p / "pilot_fail.json"
            bad_pilot_doc = json.loads(pilot_p.read_text(encoding="utf-8"))
            bad_pilot_doc["checks"]["empty_mask_active_path_parity"]["max_decode_step_logit_diff"] = 0.05
            bad_pilot_p.write_text(json.dumps(bad_pilot_doc), encoding="utf-8")
            run5c = td_p / "run_bad_pilot"
            _build_synthetic_assembled_run(
                dest_dir=run5c, protocol_path=proto_p, pilot_path=bad_pilot_p,
                dev_items=self.dev_items, correct_map=cmap_pres,
            )
            res5c = analyze_phase2c1_control_run(
                data_root=self.data_root, run_dir=run5c,
                reports_dir=td_p / "rep_inv_pilot", out_json=td_p / "out_inv_pilot.json",
                protocol_path=proto_p, pilot_report_path=bad_pilot_p,
            )
            self.assertEqual(res5c["decision"]["decision"], "INVALID_OR_INCOMPLETE")
            self.assertFalse(res5c["pilot_verification"]["all_passed"])

    def test_06_budget_forecast_stops_and_restart_immutability(self) -> None:
        pol = build_locked_control_budget_policy()
        # 6a. Planning forecast fits cleanly inside $0.75 ceiling and timeouts (450s / 720s)
        f_all = compute_phase2c1_control_forecast(
            policy=pol,
            remaining_cells_by_arm={"baseline_unhooked": 8, "mask_prose_keep_two": 8},
            n_remaining_jobs=3,
            next_job_name="pilot",
            next_job_cells_by_arm={"baseline_unhooked": 0, "mask_prose_keep_two": 0},
            next_job_timeout_seconds=450,
            include_pilot=True,
        )
        # 803s eval + 175s pilot + 180s lifecycle = ~1158s raw -> ~1448s w/25% -> ~$0.55 incl $0.06 overhead
        self.assertLessEqual(f_all["forecast_remaining_usd"], 0.75)
        self.assertTrue(f_all["next_job_fits_timeout_with_contingency"])

        # Per-arm max(planning, observed): shorter observed mean does NOT shrink below planning length!
        f_short = compute_phase2c1_control_forecast(
            policy=pol,
            remaining_cells_by_arm={"baseline_unhooked": 4, "mask_prose_keep_two": 4},
            n_remaining_jobs=1,
            next_job_name="shard_1",
            next_job_cells_by_arm={"baseline_unhooked": 4, "mask_prose_keep_two": 4},
            next_job_timeout_seconds=720,
            observed_mean_tokens_by_arm={"baseline_unhooked": 10.0, "mask_prose_keep_two": 25.0},
        )
        self.assertEqual(f_short["effective_output_tokens_by_arm"]["baseline_unhooked"], 23.25)
        self.assertEqual(f_short["effective_output_tokens_by_arm"]["mask_prose_keep_two"], 2089.5)

        # Longer observed masked mean DOES raise forecast AND catches timeout overflow (4096 tok > 720s w/25%)
        f_long = compute_phase2c1_control_forecast(
            policy=pol,
            remaining_cells_by_arm={"baseline_unhooked": 4, "mask_prose_keep_two": 4},
            n_remaining_jobs=1,
            next_job_name="shard_1",
            next_job_cells_by_arm={"baseline_unhooked": 4, "mask_prose_keep_two": 4},
            next_job_timeout_seconds=720,
            observed_mean_tokens_by_arm={"baseline_unhooked": 25.0, "mask_prose_keep_two": 4096.0},
        )
        self.assertEqual(f_long["effective_output_tokens_by_arm"]["mask_prose_keep_two"], 4096.0)
        self.assertFalse(f_long["next_job_fits_timeout_with_contingency"])

        # 6b. Test all ceiling/verification stops & restart immutability
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)

            # Stop on Phase 2 ceiling ($2.75), overall v3 ceiling ($8.25), promo reserve ($4.00), pending charges
            for name, bl_kwargs in (
                ("phase2_cap", {"phase2_prior_usd": 2.30, "overall_v3_prior_usd": 2.80, "verified_remaining_promo_usd": 17.0, "pending_charges_usd": 0.0}),
                ("v3_cap", {"phase2_prior_usd": 1.15, "overall_v3_prior_usd": 7.80, "verified_remaining_promo_usd": 17.0, "pending_charges_usd": 0.0}),
                ("promo_reserve", {"phase2_prior_usd": 1.15, "overall_v3_prior_usd": 1.67, "verified_remaining_promo_usd": 4.20, "pending_charges_usd": 0.0}),
                ("pending_overflow", {"phase2_prior_usd": 1.15, "overall_v3_prior_usd": 1.67, "verified_remaining_promo_usd": 17.0, "pending_charges_usd": 0.40}),
                ("unverified_pricing", {"phase2_prior_usd": 1.15, "overall_v3_prior_usd": 1.67, "verified_remaining_promo_usd": 17.0, "pending_charges_usd": 0.0, "pricing_verified": False}),
                ("unverified_pending", {"phase2_prior_usd": 1.15, "overall_v3_prior_usd": 1.67, "verified_remaining_promo_usd": 17.0, "pending_charges_usd": 0.0, "pending_verified": False}),
            ):
                jp = td_p / f"j_{name}.json"
                init_or_load_control_journal(jp, run_id=f"r_{name}", policy=pol)
                record_control_billing_baseline(
                    jp, baseline_out_path=td_p / f"bl_{name}.json",
                    monthly_total_billed_usd=12.93,
                    verified_remaining_promo_usd=bl_kwargs["verified_remaining_promo_usd"],
                    pending_charges_usd=bl_kwargs["pending_charges_usd"],
                    phase2_prior_usd=bl_kwargs["phase2_prior_usd"],
                    overall_v3_prior_usd=bl_kwargs["overall_v3_prior_usd"],
                    pricing_verified=bl_kwargs.get("pricing_verified", True),
                    pending_verified=bl_kwargs.get("pending_verified", True),
                    rate_usd_per_sec=pol["rate_usd_per_sec"],
                )
                g = evaluate_and_record_control_budget_gate(
                    jp, expected_policy=pol, next_job_name="pilot", next_job_timeout_seconds=450,
                    next_job_cells_by_arm={"baseline_unhooked": 0, "mask_prose_keep_two": 0},
                    remaining_cells_by_arm={"baseline_unhooked": 8, "mask_prose_keep_two": 8},
                    n_remaining_jobs=3, include_pilot=True,
                )
                self.assertFalse(g["allowed"], f"Expected refusal for {name}")
                j_loaded = json.loads(jp.read_text(encoding="utf-8"))
                self.assertTrue(j_loaded["stop_flag"], f"Expected persistent stop_flag for {name}")

            # 6c. Restart immutability: record pilot + failed shard_0 + trigger stop on shard_1 ->
            #     resumed process CANNOT clear stop_flag, alter forecast/timeouts, or lose earlier cost records!
            jp = td_p / "persistent_journal.json"
            init_or_load_control_journal(jp, run_id="run_persist_1", policy=pol)
            record_control_billing_baseline(
                jp, baseline_out_path=td_p / "bl_persist.json",
                monthly_total_billed_usd=12.9322, verified_remaining_promo_usd=17.0678,
                pending_charges_usd=0.0, phase2_prior_usd=1.1503, overall_v3_prior_usd=1.6747,
                pricing_verified=True, pending_verified=True, rate_usd_per_sec=pol["rate_usd_per_sec"],
            )
            g_pilot = evaluate_and_record_control_budget_gate(
                jp, expected_policy=pol, next_job_name="pilot", next_job_timeout_seconds=450,
                next_job_cells_by_arm={"baseline_unhooked": 0, "mask_prose_keep_two": 0},
                remaining_cells_by_arm={"baseline_unhooked": 8, "mask_prose_keep_two": 8},
                n_remaining_jobs=3, include_pilot=True,
            )
            self.assertTrue(g_pilot["allowed"], g_pilot)
            j1, _ = record_control_job_start(
                jp, expected_policy=pol, job_name="pilot", timeout_seconds=450,
                timeout_exposure_usd=g_pilot["forecast"]["next_job_timeout_exposure_usd"], n_cells=2,
            )
            finalize_control_job(jp, job_id=j1, status="completed", wall_seconds=210.0, est_wall_usd=0.0707)
            record_control_billing_sync(
                jp, stage="post_pilot", monthly_total_billed_usd=13.0029,
                verified_remaining_promo_usd=16.9971, pending_charges_usd=0.0,
            )

            # Failed attempt must be counted in cumulative cost!
            j2, _ = record_control_job_start(
                jp, expected_policy=pol, job_name="shard_0", timeout_seconds=720,
                timeout_exposure_usd=0.2624, n_cells=8,
            )
            finalize_control_job(
                jp, job_id=j2, status="failed", wall_seconds=450.0, est_wall_usd=0.45, error="synthetic_oom"
            )
            # Elapsed is now 0.0707 + 0.45 = $0.5207; next shard timeout exposure ($0.2624) -> $0.7831 > $0.75 -> STOP!
            g_stop = evaluate_and_record_control_budget_gate(
                jp, expected_policy=pol, next_job_name="shard_0", next_job_timeout_seconds=720,
                next_job_cells_by_arm={"baseline_unhooked": 4, "mask_prose_keep_two": 4},
                remaining_cells_by_arm={"baseline_unhooked": 8, "mask_prose_keep_two": 8},
                n_remaining_jobs=2, include_pilot=False,
            )
            self.assertFalse(g_stop["allowed"])
            self.assertGreater(g_stop["projected_study_total_usd"], 0.75)

            # Simulate fresh resumed process loading the same journal:
            resumed = init_or_load_control_journal(jp, run_id="run_persist_1", policy=pol)
            self.assertTrue(resumed["stop_flag"])
            self.assertEqual(len(resumed["entries"]), 2)
            self.assertAlmostEqual(resumed["spend_summary"]["entries_total_usd"], 0.5207, places=4)

            # 1. Cannot clear stop_flag on resume!
            g_after_stop = evaluate_and_record_control_budget_gate(
                jp, expected_policy=pol, next_job_name="shard_1", next_job_timeout_seconds=720,
                next_job_cells_by_arm={"baseline_unhooked": 4, "mask_prose_keep_two": 4},
                remaining_cells_by_arm={"baseline_unhooked": 4, "mask_prose_keep_two": 4},
                n_remaining_jobs=1, include_pilot=False,
            )
            self.assertFalse(g_after_stop["allowed"])
            self.assertTrue(g_after_stop["stop_flag_already_active"])
            with self.assertRaises(BudgetStopActiveError):
                record_control_job_start(
                    jp, expected_policy=pol, job_name="shard_1", timeout_seconds=720,
                    timeout_exposure_usd=0.2624, n_cells=8,
                )
            tampered_clear = copy.deepcopy(resumed)
            tampered_clear["stop_flag"] = False
            with self.assertRaises(BudgetStopActiveError):
                save_control_journal(jp, tampered_clear)

            # 2. Cannot change forecast formula, planning lengths, ceiling, or timeouts on resume!
            for mutated_pol in (
                build_locked_control_budget_policy(shard_timeout_seconds=600),
                build_locked_control_budget_policy(study_ceiling_usd=0.70),
                build_locked_control_budget_policy(
                    planning_output_tokens_by_arm={"baseline_unhooked": 23.25, "mask_prose_keep_two": 500.0}
                ),
            ):
                with self.assertRaises(PolicyMutationError):
                    init_or_load_control_journal(jp, run_id="run_persist_1", policy=mutated_pol)
                with self.assertRaises(PolicyMutationError):
                    evaluate_and_record_control_budget_gate(
                        jp, expected_policy=mutated_pol, next_job_name="shard_1",
                        next_job_timeout_seconds=mutated_pol["shard_timeout_seconds"],
                        next_job_cells_by_arm={"baseline_unhooked": 4, "mask_prose_keep_two": 4},
                        remaining_cells_by_arm={"baseline_unhooked": 4, "mask_prose_keep_two": 4},
                        n_remaining_jobs=1,
                    )

            # 3. Cannot lose earlier cost records or billing reconciliations!
            tampered_drop = copy.deepcopy(resumed)
            tampered_drop["entries"] = tampered_drop["entries"][1:]
            with self.assertRaises(ValueError):
                save_control_journal(jp, tampered_drop)
            tampered_rec_drop = copy.deepcopy(resumed)
            tampered_rec_drop["billing_reconciliations"] = []
            with self.assertRaises(ValueError):
                save_control_journal(jp, tampered_rec_drop)

    def test_finalized_cost_and_ceiling(self):
        for invalid in (0.75001, 1., float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                build_locked_control_budget_policy(study_ceiling_usd=invalid)
        with tempfile.TemporaryDirectory() as temp:
            jp = Path(temp) / "budget.json"
            pol = build_locked_control_budget_policy()
            init_or_load_control_journal(jp, run_id="test", policy=pol)
            jid, _ = record_control_job_start(jp, expected_policy=pol, job_name="pilot", timeout_seconds=450,
                                              timeout_exposure_usd=.1715, n_cells=2)
            j = finalize_control_job(jp, job_id=jid, status="completed", wall_seconds=356, est_wall_usd=.12)
            with self.assertRaises(ValueError):
                finalize_control_job(jp, job_id=jid, status="completed", wall_seconds=0, est_wall_usd=0)
            j["entries"][0]["est_wall_usd"] = 0
            with self.assertRaises(ValueError):
                save_control_journal(jp, j)
            self.assertEqual(json.loads(jp.read_text())["spend_summary"]["entries_total_usd"], .12)

    def test_altered_exports_and_required_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            pilot = _make_passing_pilot_report(d / "pilot.json")
            protocol = d / "frozen.md"
            protocol.write_text(f"Pilot SHA256 {sha256_file(pilot)}\n")
            run = d / "run"
            _build_synthetic_assembled_run(dest_dir=run, protocol_path=protocol, pilot_path=pilot,
                dev_items=self.dev_items, correct_map={(it["table_id"], a, it["query_tag"]): "correct"
                                                       for it in self.dev_items for a in CONTROL_ARMS})
            proof = dict(protocol_path=protocol, pilot_report_path=pilot, journal_path=run / "journal.json")
            def analyze(label, kwargs):
                return analyze_phase2c1_control_run(data_root=self.data_root, run_dir=run, reports_dir=d / label,
                                                    out_json=d / (label+".json"), **kwargs)
            for key in proof:
                r = analyze(key, {k:v for k,v in proof.items() if k != key})
                self.assertEqual(r["decision"]["decision"], "INVALID_OR_INCOMPLETE")
            shards = [run / "shards" / sh for sh in SHARD_TABLE_GROUPS]
            for stem in ("responses", "candidate_scores"):
                raw = shards[0] / "raw" / (stem + ".jsonl")
                original = raw.read_bytes()
                rows = [json.loads(l) for l in original.splitlines()]
                for row in rows:
                    if row["arm"] == CONTROL_ARMS[1]:
                        if stem == "responses":
                            row["raw_generation"] = "no answer"
                        else:
                            row["v1"]["token_logps"][0] -= 1
                raw.write_text("".join(json.dumps(row) + "\n" for row in rows))
                with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                    assemble_and_verify_phase2c1_control_shards(data_root=self.data_root, shard_dirs=shards,
                        dest_dir=d / "bad", expected_protocol_sha256=sha256_file(protocol),
                        expected_pilot_sha256=sha256_file(pilot))
                self.assertFalse((d / "bad/summary.json").exists())
                raw.write_bytes(original)
            f = run / "raw/candidate_scores.jsonl"
            rows = list(map(json.loads, f.read_text().splitlines()))
            rows[0]["prefix_gaps"]["k1"]["D_v1_minus_v2"] += 1e-8
            f.write_text("".join(json.dumps(r)+"\n" for r in rows))
            r = analyze("altered", proof)
            self.assertEqual(r["prefix_gap_mismatches"], 1)
            self.assertEqual(r["decision"]["decision"], "INVALID_OR_INCOMPLETE")

    def test_launcher_dependencies_without_site_packages(self):
        import subprocess
        path = ROOT / "scripts/modal_phase2c1_control.py"
        tree = ast.parse(path.read_text())
        entry = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
        imports = [ast.unparse(n) for n in entry.body if isinstance(n, ast.ImportFrom)]
        self.assertTrue(imports)
        subprocess.run([sys.executable, "-I", "-S", "-B", "-c",
                        f"import sys; sys.path.insert(0, {str(ROOT / 'src')!r})\n" + "\n".join(imports)
                        + "\nassert build_locked_control_budget_policy()['study_ceiling_usd'] == 0.75"], check=True)

    def test_07_modal_entrypoint_static_check_and_no_remote_imports(self) -> None:
        # Unit tests MUST NOT import remote services (`modal`)
        self.assertNotIn("modal", sys.modules)

        modal_src_path = ROOT / "scripts/modal_phase2c1_control.py"
        self.assertTrue(modal_src_path.is_file())
        src = modal_src_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(modal_src_path))

        # Verify locked constants via AST
        const_vals: dict[str, object] = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if isinstance(node.value, ast.Constant):
                    const_vals[node.targets[0].id] = node.value.value
        self.assertLessEqual(int(const_vals["PILOT_TIMEOUT_S"]), 450)
        self.assertLessEqual(int(const_vals["SHARD_TIMEOUT_S"]), 720)
        self.assertAlmostEqual(float(const_vals["PROPOSED_STUDY_CEILING_USD"]), 0.75, places=6)
        self.assertIn('modal.App("lfm3-retrieval-v3-phase2c1-control")', src)

        # Verify both remote worker decorators enforce single A10, max_containers=1, min_containers=0, retries=0
        worker_defs = [
            n for n in tree.body
            if isinstance(n, ast.FunctionDef)
            and n.name in ("run_phase2c1_control_pilot_worker", "run_phase2c1_control_shard_worker")
        ]
        self.assertEqual(len(worker_defs), 2)
        for fn in worker_defs:
            self.assertEqual(len(fn.decorator_list), 1)
            dec = fn.decorator_list[0]
            self.assertIsInstance(dec, ast.Call)
            kw = {k.arg: k.value for k in dec.keywords if k.arg is not None}
            self.assertEqual(kw["gpu"].value, "A10")
            self.assertEqual(kw["max_containers"].value, 1)
            self.assertEqual(kw["min_containers"].value, 0)
            self.assertEqual(kw["retries"].value, 0)


if __name__ == "__main__":
    unittest.main()
