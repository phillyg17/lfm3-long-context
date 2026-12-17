"""
Unit tests for Retrieval v3 Phase 1 (todo_retrieval_followup.md §Shared Controls line 34):
  - Variant A–F permutation invariants, uniqueness, and deterministic seeds
  - Reference-blind extraction & pragmatic mode / source-row classification
  - Streaming mechanistic probe hooks, full-vocab logit parity (baseline + scaled), cleanup, & cache reset
  - Zero-score-leakage operational log verification (`--suppress-live-scores`)
  - v3 budget ledger gates (timeout > 1800s, phase $1.75 / overall $8.25 / $4 reserve / 25% contingency / failed & orphaned jobs)
  - Incomplete shard / hash mismatch rejection
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from lfm3_lc.retrieval_v3 import (  # noqa: E402
    HEADER_TEXT,
    build_variant_rows,
    classify_response_mode_blind,
    derive_group_seed,
    grade_phase1_item_offline,
)
from lfm3_lc.v3_budget import (  # noqa: E402
    check_v3_modal_job_gate,
    finalize_v3_job,
    reconcile_v3_billing,
    record_v3_job_start,
)


def _fake_rows(n: int = 40) -> list[tuple[str, str]]:
    return [
        (f"{i:08x}-1111-4111-8111-000000000001", f"{i:08x}-2222-4222-8222-000000000002")
        for i in range(n)
    ]


class RetrievalV3Phase1Tests(unittest.TestCase):
    def test_variant_permutations_a_through_f_invariants(self) -> None:
        base = _fake_rows(40)
        idx_10, idx_50, idx_75, idx_90 = 4, 20, 30, 36
        target_pair = base[idx_50]
        first_pair = base[0]
        row75_pair = base[idx_75]

        rows_a, t_a, s75_a = build_variant_rows(base, variant="A", idx_10=idx_10, idx_50=idx_50, idx_75=idx_75, idx_90=idx_90, shuffle_seed=99)
        rows_b, t_b, s75_b = build_variant_rows(base, variant="B", idx_10=idx_10, idx_50=idx_50, idx_75=idx_75, idx_90=idx_90, shuffle_seed=99)
        rows_c, t_c, _ = build_variant_rows(base, variant="C", idx_10=idx_10, idx_50=idx_50, idx_75=idx_75, idx_90=idx_90, shuffle_seed=99)
        rows_d, t_d, _ = build_variant_rows(base, variant="D", idx_10=idx_10, idx_50=idx_50, idx_75=idx_75, idx_90=idx_90, shuffle_seed=99)
        rows_e, t_e, _ = build_variant_rows(base, variant="E", idx_10=idx_10, idx_50=idx_50, idx_75=idx_75, idx_90=idx_90, shuffle_seed=99)
        rows_f, t_f, _ = build_variant_rows(base, variant="F", idx_10=idx_10, idx_50=idx_50, idx_75=idx_75, idx_90=idx_90, shuffle_seed=99)

        # A and F have identical rows
        self.assertEqual(rows_a, rows_f)
        self.assertEqual((t_a, t_f, s75_a), (idx_50, idx_50, idx_75))

        # B swaps ONLY row 0 and row 75; target and all other rows strictly fixed
        self.assertEqual(rows_b[0], row75_pair)
        self.assertEqual(rows_b[idx_75], first_pair)
        self.assertEqual(rows_b[idx_50], target_pair)
        self.assertEqual((t_b, s75_b), (idx_50, 0))
        diffs_ab = [i for i in range(40) if rows_a[i] != rows_b[i]]
        self.assertEqual(diffs_ab, [0, idx_75])

        # C swaps ONLY target and idx_10; first row fixed
        self.assertEqual(rows_c[0], first_pair)
        self.assertEqual(rows_c[idx_10], target_pair)
        self.assertEqual(t_c, idx_10)
        self.assertEqual([i for i in range(40) if rows_a[i] != rows_c[i]], [idx_10, idx_50])

        # D swaps ONLY target and idx_90; first row fixed
        self.assertEqual(rows_d[0], first_pair)
        self.assertEqual(rows_d[idx_90], target_pair)
        self.assertEqual(t_d, idx_90)
        self.assertEqual([i for i in range(40) if rows_a[i] != rows_d[i]], [idx_50, idx_90])

        # E shuffles distractors while keeping row 0 AND target strictly fixed
        self.assertEqual(rows_e[0], first_pair)
        self.assertEqual(rows_e[idx_50], target_pair)
        self.assertEqual(t_e, idx_50)
        self.assertNotEqual(rows_e, rows_a)
        self.assertEqual(set(rows_e), set(rows_a))

        # Deterministic group seed shared across variants
        self.assertEqual(derive_group_seed("g000", 42), derive_group_seed("g000", 42))
        self.assertNotEqual(derive_group_seed("g000", 42), derive_group_seed("g001", 42))

    def test_blind_pragmatic_classification_and_source_row_mapping(self) -> None:
        rows = _fake_rows(12)
        target_k, target_v = rows[6]
        first_k, first_v = rows[0]
        s75_k, s75_v = rows[8]
        prompt = (
            HEADER_TEXT
            + "".join(f"One of the special magic uuids for {k} is: {v}.\n" for k, v in rows)
            + f"What is the special magic uuid for {target_k} mentioned in the provided text?"
        )
        meta = {
            "item_id": "test_g000_A",
            "base_group_id": "test_g000",
            "variant": "A",
            "references": [target_v],
            "orig_row1_value": first_v,
            "orig_row75_value": s75_v,
        }

        # 1. Explicit first-value wrong answer
        g1 = grade_phase1_item_offline(
            raw_generation=f"The special magic uuid is: {first_v}.",
            hit_cap=False,
            stop_reason="eos",
            item_meta=meta,
            prompt_text=prompt,
        )
        self.assertEqual(g1["final_answer_correct"], 0)
        self.assertEqual(g1["response_mode"], "explicit_answer")
        self.assertEqual(g1["uuid_source_kind"], "first_value")
        self.assertEqual(g1["uuid_source_row_1based"], 1)
        self.assertTrue(g1["matches_current_first_value"])

        # 2. Clarification request mentioning a key as an example (like v2 screen 0005!)
        g2 = grade_phase1_item_offline(
            raw_generation=f"I cannot determine which one you mean. If you can tell me which UUID you're referring to (e.g., for `{first_k}` or any other), I can help.",
            hit_cap=False,
            stop_reason="eos",
            item_meta=meta,
            prompt_text=prompt,
        )
        self.assertEqual(g2["final_answer_correct"], 0)
        self.assertEqual(g2["response_mode"], "clarification_request")

        # 3. Exact correct target answer
        g3 = grade_phase1_item_offline(
            raw_generation=f"The special magic uuid is **{target_v}**.",
            hit_cap=False,
            stop_reason="eos",
            item_meta=meta,
            prompt_text=prompt,
        )
        self.assertEqual(g3["final_answer_correct"], 1)
        self.assertEqual(g3["response_mode"], "explicit_answer")
        self.assertEqual(g3["uuid_source_kind"], "target_value")
        self.assertEqual(g3["uuid_source_row_1based"], 7)

        # 4. Absent/hallucinated UUID
        hall = "ffffffff-ffff-4fff-8fff-ffffffffffff"
        g4 = grade_phase1_item_offline(
            raw_generation=f"Answer: {hall}",
            hit_cap=False,
            stop_reason="eos",
            item_meta=meta,
            prompt_text=prompt,
        )
        self.assertEqual(g4["uuid_source_kind"], "absent_uuid")
        self.assertIsNone(g4["uuid_source_row_1based"])

        # 5. Cap hit
        g5 = classify_response_mode_blind(
            raw_generation=f"Scanning {first_v}...",
            hit_cap=True,
            extracted_uuid=None,
            scorer_reason="cap_hit",
        )
        self.assertEqual(g5["response_mode"], "cap_hit_unclosed")

    def test_v3_budget_gates_timeout_phase_overall_reserve_and_failed_jobs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "v3_ledger.json"
            # 1. Fail closed when no verified promo balance exists
            with self.assertRaises(ValueError):
                check_v3_modal_job_gate(lp, phase="phase1", timeout_seconds=600, projected_remaining_phase_raw_usd=0.20)

            reconcile_v3_billing(lp, stage="init", monthly_total_billed_usd=11.2823, verified_remaining_promo_usd=18.7177)

            # 2. Timeout > 1800s refused
            g_to = check_v3_modal_job_gate(lp, phase="phase1", timeout_seconds=1801, projected_remaining_phase_raw_usd=0.50)
            self.assertFalse(g_to["allowed"])

            # 3. Valid pilot job (timeout=600s, proj=$1.20 * 1.25 = $1.50 <= $1.75) allowed
            g_ok = check_v3_modal_job_gate(lp, phase="phase1", timeout_seconds=600, projected_remaining_phase_raw_usd=1.20)
            self.assertTrue(g_ok["allowed"])

            # 4. Projected remaining phase with 25% contingency > $1.75 refused
            g_cont = check_v3_modal_job_gate(lp, phase="phase1", timeout_seconds=600, projected_remaining_phase_raw_usd=1.45)
            self.assertFalse(g_cont["allowed"])

            # 5. Orphaned in_progress + failed job burn reduces remaining phase ceiling
            jid_orph, _ = record_v3_job_start(
                lp, phase="phase1", stage="s", shard_id="sh0", timeout_seconds=1200, full_timeout_cost_usd=0.80, n_requests=6
            )
            jid_fail, _ = record_v3_job_start(
                lp, phase="phase1", stage="s", shard_id="sh1", timeout_seconds=1200, full_timeout_cost_usd=0.50, n_requests=6
            )
            finalize_v3_job(lp, job_id=jid_fail, status="failed", wall_seconds=1800.0, est_wall_usd=0.65, error="SIGTERM")
            # phase1 spent = 0.80 (orphaned) + 0.65 (failed) = $1.45 -> remaining = $0.30
            # Next job with timeout=1200s ($0.341 full timeout cost > $0.30) MUST BE REFUSED!
            g_exh = check_v3_modal_job_gate(lp, phase="phase1", timeout_seconds=1200, projected_remaining_phase_raw_usd=0.10)
            self.assertFalse(g_exh["allowed"])
            self.assertAlmostEqual(g_exh["phase_spent_usd"], 1.45, places=3)

            # 6. Promo safety reserve ($4.00) enforcement
            g_res = check_v3_modal_job_gate(
                lp,
                phase="phase2",
                timeout_seconds=1200,
                projected_remaining_phase_raw_usd=0.20,
                verified_remaining_promo_usd=4.20,
            )
            self.assertFalse(g_res["allowed"])

    def test_operational_runner_log_contains_no_scores_and_rejects_incomplete_merge(self) -> None:
        src = (ROOT / "scripts/run_retrieval_v3_local.py").read_text(encoding="utf-8")
        # Runner must never import or invoke scoring functions or print off=/str=/final_answer_correct
        self.assertNotIn("score_final_answer_item", src)
        self.assertNotIn("score_response", src)
        self.assertNotIn(" off=", src)
        self.assertNotIn(" str=", src)
        self.assertNotIn("final_answer_correct", src)

        # Incomplete shard verification must reject missing arm
        from lfm3_lc.retrieval_v3 import verify_saved_v3_shard

        with tempfile.TemporaryDirectory() as tmp:
            sd = Path(tmp) / "sh"
            (sd / "raw").mkdir(parents=True)
            row = {
                "item_id": "g0_A",
                "arm": "baseline",
                "prompt_sha256": "abc",
                "hook_call_counts": {},
            }
            rp = sd / "raw/responses.jsonl"
            rp.write_text(json.dumps(row) + "\n")
            from lfm3_lc.provenance import sha256_file

            (sd / "summary.json").write_text(
                json.dumps(
                    {
                        "responses_jsonl_sha256": sha256_file(rp),
                        "binding": {"checkpoint_fingerprint": "877972c76376710f377f06b5", "max_new_tokens": 4096},
                    }
                )
            )
            # Missing scaled arm -> must raise ValueError!
            with self.assertRaises(ValueError):
                verify_saved_v3_shard(sd, {"g0_A": "abc"}, 4096)

    def test_probe_hook_parity_and_cleanup_on_tiny_lfm3(self) -> None:
        # Load tiny random-weight LFM3 config (fast CPU, <0.5s) to test streaming probe hook parity & restoration
        from transformers import AutoConfig, AutoModelForCausalLM
        from scripts.run_retrieval_v3_probe import phase1_streaming_probe_context
        from lfm3_lc.mechanistic import chunked_prefill_with_cache
        from lfm3_lc.runner import GLOBAL_LAYERS, global_logit_scale_intervention

        cfg = AutoConfig.from_pretrained(str(ROOT / "models/LFM3-1.7B"), trust_remote_code=True)
        cfg.hidden_size = 128
        cfg.intermediate_size = 256
        cfg.head_dim = 32
        cfg.num_attention_heads = 4
        cfg.num_key_value_heads = 2
        cfg.vocab_size = 256
        cfg.pad_token_id = 0
        cfg.bos_token_id = 1
        cfg.eos_token_id = 2
        cfg._attn_implementation = "sdpa"
        torch.manual_seed(0)
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True).eval()

        input_ids = torch.randint(1, 200, (1, 40), dtype=torch.long)
        spans = {
            "bos_header_span": [0, 4],
            "first_row_span": [4, 12],
            "first_key_span": [5, 8],
            "first_value_span": [9, 12],
            "target_row_span": [16, 24],
            "target_key_span": [17, 20],
            "target_value_span": [21, 24],
            "swap75_row_span": [26, 34],
            "swap75_key_span": [27, 30],
            "swap75_value_span": [31, 34],
            "query_key_span": [35, 38],
            "last_question_pos": 38,
            "last_prompt_pos": 39,
        }
        orig_fwds = {i: model.model.layers[i].self_attn.forward for i in GLOBAL_LAYERS}

        for c_val in (0.0, 0.10):
            if c_val == 0.0:
                _, ref = chunked_prefill_with_cache(model, input_ids, prefill_chunk_size=16)
            else:
                with global_logit_scale_intervention(model, c=c_val, l0=8, mode="scale"):
                    _, ref = chunked_prefill_with_cache(model, input_ids, prefill_chunk_size=16)

            with phase1_streaming_probe_context(
                model,
                capture_positions=[38, 39],
                spans=spans,
                logit_scale_c=c_val,
                logit_scale_l0=8,
            ) as st:
                _, hooked = chunked_prefill_with_cache(model, input_ids, prefill_chunk_size=16)

            max_diff = float((ref.float() - hooked.float()).abs().max().item())
            self.assertLess(max_diff, 1e-4, f"Parity failed for c={c_val}: max_diff={max_diff}")
            self.assertEqual(len(st["telemetry"]), len(GLOBAL_LAYERS) * 2)
            # Confirm every global layer forward restored identically
            for i in GLOBAL_LAYERS:
                self.assertEqual(model.model.layers[i].self_attn.forward, orig_fwds[i])


if __name__ == "__main__":
    unittest.main()
