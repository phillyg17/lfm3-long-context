"""
Comprehensive hermetic pipeline unit tests for Retrieval v3 Phase 2B.1 (`todo_retrieval_phase2b1.md` §§2-3).

Covers:
  1. Priority-aware offline grading:
       - Correct target at `requested_row_1based == 1` (`mid_0`/`far_0`/`mid_structured`) takes
         strict priority over `first_value` label (never misclassified as first-row error).
       - Key echo, cap hit, alternate value, malformed non-hex ID, and exact structured non-hex
         value/key lookup in `mid_structured` (validating 4 hex UUIDs & 1,120 lines).
       - Distinguishing gold mention followed by explicit wrong answer vs. cap vs. absent final.
  2. Runner verification guards: missing cells, duplicate IDs, stale bindings, mixed backends,
     seed mismatches, candidate order mismatches, execution order divergence, and unexpected hooks.
  3. Score-blind operational log check (`check_operational_summary_no_scores`).
  4. 25%-contingency remaining-work budget gate (pass, fail with 25% contingency, fail on unposted).
  5. Predeclared Phase 2B.1 replication & middle density trend decision rule (replicated+trend,
     replicated without trend, reversal > +1 fails trend, failed far replication).
  6. Real tiny-`Lfm3ForCausalLM` end-to-end verification of:
       - Preserved-cache candidate scoring non-mutation & order-reversal invariance (`0.0` diff),
       - Layer-14-style global-layer streaming probe full-vocab logit parity (`<= 1e-4`, top-1 match),
         all-record-value (including non-hex) margin computation, and guaranteed hook teardown.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_retrieval_v3_phase1 as p1_an  # noqa: E402
from lfm3_lc.mechanistic import chunked_prefill_with_cache  # noqa: E402
from lfm3_lc.phase1b import (  # noqa: E402
    score_candidates_from_preserved_cache,
    score_single_candidate_independent_prefill,
)
from lfm3_lc.phase2b import load_phase2b_dataset  # noqa: E402
from lfm3_lc.phase2b1 import (  # noqa: E402
    build_phase2b1_manifest_schedule,
    check_phase2b1_budget_gate,
    evaluate_phase2b1_decision,
    grade_phase2b1_item_offline,
    phase2b1_layer14_probe_context,
    verify_phase2b1_layer14_parity,
)
from run_retrieval_v3_phase2b1_eval import verify_phase2b1_saved_rows  # noqa: E402
from run_retrieval_v3_phase2b1_probe import verify_phase2b1_probe_rows  # noqa: E402


def _make_tiny_lfm3():
    cfg = AutoConfig.from_pretrained(str(ROOT / "models/LFM3-1.7B"), local_files_only=True, trust_remote_code=True)
    cfg.vocab_size = 256
    cfg.pad_token_id = 0
    cfg.bos_token_id = 1
    cfg.eos_token_id = 2
    cfg.max_position_embeddings = 512
    cfg.hidden_size = 64
    cfg.intermediate_size = 128
    cfg.num_hidden_layers = 4
    cfg.num_attention_heads = 4
    cfg.num_key_value_heads = 2
    cfg.head_dim = 16
    cfg.layer_types = ["conv", "sliding_attention", "full_attention", "conv"]
    cfg.tie_word_embeddings = True
    torch.manual_seed(7)
    model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True).eval()
    return model


class TestPhase2B1Pipeline(unittest.TestCase):
    def test_priority_scoring_and_structured_nonhex_detection(self) -> None:
        dev_dir = ROOT / "data/retrieval_v3/phase2b1/dev_64k"
        if not dev_dir.exists():
            self.skipTest("Phase 2B.1 dev_64k absent")
        items, prompts, _ = load_phase2b_dataset(dev_dir)

        # Find a mid_structured item where requested_row_1based == 1 (first valid UUID IS target!)
        it_s = next(x for x in items if x["condition"] == "mid_structured" and x["requested_row_1based"] == 1)
        p_s = prompts[it_s["item_id"]]
        gold = it_s["references"][0]
        alt = it_s["alternate_value"]
        qkey = it_s["target_key"]

        # 1. Correct target at requested_row_1based == 1 MUST be target_value, NOT first_value_error
        g_ok = grade_phase2b1_item_offline(
            raw_generation=gold, hit_cap=False, stop_reason="eos", item_meta=it_s, prompt_text=p_s
        )
        self.assertEqual(g_ok["final_answer_correct"], 1)
        self.assertEqual(g_ok["source_kind"], "target_value")
        self.assertTrue(g_ok["is_first_valid_row_target"])
        self.assertFalse(g_ok["first_value_error"])

        # 2. Alternate value
        g_alt = grade_phase2b1_item_offline(
            raw_generation=alt, hit_cap=False, stop_reason="eos", item_meta=it_s, prompt_text=p_s
        )
        self.assertEqual(g_alt["final_answer_correct"], 0)
        self.assertEqual(g_alt["source_kind"], "alternate_value")
        self.assertTrue(g_alt["alternate_value_error"])

        # 3. Key echo
        g_key = grade_phase2b1_item_offline(
            raw_generation=qkey, hit_cap=False, stop_reason="eos", item_meta=it_s, prompt_text=p_s
        )
        self.assertEqual(g_key["final_answer_correct"], 0)
        self.assertEqual(g_key["source_kind"], "query_key")
        self.assertTrue(g_key["key_echo_error"])

        # 4. Exact non-hex structured record value copy detected separately!
        # Grab first non-hex line from mid_structured prompt
        from lfm3_lc.phase2b1 import parse_all_prompt_records

        recs = parse_all_prompt_records(p_s)
        nonhex_rec = next(r for r in recs if not r["is_valid_hex_uuid"])
        g_nh = grade_phase2b1_item_offline(
            raw_generation=f"The magic uuid is {nonhex_rec['value']}.",
            hit_cap=False,
            stop_reason="eos",
            item_meta=it_s,
            prompt_text=p_s,
        )
        self.assertEqual(g_nh["final_answer_correct"], 0)
        self.assertEqual(g_nh["source_kind"], "structured_nonhex_value")
        self.assertTrue(g_nh["structured_nonhex_copy_error"])
        self.assertEqual(g_nh["source_row_1based"], nonhex_rec["record_index_1based"])

        # 5. Malformed non-hex ID (absent from prompt)
        g_mal = grade_phase2b1_item_offline(
            raw_generation="The answer is zzzzzzzz-zzzz-zzzz-zzzz-zzzzzzzzzzzz.",
            hit_cap=False,
            stop_reason="eos",
            item_meta=it_s,
            prompt_text=p_s,
        )
        self.assertEqual(g_mal["final_answer_correct"], 0)
        self.assertEqual(g_mal["source_kind"], "malformed_nonhex_id")
        self.assertTrue(g_mal["malformed_or_absent_id_error"])

        # 6. Distinguish gold mention followed by explicit wrong vs. cap vs. absent final
        it_d = next(x for x in items if x["condition"] == "mid_1118" and x["requested_row_1based"] > 1)
        p_d = prompts[it_d["item_id"]]
        g_d_gold = it_d["references"][0]
        g_d_first = it_d["current_first_value"]

        m_exp = grade_phase2b1_item_offline(
            raw_generation=f"I saw {g_d_gold} earlier, but final answer: {g_d_first}",
            hit_cap=False, stop_reason="eos", item_meta=it_d, prompt_text=p_d,
        )
        self.assertTrue(m_exp["gold_mention_then_explicit_wrong"])
        self.assertFalse(m_exp["gold_mention_then_cap"])
        self.assertFalse(m_exp["gold_mention_then_absent_final"])
        self.assertTrue(m_exp["first_value_error"])

        m_cap = grade_phase2b1_item_offline(
            raw_generation=f"Listing rows... {g_d_gold} ... still listing",
            hit_cap=True, stop_reason="length", item_meta=it_d, prompt_text=p_d,
        )
        self.assertTrue(m_cap["gold_mention_then_cap"])
        self.assertFalse(m_cap["gold_mention_then_explicit_wrong"])
        self.assertFalse(m_cap["gold_mention_then_absent_final"])

        m_abs = grade_phase2b1_item_offline(
            raw_generation=f"Wait I noticed {g_d_gold} inside the list.</think>Could you clarify which UUID you want?",
            hit_cap=False, stop_reason="eos", item_meta=it_d, prompt_text=p_d,
        )
        self.assertTrue(m_abs["gold_mention_then_absent_final"])
        self.assertFalse(m_abs["gold_mention_then_explicit_wrong"])
        self.assertFalse(m_abs["gold_mention_then_cap"])

        # 7. Unresolved multi-UUID conflict list from scorer handled cleanly without AttributeError
        m_conf = grade_phase2b1_item_offline(
            raw_generation=f"Possible values: {g_d_gold} and {g_d_first}",
            hit_cap=False, stop_reason="eos", item_meta=it_d, prompt_text=p_d,
        )
        self.assertEqual(m_conf["final_answer_correct"], 0)
        self.assertEqual(m_conf["source_kind"], "unresolved_conflict_multi_uuid")
        self.assertEqual(m_conf["response_mode"], "unresolved_conflict")

    def test_verify_saved_rows_rejects_defects_and_order_drift(self) -> None:
        items = {
            "i1": {"item_id": "i1", "prompt_sha256": "h1", "sampling_seed": 11, "candidate_score_order": ["v1", "v2"]},
            "i2": {"item_id": "i2", "prompt_sha256": "h2", "sampling_seed": 11, "candidate_score_order": ["v2", "v1"]},
        }
        good_g = [
            {"item_id": "i1", "provenance_binding_sha256": "b", "device": "cuda", "prompt_sha256": "h1", "max_new_tokens": 4096, "seed_used": 11, "hook_call_counts": {}},
            {"item_id": "i2", "provenance_binding_sha256": "b", "device": "cuda", "prompt_sha256": "h2", "max_new_tokens": 4096, "seed_used": 11, "hook_call_counts": {}},
        ]
        good_c = [
            {"item_id": "i1", "provenance_binding_sha256": "b", "device": "cuda", "prompt_sha256": "h1", "candidate_score_order": ["v1", "v2"], "prefix_gaps": {"k1": {}, "k2": {}, "k5": {}, "all": {}}},
            {"item_id": "i2", "provenance_binding_sha256": "b", "device": "cuda", "prompt_sha256": "h2", "candidate_score_order": ["v2", "v1"], "prefix_gaps": {"k1": {}, "k2": {}, "k5": {}, "all": {}}},
        ]
        verify_phase2b1_saved_rows(
            gen_rows=good_g, cand_rows=good_c, items_by_id=items,
            expected_schedule_ids=["i1", "i2"], expected_binding_sha="b", expected_device="cuda",
        )
        # Missing cell
        with self.assertRaises(ValueError):
            verify_phase2b1_saved_rows(
                gen_rows=good_g[:1], cand_rows=good_c, items_by_id=items,
                expected_schedule_ids=["i1", "i2"], expected_binding_sha="b", expected_device="cuda",
            )
        # Duplicate ID
        with self.assertRaises(ValueError):
            verify_phase2b1_saved_rows(
                gen_rows=[good_g[0], good_g[0]], cand_rows=good_c, items_by_id=items,
                expected_schedule_ids=["i1", "i2"], expected_binding_sha="b", expected_device="cuda",
            )
        # Stale binding
        with self.assertRaises(ValueError):
            verify_phase2b1_saved_rows(
                gen_rows=[{**good_g[0], "provenance_binding_sha256": "stale"}, good_g[1]], cand_rows=good_c,
                items_by_id=items, expected_schedule_ids=["i1", "i2"], expected_binding_sha="b", expected_device="cuda",
            )
        # Seed mismatch
        with self.assertRaises(ValueError):
            verify_phase2b1_saved_rows(
                gen_rows=[{**good_g[0], "seed_used": 999}, good_g[1]], cand_rows=good_c,
                items_by_id=items, expected_schedule_ids=["i1", "i2"], expected_binding_sha="b", expected_device="cuda",
            )
        # Order divergence (swapped i2 before i1)
        with self.assertRaises(ValueError):
            verify_phase2b1_saved_rows(
                gen_rows=[good_g[1], good_g[0]], cand_rows=good_c,
                items_by_id=items, expected_schedule_ids=["i1", "i2"], expected_binding_sha="b", expected_device="cuda",
            )
        # Candidate order mismatch
        with self.assertRaises(ValueError):
            verify_phase2b1_saved_rows(
                gen_rows=good_g, cand_rows=[{**good_c[0], "candidate_score_order": ["v2", "v1"]}, good_c[1]],
                items_by_id=items, expected_schedule_ids=["i1", "i2"], expected_binding_sha="b", expected_device="cuda",
            )
        # Mixed backend
        with self.assertRaises(ValueError):
            verify_phase2b1_saved_rows(
                gen_rows=[{**good_g[0], "device": "mps"}, good_g[1]], cand_rows=good_c,
                items_by_id=items, expected_schedule_ids=["i1", "i2"], expected_binding_sha="b", expected_device="cuda",
            )
        # Unexpected hooks
        with self.assertRaises(ValueError):
            verify_phase2b1_saved_rows(
                gen_rows=[{**good_g[0], "hook_call_counts": {"14": 1}}, good_g[1]], cand_rows=good_c,
                items_by_id=items, expected_schedule_ids=["i1", "i2"], expected_binding_sha="b", expected_device="cuda",
            )

        # Probe row verifier checks
        good_p = [
            {
                "item_id": "i1", "provenance_binding_sha256": "bp", "device": "cuda", "prompt_sha256": "h1",
                "frozen_layer14_last_question": {"mean_req_value_mass": 0.1},
                "frozen_layer14_last_prompt": {"mean_req_value_mass": 0.1},
            },
            {
                "item_id": "i2", "provenance_binding_sha256": "bp", "device": "cuda", "prompt_sha256": "h2",
                "frozen_layer14_last_question": {"mean_req_value_mass": 0.1},
                "frozen_layer14_last_prompt": {"mean_req_value_mass": 0.1},
            },
        ]
        verify_phase2b1_probe_rows(
            probe_rows=good_p, items_by_id=items, expected_schedule_ids=["i1", "i2"],
            expected_binding_sha="bp", expected_device="cuda",
        )
        with self.assertRaises(ValueError):
            verify_phase2b1_probe_rows(
                probe_rows=good_p[:1], items_by_id=items, expected_schedule_ids=["i1", "i2"],
                expected_binding_sha="bp", expected_device="cuda",
            )
        with self.assertRaises(ValueError):
            verify_phase2b1_probe_rows(
                probe_rows=[{**good_p[0], "provenance_binding_sha256": "stale"}, good_p[1]], items_by_id=items,
                expected_schedule_ids=["i1", "i2"], expected_binding_sha="bp", expected_device="cuda",
            )
        with self.assertRaises(ValueError):
            verify_phase2b1_probe_rows(
                probe_rows=[good_p[1], good_p[0]], items_by_id=items,
                expected_schedule_ids=["i1", "i2"], expected_binding_sha="bp", expected_device="cuda",
            )

    def test_budget_gate_25pct_contingency_and_unposted(self) -> None:
        g_ok = check_phase2b1_budget_gate(
            authorized_limit_usd=1.25, all_in_usd_per_hr=1.10, elapsed_pod_seconds=600.0,
            projected_remaining_work_seconds=2000.0, export_buffer_seconds=180.0, shutdown_buffer_seconds=60.0,
            contingency_factor=1.25, unposted_charges_usd=0.0,
        )
        # 600 + 2000*1.25 + 240 = 3340s -> 3340/3600 * 1.10 = $1.0206 <= $1.25
        self.assertTrue(g_ok["allowed"])
        self.assertAlmostEqual(g_ok["projected_total_usd"], 1.0206, places=3)

        # Exceeds limit when 25% contingency pushes over $1.25
        g_no = check_phase2b1_budget_gate(
            authorized_limit_usd=1.25, all_in_usd_per_hr=1.10, elapsed_pod_seconds=600.0,
            projected_remaining_work_seconds=2700.0, export_buffer_seconds=180.0, shutdown_buffer_seconds=60.0,
            contingency_factor=1.25, unposted_charges_usd=0.0,
        )
        self.assertFalse(g_no["allowed"])

        # Fails when unposted charges consume headroom
        g_unp = check_phase2b1_budget_gate(
            authorized_limit_usd=1.25, all_in_usd_per_hr=1.10, elapsed_pod_seconds=600.0,
            projected_remaining_work_seconds=2000.0, unposted_charges_usd=0.30,
        )
        self.assertFalse(g_unp["allowed"])

    def test_decision_rule_replication_and_density_trend(self) -> None:
        d1 = evaluate_phase2b1_decision(
            correct_by_cond={"mid_0": 8, "mid_140": 6, "mid_280": 4, "mid_560": 1, "mid_1118": 0, "mid_structured": 7, "far_0": 8, "far_1118": 0},
            mid_tables_improved=4, far_tables_improved=4,
        )
        self.assertTrue(d1["contrast_replicated"])
        self.assertTrue(d1["density_trend_supportive"])
        self.assertEqual(d1["decision"], "REPLICATED_WITH_SUPPORTIVE_DENSITY_TREND")
        self.assertEqual(d1["structured_control_profile"], "closer_to_prose_mid_0")

        # Reversal > +1 fails supportive trend even with 3 decreases
        d2 = evaluate_phase2b1_decision(
            correct_by_cond={"mid_0": 8, "mid_140": 4, "mid_280": 6, "mid_560": 2, "mid_1118": 0, "mid_structured": 1, "far_0": 7, "far_1118": 1},
            mid_tables_improved=4, far_tables_improved=3,
        )
        self.assertTrue(d2["contrast_replicated"])
        self.assertFalse(d2["density_trend_supportive"])
        self.assertEqual(len(d2["reversals"]), 1)
        self.assertEqual(d2["structured_control_profile"], "closer_to_dense_mid_1118")

        # Far replication fails (< 3 tables improved) -> replication fails overall
        d3 = evaluate_phase2b1_decision(
            correct_by_cond={"mid_0": 8, "mid_140": 6, "mid_280": 4, "mid_560": 2, "mid_1118": 0, "mid_structured": 4, "far_0": 4, "far_1118": 0},
            mid_tables_improved=4, far_tables_improved=2,
        )
        self.assertFalse(d3["contrast_replicated"])
        self.assertEqual(d3["decision"], "REPLICATION_FAILED_RETAIN_BASELINE")

    def test_operational_summary_blindness_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_ok = Path(td) / "ok.json"
            p_ok.write_text(json.dumps({"n_prompts": 64, "total_generation_seconds": 500.0}), encoding="utf-8")
            p1_an.check_operational_summary_no_scores(p_ok)
            p_bad = Path(td) / "bad.json"
            p_bad.write_text(json.dumps({"n_prompts": 64, "final_answer_correct": 8}), encoding="utf-8")
            with self.assertRaises(ValueError):
                p1_an.check_operational_summary_no_scores(p_bad)

    def test_tiny_lfm3_candidate_cache_and_layer_probe_parity_and_teardown(self) -> None:
        model = _make_tiny_lfm3()
        ids = torch.randint(10, 200, (1, 40), dtype=torch.long)
        pkv, last_logits = chunked_prefill_with_cache(model, ids, prefill_chunk_size=16)

        # Candidate order reversal & non-mutation of shared cache
        v1 = [12, 34, 56, 78, 90, 101]
        v2 = [23, 45, 67, 89, 91, 102]
        sc12 = score_candidates_from_preserved_cache(
            model=model, past_kv=pkv, last_logits=last_logits, prompt_len=40,
            candidate_token_seqs=[("v1", v1), ("v2", v2)], device="cpu",
        )
        sc21 = score_candidates_from_preserved_cache(
            model=model, past_kv=pkv, last_logits=last_logits, prompt_len=40,
            candidate_token_seqs=[("v2", v2), ("v1", v1)], device="cpu",
        )
        for k in ("v1", "v2"):
            for a, b in zip(sc12[k]["token_logps"], sc21[k]["token_logps"]):
                self.assertAlmostEqual(a, b, places=6)
        ind_v1 = score_single_candidate_independent_prefill(
            model=model, prompt_ids=ids, candidate_ids=v1, prefill_chunk_size=16
        )
        ind_v2 = score_single_candidate_independent_prefill(
            model=model, prompt_ids=ids, candidate_ids=v2, prefill_chunk_size=16
        )
        for a, b in zip(sc12["v1"]["token_logps"], ind_v1["token_logps"]):
            self.assertAlmostEqual(a, b, places=5)
        for a, b in zip(sc12["v2"]["token_logps"], ind_v2["token_logps"]):
            self.assertAlmostEqual(a, b, places=5)

        # Streaming global-layer probe parity & hook teardown on layer 2 (tiny model's full_attention layer)
        layout = {
            "item_id": "tiny",
            "input_tokens": 40,
            "bos_header_span": [0, 3],
            "final_question_span": [30, 38],
            "query_key_span": [32, 35],
            "question_start": 30,
            "last_question_pos": 37,
            "last_prompt_pos": 39,
            "requested_record_index": 1,
            "alternate_record_index": 2,
            "n_records": 3,
            "n_competitor_records": 2,
            "records": [
                {"record_index_1based": 1, "is_valid_hex_uuid": True, "key_span": [4, 7], "value_span": [8, 11]},
                {"record_index_1based": 2, "is_valid_hex_uuid": True, "key_span": [12, 15], "value_span": [16, 19]},
                {"record_index_1based": 3, "is_valid_hex_uuid": False, "key_span": [20, 23], "value_span": [24, 27]},
            ],
        }
        par = verify_phase2b1_layer14_parity(
            model=model, input_ids=ids, layout=layout, capture_positions=[37, 39],
            prefill_chunk_size=16, max_abs_tol=1e-4, target_layer=2,
        )
        self.assertTrue(par["passed"])
        self.assertLessEqual(par["max_abs_diff"], 1e-4)
        self.assertTrue(par["top1_agree"])
        self.assertTrue(par["hooks_restored"])
        self.assertEqual(par["n_captured_positions"], 2)

        # Direct probe telemetry check: verifies all 3 records (including non-hex rec 3) enter competitor stats
        with phase2b1_layer14_probe_context(model, capture_positions=[37, 39], layout=layout, target_layer=2) as st:
            chunked_prefill_with_cache(model, ids, prefill_chunk_size=16)
        self.assertEqual(set(st["telemetry"].keys()), {37, 39})
        t37 = st["telemetry"][37]
        self.assertEqual(len(t37), 4)
        for h_row in t37:
            self.assertGreater(h_row["req_val_mass"], 0.0)
            self.assertGreater(h_row["comp_val_pool_mass"], h_row["alt_val_mass"])
            self.assertLessEqual(h_row["req_val_mass"] + h_row["comp_val_pool_mass"], 1.0 + 1e-6)
            self.assertLessEqual(h_row["req_minus_max_comp_val"]["total"], h_row["req_minus_alt_val"]["total"] + 1e-5)
            self.assertIn(h_row["req_minus_max_comp_val"]["competitor_record_index"], (2, 3))


if __name__ == "__main__":
    unittest.main()
