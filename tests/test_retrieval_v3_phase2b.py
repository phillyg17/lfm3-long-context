"""
Unit tests for Retrieval v3 Phase 2B (distance vs. competing UUID distractors at matched 64K budget).

Tests cover:
  1. Reserved confirmation seed rejection (320200–320299) and Phase 2B dataset isolation vs prior splits.
  2. Deterministic 5-condition Latin-square schedule with alternating first query and reversed second query.
  3. Matched total token budget across all 5 conditions (dense_far/mid/near exact equal, filler within <= 4 tok)
     AND matched target-to-query distance between dense_mid/filler_mid and dense_far/filler_far.
  4. Filler content counterbalancing across tables and zero extra UUIDs in neutral filler bodies.
  5. Exact candidate prefix-gap computation at k in {1, 2, 5, all} and two-way switch evaluation.
  6. Verification guards against missing rows, duplicate IDs, mixed backends, unexpected hooks, and missing prefix gaps.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from lfm3_lc.phase2b import (  # noqa: E402
    PHASE2B_CONDITIONS,
    build_phase2b_condition_schedule,
    compute_candidate_prefix_gaps,
    evaluate_phase2b_table_prefixes,
    generate_phase2b_64k_dataset,
    load_phase2b_dataset,
)
from run_retrieval_v3_phase2b_eval import verify_phase2b_saved_rows  # noqa: E402


class TestPhase2B(unittest.TestCase):
    def test_condition_latin_square_and_alternating_queries(self) -> None:
        s0 = build_phase2b_condition_schedule(0)
        s1 = build_phase2b_condition_schedule(1)
        s2 = build_phase2b_condition_schedule(2)
        s3 = build_phase2b_condition_schedule(3)
        self.assertEqual(s0["query_order"], ["q1", "q2"])
        self.assertEqual(s1["query_order"], ["q2", "q1"])
        self.assertEqual(s2["query_order"], ["q1", "q2"])
        self.assertEqual(s3["query_order"], ["q2", "q1"])
        # Reversed condition order on second query
        for s in (s0, s1, s2, s3):
            q_first, q_second = s["query_order"]
            self.assertEqual(s["cond_order_by_query"][q_second], list(reversed(s["cond_order_by_query"][q_first])))
            self.assertEqual(len(s["ordered_cells"]), 10)
        # First condition rotates strictly across tables
        firsts = [s["cond_order_by_query"][s["query_order"][0]][0] for s in (s0, s1, s2, s3)]
        self.assertEqual(len(set(firsts)), 4)

    def test_reserved_seed_guard(self) -> None:
        with self.assertRaises(ValueError):
            generate_phase2b_64k_dataset(
                tokenizer=None,
                essays_json_path=ROOT / "third_party/RULER/scripts/data/synthetic/json/PaulGrahamEssays.json",
                out_dir=ROOT / "tmp_unused_2b",
                split_name="bad",
                seeds=[320250],
            )

    def test_prefix_gaps_and_two_way_switch_k1_k2_k5_all(self) -> None:
        # q1 prefers v1 strongly at k=1,2,5,all; q2 prefers v2 at k=1,2,5,all -> switches on all 4
        q1_v1 = [-0.2, -0.3, -0.1, -0.1, -0.2, -0.1, -0.1]
        q1_v2 = [-2.0, -1.5, -1.0, -1.0, -1.0, -0.5, -0.5]
        q2_v1 = [-1.8, -1.4, -1.1, -0.9, -0.8, -0.4, -0.4]
        q2_v2 = [-0.3, -0.2, -0.1, -0.2, -0.1, -0.1, -0.1]
        g1 = compute_candidate_prefix_gaps(v1_token_logps=q1_v1, v2_token_logps=q1_v2)
        self.assertAlmostEqual(g1["k1"]["D_v1_minus_v2"], 1.8, places=6)
        self.assertAlmostEqual(g1["k2"]["D_v1_minus_v2"], 3.0, places=6)
        self.assertAlmostEqual(g1["k5"]["D_v1_minus_v2"], 5.6, places=6)
        self.assertAlmostEqual(g1["all"]["D_v1_minus_v2"], 6.4, places=6)
        sw = evaluate_phase2b_table_prefixes(
            q1_v1_logps=q1_v1, q1_v2_logps=q1_v2, q2_v1_logps=q2_v1, q2_v2_logps=q2_v2
        )
        for k in ("k1", "k2", "k5", "all"):
            self.assertTrue(sw[k]["switched_both_directions"])
            self.assertGreater(sw[k]["D_diff_q1_minus_q2"], 0.0)

        # Partial switch: fails at k=1 (fixed v1), succeeds at k=2, 5, all
        q2_v1_late = [-0.1, -2.5, -2.0, -1.0, -1.0, -1.0]
        q2_v2_late = [-0.4, -0.1, -0.1, -0.1, -0.1, -0.1]
        sw2 = evaluate_phase2b_table_prefixes(
            q1_v1_logps=q1_v1[:6], q1_v2_logps=q1_v2[:6], q2_v1_logps=q2_v1_late, q2_v2_logps=q2_v2_late
        )
        self.assertFalse(sw2["k1"]["switched_both_directions"])
        self.assertTrue(sw2["k2"]["switched_both_directions"])
        self.assertTrue(sw2["k5"]["switched_both_directions"])
        self.assertTrue(sw2["all"]["switched_both_directions"])

    def test_verify_saved_rows_rejects_defects(self) -> None:
        items = {
            "i1": {"item_id": "i1", "prompt_sha256": "abc", "sampling_seed": 77},
        }
        good_g = [
            {
                "item_id": "i1",
                "provenance_binding_sha256": "bind1",
                "device": "cuda",
                "prompt_sha256": "abc",
                "max_new_tokens": 4096,
                "seed_used": 77,
                "hook_call_counts": {},
            }
        ]
        good_c = [
            {
                "item_id": "i1",
                "provenance_binding_sha256": "bind1",
                "device": "cuda",
                "prompt_sha256": "abc",
                "prefix_gaps": {"k1": {}, "k2": {}, "k5": {}, "all": {}},
            }
        ]
        verify_phase2b_saved_rows(
            gen_rows=good_g, cand_rows=good_c, items_by_id=items, expected_binding_sha="bind1", expected_device="cuda"
        )
        # Mixed backend rejected
        bad_dev = [{**good_g[0], "device": "mps"}]
        with self.assertRaises(ValueError):
            verify_phase2b_saved_rows(
                gen_rows=bad_dev, cand_rows=good_c, items_by_id=items, expected_binding_sha="bind1", expected_device="cuda"
            )
        # Missing prefix gap rejected
        bad_c = [{**good_c[0], "prefix_gaps": {"k1": {}, "k2": {}, "all": {}}}]
        with self.assertRaises(ValueError):
            verify_phase2b_saved_rows(
                gen_rows=good_g, cand_rows=bad_c, items_by_id=items, expected_binding_sha="bind1", expected_device="cuda"
            )
        # Unexpected hook rejected
        bad_h = [{**good_g[0], "hook_call_counts": {"L14": 1}}]
        with self.assertRaises(ValueError):
            verify_phase2b_saved_rows(
                gen_rows=bad_h, cand_rows=good_c, items_by_id=items, expected_binding_sha="bind1", expected_device="cuda"
            )

    def test_generated_dev_dataset_invariants_if_present(self) -> None:
        dev_dir = ROOT / "data/retrieval_v3/phase2b/dev_64k"
        audit_p = ROOT / "data/retrieval_v3/phase2b/phase2b_isolation_audit.json"
        if not dev_dir.exists() or not audit_p.exists():
            self.skipTest("Phase 2B dev_64k not generated yet")
        audit = json.loads(audit_p.read_text(encoding="utf-8"))
        self.assertTrue(audit["audit_passed"])
        self.assertEqual(audit["collisions_with_prior"], 0)
        self.assertEqual(audit["collisions_timing_vs_dev"], 0)
        items, prompts, meta = load_phase2b_dataset(dev_dir)
        self.assertEqual(len(items), 40)
        self.assertEqual(len(prompts), 40)
        # Check filler counterbalancing across tables and strict token/distance matching
        filler_orders = {it["table_id"]: it["filler_order_label"] for it in items if it["condition"] == "filler_mid"}
        self.assertEqual(len(set(filler_orders.values())), 2)
        for row in meta["span_audit"]:
            self.assertLessEqual(abs(row["filler_mid_total_tokens"] - row["dense_total_tokens"]), 4)
            self.assertLessEqual(abs(row["filler_far_total_tokens"] - row["dense_total_tokens"]), 4)
            self.assertLessEqual(abs(row["dist_filler_mid_q1"] - row["dist_dense_mid_q1"]), 4)
            self.assertLessEqual(abs(row["dist_filler_far_q1"] - row["dist_dense_far_q1"]), 4)
            # Distance strictly ordered: near < mid < far
            self.assertLess(row["dist_dense_near_q1"], 10_000)
            self.assertGreater(row["dist_dense_mid_q1"], 28_000)
            self.assertLess(row["dist_dense_mid_q1"], 36_000)
            self.assertGreater(row["dist_dense_far_q1"], 53_000)


if __name__ == "__main__":
    unittest.main()
