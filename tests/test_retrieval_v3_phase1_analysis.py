"""Unit tests for Retrieval v3 Phase 1 analysis, censoring bounds, and Probe v2 invariants."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_retrieval_v3_phase1 as p1a
import run_retrieval_v3_probe_v2 as pv2


class TestRetrievalV3Phase1Analysis(unittest.TestCase):
    def test_ab_counterfactual_switch_vs_identity_and_censoring_bounds(self) -> None:
        # 4 synthetic groups:
        # g0: switches from orig_r1 -> orig_r75 (follows physical row 1)
        # g1: returns orig_r1 in both A and B (follows identity, NOT position)
        # g2: switches from orig_r75 -> orig_r1 (follows physical row 75 control)
        # g3: A matches orig_r1, B hits cap (unresolved pair compatible with row-1 switch)
        def _row(g: str, v: str, ext: str | None, hit_cap: bool = False) -> dict:
            return {
                "base_group_id": g,
                "variant": v,
                "arm": "baseline",
                "extracted_uuid": ext,
                "response_mode": "cap_hit_unclosed" if hit_cap else "explicit_answer",
                "uuid_source_kind": "none" if ext is None else "first_value",
                "uuid_base_identity": "none" if ext is None else "orig_row1_val",
                "hit_cap": hit_cap,
                "cap1024_hit_cap": hit_cap,
                "final_answer_correct": 0,
                "_orig_row1_value": f"{g}-r1",
                "_orig_row75_value": f"{g}-r75",
                "_target_value": f"{g}-tgt",
            }

        rows = [
            _row("g0", "A", "g0-r1"),
            _row("g0", "B", "g0-r75"),
            _row("g1", "A", "g1-r1"),
            _row("g1", "B", "g1-r1"),
            _row("g2", "A", "g2-r75"),
            _row("g2", "B", "g2-r1"),
            _row("g3", "A", "g3-r1"),
            _row("g3", "B", None, hit_cap=True),
        ]
        res = p1a.analyze_ab_counterfactual(rows, arm="baseline", explicit_only=False)
        self.assertEqual(res["n_groups"], 4)
        self.assertEqual(res["follow_current_first_and_switched"]["count"], 1)
        self.assertEqual(res["follow_current_first_and_switched"]["groups"], ["g0"])
        self.assertEqual(res["follow_current_row75_and_switched_control"]["count"], 1)
        self.assertEqual(res["follow_current_row75_and_switched_control"]["groups"], ["g2"])
        self.assertEqual(res["same_uuid_twice"]["orig_row1_val"], 1)
        self.assertEqual(res["censoring"]["lower_bound_observed_switches"], 1)
        self.assertEqual(res["censoring"]["upper_bound_compatible_unresolved"], 2)
        self.assertFalse(res["censoring"]["exceeds_25pct_cap_threshold"])  # 1/8 = 12.5%

    def test_operational_summary_rejects_live_score_keys(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_ok = Path(td) / "ok.json"
            p_ok.write_text(json.dumps({"n_pairs": 4, "operational_by_arm": {"baseline": {"cap_hits": 0}}}))
            p1a.check_operational_summary_no_scores(p_ok)

            p_bad = Path(td) / "bad.json"
            p_bad.write_text(json.dumps({"operational_by_arm": {"baseline": {"final_answer_correct": 1}}}))
            with self.assertRaises(ValueError):
                p1a.check_operational_summary_no_scores(p_bad)

    def test_probe_v2_uuid_pool_excludes_template_and_question_tokens(self) -> None:
        # Tokens 0..1: header; row 1 key [2,4), val [5,7); row 2 (target) key [8,10), val [11,13);
        # row 3 (pos75) key [14,16), val [17,19); question tokens [19,22)
        layout = {
            "rows": [
                [[2, 4], [5, 7]],
                [[8, 10], [11, 13]],
                [[14, 16], [17, 19]],
            ],
            "question_start": 19,
            "landmarks": {
                "first": 1,
                "position75": 3,
                "target": 2,
                "original_first": 3,
                "original75": 1,
            },
        }
        # Put HUGE logits on header (pos 0), template punctuation (pos 4), and question (pos 20).
        # Target key/val peak at pos 8 (logit 5.0), distractor UUID peak at pos 5 (logit 3.0).
        rot = torch.zeros((1, 22), dtype=torch.float32)
        nope = torch.zeros((1, 22), dtype=torch.float32)
        rot[0, 0] = 50.0   # BOS/header
        rot[0, 4] = 40.0   # template token
        rot[0, 20] = 45.0  # question token
        rot[0, 8] = 3.0
        nope[0, 8] = 2.0   # target key = 5.0
        rot[0, 5] = 1.0
        nope[0, 5] = 2.0   # first value = 3.0
        rot[0, 11] = 2.5
        nope[0, 11] = 1.5  # target value = 4.0
        total = rot + nope

        out = pv2.measure_uuid(total, rot, nope, layout)[0]
        comp_any = out["comparisons"]["any"]
        # Must ignore positions 0, 4, 20 completely!
        self.assertEqual(comp_any["target"]["pos"], 8)
        self.assertEqual(comp_any["competitor"]["pos"], 5)
        self.assertAlmostEqual(comp_any["margin"]["total"], 2.0, places=5)
        self.assertAlmostEqual(comp_any["margin"]["rot"], 2.0, places=5)
        self.assertAlmostEqual(comp_any["margin"]["nope"], 0.0, places=5)
        self.assertEqual(comp_any["target_rank"], 1)
        # Softmax mass MUST use full causal denominator (so mass is tiny because of pos 0 = 50.0)
        self.assertLess(comp_any["target_mass"], 1e-6)


if __name__ == "__main__":
    unittest.main()
