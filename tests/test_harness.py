"""Focused correctness & provenance regression fixtures (todo.md §5)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from lfm3_lc.provenance import sha256_json, validate_paired_runs, validate_response_rows
from lfm3_lc.scoring import detect_repetition, parse_lfm3_output, score_response


class ScoringFixtureTests(unittest.TestCase):
    def test_ruler_partial_credit_and_case_insensitivity(self):
        res = score_response(
            "Let me check.\n</think>\nThe magic numbers are 1111, 2222, and 9999.",
            task="niah_multivalue",
            references=["1111", "2222", "3333", "4444"],
            thinking_requested=True,
            template_opened_think=True,
            hit_cap=False,
            stop_reason="eos",
            track="ruler",
        )
        self.assertTrue(res["thinking_opened"])
        self.assertTrue(res["thinking_closed"])
        self.assertAlmostEqual(res["grader_score"], 0.5)
        self.assertAlmostEqual(res["primary_score"], 0.5)
        self.assertAlmostEqual(res["strict_completion_score"], 0.5)

    def test_qa_string_match_part_alias(self):
        res = score_response(
            "Reasoning.</think>The capital is PARIS.",
            task="qa_1",
            references=["City of Light", "Paris"],
            thinking_requested=True,
            template_opened_think=True,
            hit_cap=False,
            stop_reason="eos",
            track="ruler",
        )
        self.assertEqual(res["grader_score"], 1.0)

    def test_cap_hit_but_correct_official_vs_custom_strict(self):
        raw = "Found it.</think>The answer is 739184 and now I will ramble forever..."
        r_official = score_response(
            raw,
            task="niah_single_1",
            references=["739184"],
            thinking_requested=True,
            template_opened_think=True,
            hit_cap=True,
            stop_reason="length",
            track="ruler",
        )
        # Official RULER keeps grader credit; strict_completion_score drops to 0.0
        self.assertEqual(r_official["grader_score"], 1.0)
        self.assertEqual(r_official["primary_score"], 1.0)
        self.assertEqual(r_official["strict_completion_score"], 0.0)

        r_custom = score_response(
            raw,
            task="custom_niah",
            references=["739184"],
            thinking_requested=True,
            template_opened_think=True,
            hit_cap=True,
            stop_reason="length",
            track="custom",
        )
        # Custom strict policy zeroes primary_score while preserving grader_score=1.0
        self.assertEqual(r_custom["grader_score"], 1.0)
        self.assertEqual(r_custom["primary_score"], 0.0)

    def test_unclosed_thinking_never_grades_reasoning_text(self):
        # Answer appears inside unclosed <think> only -> must score 0!
        res = score_response(
            "I see the magic number 739184 in the text, let me double check...",
            task="niah_single_1",
            references=["739184"],
            thinking_requested=True,
            template_opened_think=True,
            hit_cap=True,
            stop_reason="length",
            track="ruler",
        )
        self.assertTrue(res["thinking_opened"])
        self.assertFalse(res["thinking_closed"])
        self.assertFalse(res["has_final_answer"])
        self.assertEqual(res["final_text"], "")
        self.assertEqual(res["grader_score"], 0.0)
        self.assertEqual(res["primary_score"], 0.0)

    def test_thinking_off_no_false_unclosed_and_spurious_think_detected(self):
        # Normal thinking=off output has no </think> and MUST NOT be flagged unclosed
        p_clean = parse_lfm3_output("739184", thinking_requested=False, template_opened_think=False)
        self.assertFalse(p_clean.thinking_opened)
        self.assertTrue(p_clean.thinking_closed)
        self.assertFalse(p_clean.spurious_think_tag)
        self.assertEqual(p_clean.final_text, "739184")

        # Model disobeys thinking=off and opens an unclosed <think>
        p_disobey = parse_lfm3_output("<think>hmm 739184", thinking_requested=False, template_opened_think=False)
        self.assertTrue(p_disobey.thinking_opened)
        self.assertFalse(p_disobey.thinking_closed)
        self.assertTrue(p_disobey.spurious_think_tag)
        self.assertEqual(p_disobey.final_text, "")

    def test_empty_and_missing_evidence_controls(self):
        r_empty = score_response(
            "",
            task="custom_niah",
            references=["739184"],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=False,
            stop_reason="eos",
            track="custom",
        )
        self.assertEqual(r_empty["primary_score"], 0.0)
        self.assertEqual(r_empty["parse_error"], "empty_final_text")

        r_nf = score_response(
            "Checked everything.</think>NOT_FOUND",
            task="custom_missing",
            references=[],
            thinking_requested=True,
            template_opened_think=True,
            hit_cap=False,
            stop_reason="eos",
            track="custom",
            expect_missing=True,
        )
        self.assertEqual(r_nf["primary_score"], 1.0)

    def test_repetition_detector(self):
        loop = ("the magic number might be somewhere else so let us keep checking again " * 6)
        self.assertTrue(detect_repetition(loop)["repetition_flag"])
        self.assertFalse(detect_repetition("The answer is 42.")["repetition_flag"])


class ProvenanceValidationTests(unittest.TestCase):
    def test_duplicate_unknown_incomplete_and_mismatch_rejected(self):
        bhash = sha256_json({"model": "lfm3", "c": 0.0})
        good = [
            {"item_id": "a", "provenance_binding_sha256": bhash, "infrastructure_error": None},
            {"item_id": "b", "provenance_binding_sha256": bhash, "infrastructure_error": None},
        ]
        self.assertTrue(validate_response_rows(good, ["a", "b"], bhash)["valid"])

        with self.assertRaises(ValueError):
            validate_response_rows(good + [good[0]], ["a", "b"], bhash)  # duplicate
        with self.assertRaises(ValueError):
            validate_response_rows(good[:1], ["a", "b"], bhash)  # incomplete
        with self.assertRaises(ValueError):
            validate_response_rows(
                good + [{"item_id": "z", "provenance_binding_sha256": bhash}], ["a", "b"], bhash
            )  # unknown
        with self.assertRaises(ValueError):
            validate_response_rows(
                [{"item_id": "a", "provenance_binding_sha256": "WRONG"}, good[1]], ["a", "b"], bhash
            )  # resume identity mismatch

        # Paired alignment preserves manifest ordering
        bhash2 = sha256_json({"model": "lfm3", "c": 0.1})
        cand = [
            {"item_id": "b", "provenance_binding_sha256": bhash2, "infrastructure_error": None},
            {"item_id": "a", "provenance_binding_sha256": bhash2, "infrastructure_error": None},
        ]
        r_al, c_al = validate_paired_runs(good, cand, ["a", "b"], bhash, bhash2)
        self.assertEqual([x["item_id"] for x in c_al], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
