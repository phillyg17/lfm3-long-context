"""Regression tests for reference-blind `final_answer_correct` offline scorer (§1A & Mac-1)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lfm3_lc.final_answer_scorer import (  # noqa: E402
    extract_final_answer,
    rescore_run_directory,
    score_final_answer_item,
)
from lfm3_lc.provenance import sha256_file  # noqa: E402


class FinalAnswerScorerTests(unittest.TestCase):
    def test_reference_blindness_invariant(self) -> None:
        raw = "Scanning the list...\nFound it: **3ffc6c57-8b45-47cd-b1f5-267231da97da**.\n\nThus the UUID is: `56b015c2-39f1-4429-8850-2953239160e5`."
        r1 = score_final_answer_item(
            raw_generation=raw,
            task="niah_multikey_3",
            references=["3ffc6c57-8b45-47cd-b1f5-267231da97da"],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=False,
        )
        r2 = score_final_answer_item(
            raw_generation=raw,
            task="niah_multikey_3",
            references=["56b015c2-39f1-4429-8850-2953239160e5"],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=False,
        )
        self.assertEqual(r1["extracted_span"], r2["extracted_span"])
        self.assertEqual(r1["normalized_answer"], r2["normalized_answer"])
        self.assertEqual(r1["normalized_answer"], "56b015c2-39f1-4429-8850-2953239160e5")
        self.assertEqual(r1["final_answer_correct"], 0)
        self.assertEqual(r2["final_answer_correct"], 1)

    def test_phase6_uuid_counterexample_synthetic_and_real(self) -> None:
        synth = (
            "Looking at the text:\n"
            "- `b09b3dce-6a80-4af6-8a86-4f9a7738bc14` is listed: **3ffc6c57-8b45-47cd-b1f5-267231da97da**.\n\n"
            "Found it: **3ffc6c57-8b45-47cd-b1f5-267231da97da**.\n\n"
            "Thus the UUID is: `56b015c2-39f1-4429-8850-2953239160e5`."
        )
        res = score_final_answer_item(
            raw_generation=synth,
            task="niah_multikey_3",
            references=["3ffc6c57-8b45-47cd-b1f5-267231da97da"],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=False,
        )
        self.assertEqual(res["official_score"], 1.0)
        self.assertEqual(res["strict_completion_score"], 1.0)
        self.assertEqual(res["final_answer_correct"], 0)
        self.assertEqual(res["normalized_answer"], "56b015c2-39f1-4429-8850-2953239160e5")

        # Verify against real Phase 6 artifact if present locally
        real_resp = ROOT / "results/confirm/ruler_128k_c0p10_v1/raw/responses.jsonl"
        real_grad = ROOT / "results/confirm/ruler_128k_c0p10_v1/raw/graded.jsonl"
        if real_resp.exists() and real_grad.exists():
            resps = {r["item_id"]: r for r in map(json.loads, real_resp.read_text().splitlines()) if r}
            grads = {r["item_id"]: r for r in map(json.loads, real_grad.read_text().splitlines()) if r}
            iid = "ruler_confirm_131072_niah_multikey_3_0003"
            r_real = score_final_answer_item(
                raw_generation=resps[iid]["raw_generation"],
                task=grads[iid]["task"],
                references=grads[iid]["references"],
                thinking_requested=False,
                template_opened_think=False,
                hit_cap=resps[iid]["hit_cap"],
            )
            self.assertEqual(r_real["official_score"], 1.0)
            self.assertEqual(r_real["strict_completion_score"], 1.0)
            self.assertEqual(r_real["final_answer_correct"], 0)
            self.assertEqual(r_real["normalized_answer"], "56b015c2-39f1-4429-8850-2953239160e5")

    def test_corrections_both_directions_and_later_supersedes_box(self) -> None:
        # Wrong -> right (later correction supersedes earlier box)
        raw_w2r = r"Initially I wrote \boxed{9999999}. Actually, the answer is 1234567."
        r_w2r = score_final_answer_item(
            raw_generation=raw_w2r,
            task="niah_multikey_2",
            references=["1234567"],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=False,
        )
        self.assertEqual(r_w2r["final_answer_correct"], 1)
        self.assertEqual(r_w2r["normalized_answer"], "1234567")

        # Right -> wrong (later correction supersedes earlier box)
        raw_r2w = r"Earlier I found \boxed{1234567}. Correction: 9999999."
        r_r2w = score_final_answer_item(
            raw_generation=raw_r2w,
            task="niah_multikey_2",
            references=["1234567"],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=False,
        )
        self.assertEqual(r_r2w["final_answer_correct"], 0)
        self.assertEqual(r_r2w["normalized_answer"], "9999999")

    def test_rejected_distractor_vs_conflicting_guesses_and_leading_zeros(self) -> None:
        # Correct answer followed by explicitly rejected distractor -> 1
        r_ok = score_final_answer_item(
            raw_generation="The special magic number for key-alpha is 0042195, not 8888888.",
            task="niah_multikey_1",
            references=["0042195"],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=False,
        )
        self.assertEqual(r_ok["final_answer_correct"], 1)
        self.assertEqual(r_ok["normalized_answer"], "0042195")

        # Leading zero preservation: 42195 != 0042195
        r_lz = score_final_answer_item(
            raw_generation="42195",
            task="niah_single_1",
            references=["0042195"],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=False,
        )
        self.assertEqual(r_lz["final_answer_correct"], 0)

        # Substring collision: 91234567 != 1234567
        r_sub = score_final_answer_item(
            raw_generation="91234567",
            task="niah_single_2",
            references=["1234567"],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=False,
        )
        self.assertEqual(r_sub["official_score"], 1.0)
        self.assertEqual(r_sub["final_answer_correct"], 0)

        # Unresolved conflicting guesses -> 0
        r_conf = score_final_answer_item(
            raw_generation="The answer is either 1234567 or 9999999.",
            task="niah_multikey_2",
            references=["1234567"],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=False,
        )
        self.assertEqual(r_conf["final_answer_correct"], 0)
        self.assertEqual(r_conf["reason"], "unresolved_conflict")

    def test_key_repeated_in_uuid_answer(self) -> None:
        raw = "The special magic uuid for b09b3dce-6a80-4af6-8a86-4f9a7738bc14 is **3FFC6C57-8B45-47CD-B1F5-267231DA97DA**."
        res = score_final_answer_item(
            raw_generation=raw,
            task="niah_multikey_3",
            references=["3ffc6c57-8b45-47cd-b1f5-267231da97da"],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=False,
            prompt_text="What is the special magic uuid for b09b3dce-6a80-4af6-8a86-4f9a7738bc14 mentioned in the provided text?",
        )
        self.assertEqual(res["final_answer_correct"], 1)
        self.assertEqual(res["normalized_answer"], "3ffc6c57-8b45-47cd-b1f5-267231da97da")

    def test_multivalue_multiquery_and_key_binding_check(self) -> None:
        # Multiline numbered list should not treat 1., 2., 3. as values
        raw_mv = "The special magic numbers are:\n1. 9090635\n2. 2737477\n3. 1571449\n4. 9260919"
        r_mv = score_final_answer_item(
            raw_generation=raw_mv,
            task="niah_multivalue",
            references=["9090635", "2737477", "9260919", "1571449"],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=False,
        )
        self.assertEqual(r_mv["final_answer_correct"], 1)

        # Extra guess rejected
        r_extra = score_final_answer_item(
            raw_generation="- 9090635\n- 2737477\n- 1571449\n- 9260919\n- 5555555",
            task="niah_multivalue",
            references=["9090635", "2737477", "9260919", "1571449"],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=False,
        )
        self.assertEqual(r_extra["final_answer_correct"], 0)
        self.assertEqual(r_extra["reason"], "extra_set_items")
        self.assertAlmostEqual(r_extra["partial_recall"], 1.0)
        self.assertAlmostEqual(r_extra["partial_precision"], 0.8)

        # Multiquery with swapped key-value binding caught when prompt available!
        prompt_mq = (
            "One of the special magic numbers for alpha-cat is: 1111111.\n"
            "One of the special magic numbers for beta-dog is: 2222222.\n"
        )
        raw_mq_good = "- **alpha-cat**: 1111111\n- **beta-dog**: 2222222"
        raw_mq_swapped = "- **alpha-cat**: 2222222\n- **beta-dog**: 1111111"
        r_good = score_final_answer_item(
            raw_generation=raw_mq_good,
            task="niah_multiquery",
            references=["1111111", "2222222"],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=False,
            prompt_text=prompt_mq,
        )
        self.assertEqual(r_good["final_answer_correct"], 1)
        self.assertEqual(r_good["binding_status"], "verified_exact")

        r_swap = score_final_answer_item(
            raw_generation=raw_mq_swapped,
            task="niah_multiquery",
            references=["1111111", "2222222"],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=False,
            prompt_text=prompt_mq,
        )
        self.assertEqual(r_swap["final_answer_correct"], 0)
        self.assertEqual(r_swap["reason"], "wrong_key_value_binding")

        # Without prompt, labeled bindings are flagged unverified_no_prompt
        r_noprompt = score_final_answer_item(
            raw_generation=raw_mq_good,
            task="niah_multiquery",
            references=["1111111", "2222222"],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=False,
            prompt_text=None,
        )
        self.assertEqual(r_noprompt["final_answer_correct"], 1)
        self.assertEqual(r_noprompt["binding_status"], "unverified_no_prompt")

    def test_vt_incomplete_assignments_vs_complete(self) -> None:
        # Exact Modal baseline vt pattern: VAR PQUYL = VAR GEZPC is missing!
        incomplete_vt = (
            "VAR GEZPC = 88920\n"
            "VAR DRMNO = VAR PQUYL\n"
            "VAR PPPYM = VAR DRMNO\n"
            "VAR SNENF = VAR PPPYM"
        )
        r_inc = score_final_answer_item(
            raw_generation=incomplete_vt,
            task="vt",
            references=["GEZPC", "PQUYL", "DRMNO", "PPPYM", "SNENF"],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=False,
        )
        self.assertEqual(r_inc["official_score"], 1.0)
        self.assertEqual(r_inc["strict_completion_score"], 1.0)
        self.assertEqual(r_inc["final_answer_correct"], 0)
        self.assertEqual(r_inc["reason"], "incomplete_var_assignments")

        # Complete chain passes
        complete_vt = (
            "VAR GEZPC = 88920\n"
            "VAR PQUYL = VAR GEZPC\n"
            "VAR DRMNO = VAR PQUYL\n"
            "VAR PPPYM = VAR DRMNO\n"
            "VAR SNENF = VAR PPPYM"
        )
        r_ok = score_final_answer_item(
            raw_generation=complete_vt,
            task="vt",
            references=["GEZPC", "PQUYL", "DRMNO", "PPPYM", "SNENF"],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=False,
        )
        self.assertEqual(r_ok["final_answer_correct"], 1)

    def test_cwe_fwe_word_sets(self) -> None:
        raw_fwe = (
            "The three most frequently appeared coded words are:\n\n"
            "1. **iwmgdv** (appears 200 times)\n"
            "2. **iwjdzq** (appears 150 times)\n"
            "3. **hltkip**\n\n"
            "These words appear most often throughout the provided text."
        )
        r_fwe = score_final_answer_item(
            raw_generation=raw_fwe,
            task="fwe",
            references=["iwmgdv", "iwjdzq", "hltkip"],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=False,
        )
        self.assertEqual(r_fwe["final_answer_correct"], 1)

    def test_qa_aliases_units_copied_paragraph_and_modal_no_yes_capped(self) -> None:
        # Modal pilot capped QA response containing both "No" and "Yes"
        modal_qa = (
            'No. Scott Derrickson is an American film director and producer, while Ed Wood is an American film '
            'director and actor. Both are American, so they share the same nationality. However, the question '
            'asks "of the same nationality?" which would be yes, both are American. But let\'s verify...'
        )
        r_cap = score_final_answer_item(
            raw_generation=modal_qa,
            task="qa_2",
            references=["yes"],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=True,
        )
        self.assertEqual(r_cap["official_score"], 1.0)
        self.assertEqual(r_cap["strict_completion_score"], 0.0)
        self.assertEqual(r_cap["final_answer_correct"], 0)
        self.assertEqual(r_cap["reason"], "cap_hit")

        # Even if uncapped, unresolved No/Yes contradiction scores 0!
        r_uncap = score_final_answer_item(
            raw_generation=modal_qa,
            task="qa_2",
            references=["yes"],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=False,
        )
        self.assertEqual(r_uncap["final_answer_correct"], 0)
        self.assertEqual(r_uncap["reason"], "unresolved_conflict")

        # Copied paragraph containing gold substring -> 0
        copied = (
            "Since the 1920s, motion pictures, petroleum and aircraft manufacturing have been major industries. "
            "In one of the richest agricultural regions in the U.S., cattle and citrus were major industries "
            "until farmlands were turned into suburbs."
        )
        r_copy = score_final_answer_item(
            raw_generation=copied,
            task="qa_1",
            references=["citrus"],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=False,
        )
        self.assertEqual(r_copy["official_score"], 1.0)
        self.assertEqual(r_copy["final_answer_correct"], 0)
        self.assertEqual(r_copy["reason"], "copied_paragraph_or_unextracted")

        # Alias match preserving units/signs/dates/internal punctuation
        r_alias = score_final_answer_item(
            raw_generation="Answer: **-5.5°C**",
            task="qa_1",
            references=["-5.5°C", "-5.5 C"],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=False,
        )
        self.assertEqual(r_alias["final_answer_correct"], 1)

        r_wrong_sign = score_final_answer_item(
            raw_generation="Answer: 5.5°C",
            task="qa_1",
            references=["-5.5°C"],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=False,
        )
        self.assertEqual(r_wrong_sign["final_answer_correct"], 0)

        # Leading concise answer before parenthetical `(Document 47: "...")` citation -> 1
        r_cit = score_final_answer_item(
            raw_generation='Petroleum. (Document 47: "Southern California\'s economy is diverse and heavily dependent upon petroleum...")',
            task="qa_1",
            references=["petroleum"],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=False,
        )
        self.assertEqual(r_cit["final_answer_correct"], 1)
        self.assertEqual(r_cit["normalized_answer"], "petroleum")

    def test_unclosed_thinking_and_mismatched_run_rejection(self) -> None:
        r_unclosed = score_final_answer_item(
            raw_generation="Let me think... 1234567",
            task="niah_single_1",
            references=["1234567"],
            thinking_requested=True,
            template_opened_think=True,
            hit_cap=False,
        )
        self.assertEqual(r_unclosed["final_answer_correct"], 0)
        self.assertEqual(r_unclosed["reason"], "unclosed_thinking")

        # Test rescore_run_directory rejects missing/mismatched items
        with tempfile.TemporaryDirectory() as tmp:
            rd = Path(tmp) / "run"
            (rd / "raw").mkdir(parents=True)
            resp_p = rd / "raw/responses.jsonl"
            grad_p = rd / "raw/graded.jsonl"
            resp_p.write_text(json.dumps({"item_id": "a", "task": "niah_single_1", "raw_generation": "123", "hit_cap": False}) + "\n")
            grad_p.write_text(json.dumps({"item_id": "b", "task": "niah_single_1", "references": ["123"], "official_score": 1.0, "strict_completion_score": 1.0}) + "\n")
            (rd / "run_manifest.json").write_text(json.dumps({"binding": {"enable_thinking": False}}))
            (rd / "summary.json").write_text(json.dumps({
                "responses_jsonl_sha256": sha256_file(resp_p),
                "graded_jsonl_sha256": sha256_file(grad_p),
                "binding": {"enable_thinking": False},
            }))
            with self.assertRaises(ValueError):
                rescore_run_directory(run_dir=rd, out_dir=Path(tmp) / "out", arm_label="baseline")


if __name__ == "__main__":
    unittest.main()
