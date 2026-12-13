"""Unit tests for Phase 4–6 additions: dense KV probes, GQA QK decomposition, paired stats, tool & IFEval graders."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_paired_comparison import compare_paired_runs  # noqa: E402
from lfm3_lc.custom_probes import (  # noqa: E402
    check_partition_disjointness,
    generate_dense_kv_interference_probes,
    load_custom_probe_dataset,
    save_custom_probe_dataset,
)
from lfm3_lc.ifeval_eval import check_ifeval_instruction, grade_ifeval_strict_prompt  # noqa: E402
from lfm3_lc.mechanistic import decompose_qk_logits, select_irrelevant_position  # noqa: E402
from lfm3_lc.scoring import custom_exact_retrieval_score  # noqa: E402
from lfm3_lc.stats import (  # noqa: E402
    exact_mcnemar_pvalue,
    holm_bonferroni_adjust,
    paired_stratified_bootstrap_ci,
    plan_paired_binary_sample_size,
    tango_paired_score_ci,
)
from lfm3_lc.tool_eval import (  # noqa: E402
    generate_long_agent_tool_history_items,
    generate_short_tool_preservation_items,
    parse_lfm3_tool_calls,
    validate_and_grade_tool_response,
)


class _DummyWordTokenizer:
    """Minimal fast-free tokenizer for hermetic unit tests."""

    is_fast = False

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [abs(hash(tok)) % 50000 for tok in text.replace("\n", " \n ").split() if tok]


class TestDenseKvAndGqa(unittest.TestCase):
    def test_dense_kv_uuid_isolation_and_partition_disjointness(self) -> None:
        tok = _DummyWordTokenizer()
        m_dev, p_dev = generate_dense_kv_interference_probes(
            repo_root=ROOT,
            tokenizer=tok,
            partition="dev",
            role="primary",
            num_groups=2,
            lengths=(1024,),
            density_levels=(0, 25, 100),
            key_style="uuid",
        )
        m_conf, _p_conf = generate_dense_kv_interference_probes(
            repo_root=ROOT,
            tokenizer=tok,
            partition="confirm",
            role="transfer",
            num_groups=2,
            lengths=(1024,),
            density_levels=(0, 100),
            key_style="transfer_record",
        )
        chk = check_partition_disjointness(m_dev, m_conf)
        self.assertTrue(chk["disjoint"])

        # Verify every factorial item (including density=100%) has a valid post-divergence irrelevant position
        fact_dev = [r for r in m_dev if r["variant_type"] == "factorial"]
        self.assertEqual(len(fact_dev), 6)
        for it in fact_dev:
            self.assertIsNotNone(it["first_diff_token_pos"])
            pos, mdist = select_irrelevant_position(
                it["post_template_tokens"],
                evidence_spans=it["evidence_token_spans"],
                distractor_spans=it["distractor_token_spans"],
                query_span=it["query_token_span"],
                first_diff_token_pos=it["first_diff_token_pos"],
                margin=8,
            )
            self.assertGreaterEqual(pos, it["first_diff_token_pos"] + 8)
            self.assertGreaterEqual(mdist, 8)

        # Round-trip save & hash-verified load
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "dense_probe"
            save_custom_probe_dataset(
                out_dir=out,
                manifest_rows=m_dev,
                prompt_rows=p_dev,
                meta_extra={"family": "dense_kv_interference", "partition": "dev"},
            )
            loaded_items, loaded_prompts, loaded_meta = load_custom_probe_dataset(out)
            self.assertEqual(len(loaded_items), len(m_dev))
            self.assertEqual(len(loaded_prompts), len(p_dev))
            self.assertIn("held_constant_across_density_at_fixed_L", loaded_meta["design_controls"])

    def test_gqa_decompose_qk_matches_repeated_k(self) -> None:
        torch.manual_seed(7)
        q = torch.randn(16, 128)
        k_gqa = torch.randn(4, 256, 128)
        k_rep = k_gqa.repeat_interleave(4, dim=0)
        scale = 1.0 / math.sqrt(128.0)

        lt1, lr1, ln1 = decompose_qk_logits(q, k_gqa, scale, partial_rotary_factor=0.5)
        lt2, lr2, ln2 = decompose_qk_logits(q, k_rep, scale, partial_rotary_factor=0.5)

        self.assertLess((lt1 - lt2).abs().max().item(), 1e-5)
        self.assertLess((lr1 - lr2).abs().max().item(), 1e-5)
        self.assertLess((ln1 - ln2).abs().max().item(), 1e-5)

    def test_uuid_strict_grading_and_fabrication_rejection(self) -> None:
        u1 = "d1a2b3c4-1111-2222-3333-444455556666"
        u2 = "d1ffffff-1111-2222-3333-444455556666"
        ok = custom_exact_retrieval_score(f"Answer: {u1}", [u1])
        self.assertEqual(ok["score"], 1.0)
        conflict = custom_exact_retrieval_score(f"Answer: {u1} or {u2}", [u1])
        self.assertEqual(conflict["score"], 0.0)
        self.assertEqual(conflict["parse_error"], "multiple_conflicting_answers")
        fab = custom_exact_retrieval_score(f"NOT_FOUND (closest was {u2})", [u1], expect_missing=True)
        self.assertEqual(fab["score"], 0.0)
        self.assertEqual(fab["parse_error"], "fabricated_value_with_not_found")
        good_miss = custom_exact_retrieval_score("NOT_FOUND", [u1], expect_missing=True)
        self.assertEqual(good_miss["score"], 1.0)


class TestPairedStats(unittest.TestCase):
    def test_tango_zero_discordance_exact_formula(self) -> None:
        n = 541
        res = tango_paired_score_ci(
            improved_b=0,
            regressed_c=0,
            n_pairs=n,
            alpha=0.05,
            non_inferiority_margin=0.02,
            one_sided_ni=True,
        )
        z2 = float(norm.ppf(0.975)) ** 2
        z1 = float(norm.ppf(0.95)) ** 2
        exp_two = z2 / (n + z2)
        exp_one = -z1 / (n + z1)
        self.assertAlmostEqual(res["ci_two_sided"][0], -exp_two, places=5)
        self.assertAlmostEqual(res["ci_two_sided"][1], +exp_two, places=5)
        self.assertAlmostEqual(res["one_sided_lower"], exp_one, places=5)
        self.assertTrue(res["non_inferiority"]["passes_non_inferiority"])
        self.assertEqual(res["exact_mcnemar_p"], 1.0)

    def test_tango_symmetry_and_mcnemar(self) -> None:
        r_pos = tango_paired_score_ci(improved_b=15, regressed_c=3, n_pairs=100)
        r_neg = tango_paired_score_ci(improved_b=3, regressed_c=15, n_pairs=100)
        self.assertAlmostEqual(r_pos["ci_two_sided"][0], -r_neg["ci_two_sided"][1], places=5)
        self.assertAlmostEqual(r_pos["ci_two_sided"][1], -r_neg["ci_two_sided"][0], places=5)
        self.assertAlmostEqual(exact_mcnemar_pvalue(15, 3), exact_mcnemar_pvalue(3, 15), places=8)
        self.assertLess(exact_mcnemar_pvalue(15, 3), 0.01)

    def test_holm_and_stratified_cluster_bootstrap(self) -> None:
        adj = holm_bonferroni_adjust([0.04, 0.01, 0.20])
        self.assertEqual(adj, [0.08, 0.03, 0.2])

        pairs = [
            {"stratum": "t1", "group_id": f"g{i}", "baseline": 0.2, "candidate": 0.6} for i in range(10)
        ] + [
            {"stratum": "t2", "group_id": f"g{i}", "baseline": 0.5, "candidate": 0.5} for i in range(10)
        ]
        boot = paired_stratified_bootstrap_ci(pairs, cluster_key="group_id", macro_over_strata=True, n_boot=2000, seed=7)
        self.assertAlmostEqual(boot["diff"], 0.2, places=5)
        self.assertAlmostEqual(boot["ci_two_sided"][0], 0.2, places=5)

        plan = plan_paired_binary_sample_size(discordance_q=0.05, margin=0.02, one_sided=True)
        self.assertGreaterEqual(plan["recommended_n"], plan["tango_zero_discordance_min_n"])

    def test_compare_paired_runs_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            b_dir = Path(td) / "base"
            c_dir = Path(td) / "cand"
            for d, scores in ((b_dir, [0.0, 1.0, 0.0, 1.0]), (c_dir, [1.0, 1.0, 1.0, 1.0])):
                (d / "raw").mkdir(parents=True)
                (d / "run_manifest.json").write_text(
                    json.dumps({"device": "cuda", "binding": {"execution_identity": {"device": "cuda", "hostname": "h", "machine": "x"}}}),
                    encoding="utf-8",
                )
                with (d / "raw" / "responses.jsonl").open("w", encoding="utf-8") as rf, (
                    d / "raw" / "graded.jsonl"
                ).open("w", encoding="utf-8") as gf:
                    for i, s in enumerate(scores):
                        rf.write(
                            json.dumps(
                                {
                                    "item_id": f"it_{i}",
                                    "prompt_sha256": f"hash_{i}",
                                    "prefill_seconds": 1.0,
                                    "total_seconds": 1.5,
                                    "output_tokens": 10,
                                }
                            )
                            + "\n"
                        )
                        gf.write(
                            json.dumps(
                                {
                                    "item_id": f"it_{i}",
                                    "task": "niah_multikey_3",
                                    "official_score": s,
                                    "strict_completion_score": s,
                                }
                            )
                            + "\n"
                        )
            out = compare_paired_runs(b_dir, c_dir, n_boot=500)
            self.assertEqual(out["n_paired_items"], 4)
            self.assertEqual(out["metrics"]["official_score"]["binary_exact_tango"]["improved_b"], 2)
            self.assertEqual(out["metrics"]["official_score"]["binary_exact_tango"]["regressed_c"], 0)
            self.assertTrue(out["resource_comparison"]["matched_hardware_and_device"])


class TestToolAndIfeval(unittest.TestCase):
    def test_lfm3_tool_call_parser_and_grader(self) -> None:
        raw = (
            "<tool_call>\n"
            "<function=issue_refund>\n"
            "<parameter=order_id>\nORD-123456\n</parameter>\n"
            "<parameter=amount_cents>\n2500\n</parameter>\n"
            "<parameter=reason>\ndamaged\n</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        calls = parse_lfm3_tool_calls(raw)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["name"], "issue_refund")
        self.assertEqual(calls[0]["arguments"], {"order_id": "ORD-123456", "amount_cents": 2500, "reason": "damaged"})

        g_ok = validate_and_grade_tool_response(
            raw,
            expected_tool="issue_refund",
            expected_args={"order_id": "ORD-123456", "amount_cents": 2500, "reason": "damaged"},
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=False,
        )
        self.assertEqual(g_ok["passed"], 1.0)

        g_bad_enum = validate_and_grade_tool_response(
            raw.replace("damaged", "invalid_reason"),
            expected_tool="issue_refund",
            expected_args={"order_id": "ORD-123456", "amount_cents": 2500, "reason": "damaged"},
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=False,
        )
        self.assertEqual(g_bad_enum["passed"], 0.0)
        self.assertFalse(g_bad_enum["schema_valid"])

        short_items = generate_short_tool_preservation_items(partition="confirm", num_items=18)
        self.assertEqual(len(short_items), 18)
        long_items = generate_long_agent_tool_history_items(partition="confirm", num_items=2, num_history_turns=10)
        self.assertEqual(len(long_items), 2)
        self.assertEqual(long_items[0]["expected_tool"], "archive_record")

    def test_ifeval_strict_verifiers(self) -> None:
        self.assertEqual(check_ifeval_instruction("No commas here at all.", "punctuation:no_comma", {}), (True, True))
        self.assertEqual(check_ifeval_instruction("Has, a comma.", "punctuation:no_comma", {}), (False, True))
        self.assertEqual(
            check_ifeval_instruction('```json\n{"a": 1}\n```', "detectable_format:json_format", {}), (True, True)
        )
        self.assertEqual(
            check_ifeval_instruction("<<My Title>>\n- first\n- second", "detectable_format:title", {}), (True, True)
        )
        g = grade_ifeval_strict_prompt(
            "<<Report>>\n* one\n* two\nP.S. done",
            instruction_id_list=[
                "detectable_format:title",
                "detectable_format:number_bullet_lists",
                "detectable_content:postscript",
                "punctuation:no_comma",
            ],
            kwargs_list=[{}, {"num_bullets": 2}, {"postscript_marker": "P.S."}, {}],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=False,
        )
        self.assertEqual(g["passed"], 1.0)


if __name__ == "__main__":
    unittest.main()
