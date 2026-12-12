import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from lfm3_lc.custom_probes import (
    check_partition_disjointness,
    generate_mk_interference_probes,
    generate_vt_multihop_probes,
    load_custom_probe_dataset,
    save_custom_probe_dataset,
)
from lfm3_lc.mechanistic import (
    NOPE_CHANNELS,
    ROT_CHANNELS,
    decompose_multihop_chain_scores,
    decompose_qk_logits,
    score_candidate_answer_logprob,
    select_frozen_heads_across_items,
    select_irrelevant_position,
    summarize_query_row_metrics,
    verify_hook_full_logit_parity,
)
from run_custom_probe_eval import summarize_custom_probe_results
from run_mechanistic_probe import _build_candidates_for_item


class _WhitespaceMockTokenizer:
    """Fast deterministic tokenizer for unit-testing probe generation without loading weights."""

    is_fast = False

    def __init__(self):
        self._vocab: dict[str, int] = {}

    def _id(self, tok: str) -> int:
        if tok not in self._vocab:
            self._vocab[tok] = (len(self._vocab) % 240) + 1
        return self._vocab[tok]

    def encode(self, text: str, add_special_tokens: bool = False):
        return [self._id(w) for w in text.split()]

    def __call__(self, text: str, return_tensors: str | None = None, add_special_tokens: bool = False):
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}


def _build_tiny_lfm3_model():
    """Construct a tiny 4-layer float32 Lfm3ForCausalLM (conv + full + conv + sliding) without loading weights."""
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(str(ROOT / "models" / "LFM3-1.7B"), trust_remote_code=True)
    cfg.hidden_size = 64
    cfg.intermediate_size = 128
    cfg.num_attention_heads = 4
    cfg.num_key_value_heads = 2
    cfg.head_dim = 16
    cfg.vocab_size = 256
    cfg.pad_token_id = 0
    cfg.layer_types = ["conv", "full_attention", "conv", "sliding_attention"]
    cfg.num_hidden_layers = 4
    torch.manual_seed(123)
    model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True).float()
    model.eval()
    return model


class MechanisticMathTests(unittest.TestCase):
    def test_partial_rope_channel_partition_exact(self):
        self.assertEqual(len(ROT_CHANNELS), 64)
        self.assertEqual(len(NOPE_CHANNELS), 64)
        self.assertEqual(set(ROT_CHANNELS) & set(NOPE_CHANNELS), set())
        self.assertEqual(set(ROT_CHANNELS) | set(NOPE_CHANNELS), set(range(128)))
        self.assertEqual(ROT_CHANNELS[:4], (0, 1, 2, 3))
        self.assertEqual(ROT_CHANNELS[32:36], (64, 65, 66, 67))
        self.assertEqual(NOPE_CHANNELS[:4], (32, 33, 34, 35))
        self.assertEqual(NOPE_CHANNELS[32:36], (96, 97, 98, 99))

    def test_qk_decomposition_exact_sum(self):
        torch.manual_seed(0)
        q = torch.randn(16, 128)
        k = torch.randn(16, 50, 128)
        scale = 1.0 / math.sqrt(128.0)
        lt, lr, ln = decompose_qk_logits(q, k, scale)
        direct = torch.einsum("hd,hkd->hk", q, k) * scale
        self.assertLess((lt - direct).abs().max().item(), 1e-5)
        self.assertLess(((lr + ln) - direct).abs().max().item(), 1e-5)

    def test_query_row_metrics_entropy_and_margins(self):
        H, K = 4, 32
        lt = torch.zeros(H, K)
        lr = torch.zeros(H, K)
        ln = torch.zeros(H, K)
        ln[0, 10] = 6.0
        lr[0, 10] = 2.0
        lt[0, 10] = 8.0
        ln[0, 20] = 1.0
        lr[0, 20] = 1.5
        lt[0, 20] = 2.5

        gates = torch.tensor([0.25, 0.5, 0.75, 1.0])
        pre = torch.tensor([2.0, 2.0, 2.0, 2.0])
        post = pre * gates

        rows = summarize_query_row_metrics(
            logits_total=lt,
            logits_rot=lr,
            logits_nope=ln,
            gate_vals=gates,
            pre_gate_norms=pre,
            post_gate_norms=post,
            evidence_spans=[[10, 11]],
            distractor_spans=[[20, 21]],
        )
        self.assertEqual(len(rows), 4)
        self.assertGreater(rows[0]["evidence_mass"], 0.95)
        self.assertAlmostEqual(rows[0]["margin_total"], 5.5, places=4)
        self.assertAlmostEqual(rows[0]["margin_rot"], 0.5, places=4)
        self.assertAlmostEqual(rows[0]["margin_nope"], 5.0, places=4)
        self.assertAlmostEqual(rows[0]["gate_val"], 0.25, places=4)
        self.assertAlmostEqual(rows[1]["norm_entropy"], 1.0, places=4)

    def test_select_irrelevant_position_avoids_evidence_and_pre_divergence(self):
        # Put an evidence span right on the midpoint (pos 490..510) and first_diff at 300
        pos, min_dist = select_irrelevant_position(
            1000,
            evidence_spans=[[485, 515]],
            distractor_spans=[[600, 620]],
            query_span=[950, 995],
            first_diff_token_pos=300,
            margin=16,
        )
        self.assertGreaterEqual(pos, 316)
        self.assertLess(pos, 934)
        self.assertFalse(485 - 16 <= pos < 515 + 16)
        self.assertFalse(600 - 16 <= pos < 620 + 16)
        self.assertGreaterEqual(min_dist, 16)

    def test_frozen_head_selection_aggregates_across_items(self):
        t1 = {(2, 10): [{"head": 0, "evidence_mass": 0.9}, {"head": 1, "evidence_mass": 0.1}]}
        t2 = {(2, 12): [{"head": 0, "evidence_mass": 0.7}, {"head": 1, "evidence_mass": 0.2}]}
        top_m, bot_m, ranked = select_frozen_heads_across_items([(t1, 10), (t2, 12)], top_k=1)
        self.assertEqual(top_m, {2: [0]})
        self.assertEqual(bot_m, {2: [1]})
        self.assertAlmostEqual(ranked[0]["mean_evidence_mass"], 0.8, places=5)


class TinyLfm3MechanisticEndToEndTests(unittest.TestCase):
    """End-to-end tests on a real tiny Lfm3ForCausalLM (conv + SWA + full_attention)."""

    @classmethod
    def setUpClass(cls):
        cls.model = _build_tiny_lfm3_model()
        cls.tok = _WhitespaceMockTokenizer()

    def test_full_vocab_hook_parity(self):
        ids = torch.tensor([[5, 12, 33, 44, 55, 66, 77, 88, 99, 101]], dtype=torch.long)
        report = verify_hook_full_logit_parity(
            self.model,
            ids,
            prefill_chunk_size=4,
            evidence_spans=[[2, 4]],
            distractor_spans=[[5, 7]],
            max_abs_tol=1e-5,
            expected_global_layers=(1,),
        )
        self.assertTrue(report["passed"])
        self.assertEqual(report["vocab_size"], 256)
        self.assertLess(report["full_vocab_max_abs_logit_diff"], 1e-5)
        self.assertTrue(report["top1_match"])

    def test_exact_multitoken_likelihood_distinguishes_shared_prefix_and_matches_full_forward(self):
        prompt = "the quick brown fox jumps over the lazy dog"
        cand_a = "shared alpha beta"
        cand_b = "shared gamma delta"

        res = score_candidate_answer_logprob(
            self.model,
            self.tok,
            prompt,
            [cand_a, cand_b],
            device=torch.device("cpu"),
            prefill_chunk_size=4,
            capture_positions=[8],
            evidence_spans=[[1, 3]],
            distractor_spans=[[4, 6]],
            capture_raw_head_outputs=True,
            expected_global_layers=(1,),
        )
        sa = res["answer_scores"][cand_a]
        sb = res["answer_scores"][cand_b]

        # Same first token => identical first_token_logp, DIFFERENT full sum_logp!
        self.assertEqual(sa["token_ids"][0], sb["token_ids"][0])
        self.assertAlmostEqual(sa["first_token_logp"], sb["first_token_logp"], places=5)
        self.assertNotAlmostEqual(sa["sum_logp"], sb["sum_logp"], places=4)
        self.assertEqual(sa["num_tokens"], 3)
        self.assertEqual(len(sa["token_logps"]), 3)

        # Verify EXACT match against uncached full-sequence forward pass for BOTH candidates!
        p_ids = self.tok.encode(prompt)
        for cand_str, sc in ((cand_a, sa), (cand_b, sb)):
            c_ids = self.tok.encode(cand_str)
            full_ids = torch.tensor([p_ids + c_ids], dtype=torch.long)
            with torch.no_grad():
                logits = self.model(input_ids=full_ids, use_cache=False).logits[0].float()
            lp = torch.log_softmax(logits, dim=-1)
            ref_sum = sum(float(lp[len(p_ids) - 1 + k, c_ids[k]].item()) for k in range(len(c_ids)))
            self.assertAlmostEqual(sc["sum_logp"], ref_sum, places=4)

        # Verify identity patch reproduces multi-token sum_logp exactly
        res_id = score_candidate_answer_logprob(
            self.model,
            self.tok,
            prompt,
            [cand_a, cand_b],
            device=torch.device("cpu"),
            prefill_chunk_size=4,
            patch_spec={
                "mode": "head_post_gate",
                "position": 8,
                "layer_heads": {1: [0, 1]},
                "source_tensors": res["raw_head_outputs"],
            },
            expected_global_layers=(1,),
        )
        self.assertAlmostEqual(res_id["answer_scores"][cand_a]["sum_logp"], sa["sum_logp"], places=4)
        self.assertAlmostEqual(res_id["answer_scores"][cand_b]["sum_logp"], sb["sum_logp"], places=4)

        # Verify non-identity patch propagates through downstream conv & SWA caches into continuation tokens!
        patched_src = {
            (1, 8): {
                "post_gate": res["raw_head_outputs"][(1, 8)]["post_gate"] * 0.0 + 3.0,
            }
        }
        res_mod = score_candidate_answer_logprob(
            self.model,
            self.tok,
            prompt,
            [cand_a],
            device=torch.device("cpu"),
            prefill_chunk_size=4,
            patch_spec={
                "mode": "head_post_gate",
                "position": 8,
                "layer_heads": {1: [0, 1]},
                "source_tensors": patched_src,
            },
            expected_global_layers=(1,),
        )
        # Continuation token logps (tok 1 & tok 2) must change due to preserved patched downstream cache!
        self.assertNotAlmostEqual(
            res_mod["answer_scores"][cand_a]["token_logps"][1],
            sa["token_logps"][1],
            places=3,
        )

        # Verify multihop chain decomposition sums cleanly to full_set_sum_logp
        decomp = decompose_multihop_chain_scores(self.tok, ["shared", "alpha", "beta"], sa, separator=" ")
        self.assertAlmostEqual(
            decomp["root_sum_logp"] + decomp["downstream_hops_sum_logp"],
            decomp["full_set_sum_logp"],
            places=5,
        )
        self.assertEqual(len(decomp["per_hop_sum_logp"]), 3)
        self.assertAlmostEqual(sum(decomp["per_hop_sum_logp"]), decomp["full_set_sum_logp"], places=5)


class CustomProbesTests(unittest.TestCase):
    def test_mk_interference_disjoint_preserved_background_and_loader_integrity(self):
        tok = _WhitespaceMockTokenizer()
        m_dev, p_dev = generate_mk_interference_probes(
            repo_root=ROOT,
            tokenizer=tok,
            partition="dev",
            role="primary",
            num_groups=2,
            lengths=[384, 512],
            distractor_levels=[0, 2, 4],
        )
        m_conf, _ = generate_mk_interference_probes(
            repo_root=ROOT,
            tokenizer=tok,
            partition="confirm",
            role="primary",
            num_groups=2,
            lengths=[384, 512],
            distractor_levels=[0, 2, 4],
        )
        self.assertEqual(len(m_dev), 16)
        self.assertEqual(len(p_dev), 16)
        self.assertTrue(check_partition_disjointness(m_dev, m_conf)["disjoint"])

        # Same group & length MUST share identical background_start_idx across d=0, 2, 4!
        g0_384 = [r for r in m_dev if r["group_id"] == "mk_dev_g00" and r["variant_type"] == "factorial" and r["target_length"] == 384]
        self.assertEqual(len({r["background_start_idx"] for r in g0_384}), 1)
        # Distractors for d=2 must be an exact subset of distractors for d=4!
        d2 = [r for r in g0_384 if r["num_distractors"] == 2][0]
        d4 = [r for r in g0_384 if r["num_distractors"] == 4][0]
        self.assertTrue(set(d2["forbidden_values"]).issubset(set(d4["forbidden_values"])))
        for r in g0_384:
            self.assertIsNotNone(r["first_diff_token_pos"])
            self.assertLess(r["first_diff_token_pos"], r["query_token_span"][0])

        # Verify save + hash-checked load catches file tampering
        with tempfile.TemporaryDirectory() as td:
            ds_dir = Path(td)
            save_custom_probe_dataset(
                out_dir=ds_dir,
                manifest_rows=m_dev,
                prompt_rows=p_dev,
                meta_extra={"family": "mk_interference", "partition": "dev", "role": "primary"},
            )
            loaded_items, loaded_prompts, loaded_meta = load_custom_probe_dataset(ds_dir)
            self.assertEqual(len(loaded_items), 16)
            self.assertEqual(len(loaded_prompts), 16)
            self.assertIn("design_controls", loaded_meta)

            # Tamper with items_manifest.jsonl -> MUST raise ValueError
            mp = ds_dir / "items_manifest.jsonl"
            mp.write_text(mp.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_custom_probe_dataset(ds_dir)

    def test_vt_multihop_preserved_background_and_early_diverging_counterfactual(self):
        tok = _WhitespaceMockTokenizer()
        m_dev, p_dev = generate_vt_multihop_probes(
            repo_root=ROOT,
            tokenizer=tok,
            partition="dev",
            role="primary",
            num_groups=2,
            lengths=[384, 512],
            hop_levels=[1, 2, 4],
        )
        m_conf, _ = generate_vt_multihop_probes(
            repo_root=ROOT,
            tokenizer=tok,
            partition="confirm",
            role="primary",
            num_groups=2,
            lengths=[384, 512],
            hop_levels=[1, 2, 4],
        )
        self.assertEqual(len(m_dev), 16)
        self.assertTrue(check_partition_disjointness(m_dev, m_conf)["disjoint"])

        pmap = {r["item_id"]: r for r in p_dev}
        g0_512 = [r for r in m_dev if r["group_id"] == "vt_dev_g00" and r["variant_type"] == "factorial" and r["target_length"] == 512]
        # Same background essay across hop levels 1, 2, 4
        self.assertEqual(len({r["background_start_idx"] for r in g0_512}), 1)
        # Early divergence: clean and corrupt share the EXACT same query and diverge BEFORE query_token_span[0]!
        for r in g0_512:
            self.assertIsNotNone(r["first_diff_token_pos"])
            self.assertLess(r["first_diff_token_pos"], r["query_token_span"][0])
            clean_p = pmap[r["item_id"]]["prompt"]
            corrupt_p = pmap[r["item_id"]]["corrupt_prompt"]
            self.assertEqual(clean_p.splitlines()[-1], corrupt_p.splitlines()[-1])
            self.assertEqual(r["root_variable"], r["references"][0])
            self.assertEqual(r["hop_variables"], r["references"][1:])

        # Short control distance must be computed (not hardcoded 0)
        short_c = [r for r in m_dev if r["variant_type"] == "short_evidence_control"]
        self.assertTrue(all(r["evidence_distance_tokens"] > 0 for r in short_c))

    def test_behavioral_summary_separates_variants_and_short_subset(self):
        items = [
            {"item_id": "g0_short", "group_id": "g0", "variant_type": "short_evidence_control", "target_length": 0, "expect_missing": False},
            {"item_id": "g0_L16k_h4", "group_id": "g0", "variant_type": "factorial", "target_length": 16384, "num_hops": 4, "expect_missing": False},
            {"item_id": "g0_miss", "group_id": "g0", "variant_type": "missing_evidence_control", "target_length": 16384, "expect_missing": True},
        ]
        resps = {
            it["item_id"]: {
                "item_id": it["item_id"],
                "input_tokens": 100,
                "output_tokens": 20,
                "prefill_seconds": 0.5,
                "decode_tok_per_s": 40.0,
                "total_seconds": 1.0,
                "hit_cap": False,
                "memory_measurements": {"mps_current_allocated_mb": 3500.0, "mps_driver_allocated_mb": 8000.0, "process_peak_rss_mb": 750.0},
            }
            for it in items
        }
        grades = {
            "g0_short": {"item_id": "g0_short", "grader_score": 1.0, "primary_score": 1.0, "opened_think": False, "closed_think": True, "has_repetition": False, "spurious_think_tag": False, "root_correct": 1.0, "downstream_hop_recall": 1.0, "downstream_hop_exact": 1.0, "exact_set_match": 1.0},
            "g0_L16k_h4": {"item_id": "g0_L16k_h4", "grader_score": 0.3333, "primary_score": 0.3333, "opened_think": False, "closed_think": True, "has_repetition": False, "spurious_think_tag": False, "root_correct": 1.0, "downstream_hop_recall": 0.0, "downstream_hop_exact": 0.0, "exact_set_match": 0.0},
            "g0_miss": {"item_id": "g0_miss", "grader_score": 1.0, "primary_score": 1.0, "opened_think": False, "closed_think": True, "has_repetition": False, "spurious_think_tag": False, "root_correct": None, "downstream_hop_recall": None, "downstream_hop_exact": None, "exact_set_match": None},
        }
        s = summarize_custom_probe_results(items, resps, grades)
        self.assertEqual(s["gate_c_behavioral_contrasts"]["short_control_primary_pct"], 100.0)
        self.assertAlmostEqual(s["gate_c_behavioral_contrasts"]["factorial_overall_primary_pct"], 33.33, places=2)
        self.assertEqual(s["gate_c_behavioral_contrasts"]["missing_evidence_abstention_primary_pct"], 100.0)
        self.assertEqual(s["by_factorial_cell"]["L16384_h4"]["multihop_metrics"]["root_accuracy_pct"], 100.0)
        self.assertEqual(s["by_factorial_cell"]["L16384_h4"]["multihop_metrics"]["downstream_hop_recall_pct"], 0.0)
        self.assertEqual(s["short_control_success_subset"]["passing_groups"], ["g0"])

    def test_mechanistic_candidates_handle_missing_and_multihop(self):
        # Missing-evidence item with empty references MUST NOT crash
        clean_m, corr_m, cands_m, is_mh_m = _build_candidates_for_item(
            {"references": [], "expect_missing": True, "forbidden_values": ["482917"]}
        )
        self.assertEqual(clean_m, "NOT_FOUND")
        self.assertIsNone(corr_m)
        self.assertEqual(cands_m, ["NOT_FOUND", "482917"])
        self.assertFalse(is_mh_m)

        # Multi-hop item MUST score the complete variable list (not just references[0]!)
        clean_v, corr_v, cands_v, is_mh_v = _build_candidates_for_item(
            {
                "references": ["ABCDE", "FGHIJ", "KLMNO"],
                "corrupt_references": ["ZZZZZ", "YYYYY", "XXXXX"],
                "expect_missing": False,
            }
        )
        self.assertEqual(clean_v, "ABCDE, FGHIJ, KLMNO")
        self.assertEqual(corr_v, "ZZZZZ, YYYYY, XXXXX")
        self.assertEqual(cands_v, ["ABCDE, FGHIJ, KLMNO", "ZZZZZ, YYYYY, XXXXX"])
        self.assertTrue(is_mh_v)


if __name__ == "__main__":
    unittest.main()
