"""Unit tests for Retrieval v3 Phase 1B (prompt isolation, paired seeds, cache order,
query-switch labels, span mapping, and hook parity/cleanup)."""

from __future__ import annotations

import json
import random
import sys
import unittest
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from lfm3_lc.mechanistic import chunked_prefill_with_cache  # noqa: E402
from lfm3_lc.phase1b import (  # noqa: E402
    build_phase1b_span_layout,
    evaluate_query_switch_table,
    first_distinguishing_token_index,
    load_phase1b_dataset,
    locate_natural_uuid_token_span,
    measure_phase1b_query_row,
    phase1b_streaming_probe_context,
    score_candidates_from_preserved_cache,
    score_single_candidate_independent_prefill,
    verify_phase1b_probe_parity,
)
from lfm3_lc.retrieval_v3 import (  # noqa: E402
    HEADER_TEXT,
    _deterministic_uuid,
    _question_text,
    _row_text,
    derive_group_seed,
    load_phase1_dataset,
    parse_prompt_rows,
)
from run_retrieval_v3_phase1b_seeds import build_seed_schedule  # noqa: E402


def _build_tiny_lfm3_model():
    cfg = AutoConfig.from_pretrained(str(ROOT / "models/LFM3-1.7B"), trust_remote_code=True)
    cfg.hidden_size = 64
    cfg.intermediate_size = 128
    cfg.num_attention_heads = 4
    cfg.num_key_value_heads = 2
    cfg.head_dim = 16
    cfg.vocab_size = 256
    cfg.pad_token_id = 0
    cfg.layer_types = ["conv", "full_attention", "conv", "sliding_attention"]
    cfg.num_hidden_layers = 4
    torch.manual_seed(321)
    model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True).float()
    model.eval()
    return model


class Phase1BTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tokenizer = AutoTokenizer.from_pretrained(str(ROOT / "models/LFM3-1.7B"), local_files_only=True)
        cls.tiny_model = _build_tiny_lfm3_model()

    def test_prompt_isolation_and_nested_symmetry(self):
        audit_p = ROOT / "data/retrieval_v3/phase1b/phase1b_isolation_audit.json"
        self.assertTrue(audit_p.is_file(), "Phase 1B isolation audit missing")
        audit = json.loads(audit_p.read_text(encoding="utf-8"))
        self.assertTrue(audit["audit_passed"])
        self.assertEqual(audit["collisions_with_prior"], 0)
        self.assertEqual(audit["collisions_pilot_vs_eval"], 0)
        self.assertEqual(audit["cross_table_uuid_collisions"], 0)
        self.assertTrue(audit["v2_confirm_and_transfer_untouched"])

        items, prompts, _ = load_phase1b_dataset(ROOT / "data/retrieval_v3/phase1b/eval_nested")
        by_key = {(it["table_id"], it["length_label"], it["query_tag"]): it for it in items}
        tables = sorted({it["table_id"] for it in items})
        self.assertEqual(len(tables), 4)

        # Counterbalanced pair1_first_in_body: exactly 2 True, 2 False
        p1_flags = [by_key[(t, "16k", "q1")]["pair1_first_in_body"] for t in tables]
        self.assertEqual(sum(p1_flags), 2)

        for t in tables:
            # Verify q1/q2 byte-identical body, identical lengths & offsets, matched key/val token lengths
            for ln in ("16k", "32k", "64k", "128k"):
                q1 = by_key[(t, ln, "q1")]
                q2 = by_key[(t, ln, "q2")]
                self.assertEqual(q1["body_sha256"], q2["body_sha256"])
                self.assertEqual(q1["sampling_seed"], q2["sampling_seed"])
                self.assertEqual(q1["spans"]["input_tokens"], q2["spans"]["input_tokens"])
                self.assertEqual(q1["spans"]["last_question_pos"], q2["spans"]["last_question_pos"])
                self.assertEqual(q1["spans"]["last_prompt_pos"], q2["spans"]["last_prompt_pos"])
                self.assertEqual(q1["spans"]["query_key_span"], q2["spans"]["query_key_span"])
                self.assertEqual(len(q1["value1_token_ids"]), len(q1["value2_token_ids"]))
                self.assertNotEqual(q1["prompt_sha256"], q2["prompt_sha256"])
                # Confirm q1 and q2 differ ONLY in the final question key
                rows1, k1 = parse_prompt_rows(prompts[q1["item_id"]])
                rows2, k2 = parse_prompt_rows(prompts[q2["item_id"]])
                self.assertEqual(rows1, rows2)
                self.assertEqual(k1, q1["key1"])
                self.assertEqual(k2, q2["key2"])

            # Verify exact symmetric nesting: 16K core is centered inside 32K, 32K inside 64K, 64K inside 128K
            r16, _ = parse_prompt_rows(prompts[by_key[(t, "16k", "q1")]["item_id"]])
            r32, _ = parse_prompt_rows(prompts[by_key[(t, "32k", "q1")]["item_id"]])
            r64, _ = parse_prompt_rows(prompts[by_key[(t, "64k", "q1")]["item_id"]])
            r128, _ = parse_prompt_rows(prompts[by_key[(t, "128k", "q1")]["item_id"]])
            self.assertEqual(r32[140:420], r16)
            self.assertEqual(r64[280:840], r32)
            self.assertEqual(r128[560:1680], r64)

    def test_paired_seed_derivation(self):
        items, _, _ = load_phase1_dataset(ROOT / "data/retrieval_v3/phase1_local_16k")
        sched = build_seed_schedule(items, run_seeds=[43, 44], variants=("A", "B"))
        self.assertEqual(len(sched), 64)
        by_rs_g = {}
        for e in sched:
            by_rs_g.setdefault((e["run_seed"], e["base_group_id"]), []).append(e)
        self.assertEqual(len(by_rs_g), 32)
        for (rs, g), pair in by_rs_g.items():
            self.assertEqual(len(pair), 2)
            self.assertEqual({p["variant"] for p in pair}, {"A", "B"})
            exp = derive_group_seed(g, run_seed=rs)
            self.assertEqual(pair[0]["derived_seed"], exp)
            self.assertEqual(pair[1]["derived_seed"], exp)
            self.assertNotEqual(exp, derive_group_seed(g, run_seed=42))

    def test_cache_order_invariance_and_non_mutation(self):
        torch.manual_seed(7)
        prompt_ids = torch.randint(1, 240, (1, 48), dtype=torch.long)
        cand1 = [11, 22, 33, 44, 55]
        cand2 = [66, 77, 88, 99, 101]

        ind1 = score_single_candidate_independent_prefill(
            model=self.tiny_model, prompt_ids=prompt_ids, candidate_ids=cand1, prefill_chunk_size=16
        )
        ind2 = score_single_candidate_independent_prefill(
            model=self.tiny_model, prompt_ids=prompt_ids, candidate_ids=cand2, prefill_chunk_size=16
        )

        pkv, last_logits = chunked_prefill_with_cache(self.tiny_model, prompt_ids, prefill_chunk_size=16)
        fwd = score_candidates_from_preserved_cache(
            model=self.tiny_model,
            past_kv=pkv,
            last_logits=last_logits,
            prompt_len=48,
            candidate_token_seqs=[("v1", cand1), ("v2", cand2)],
            device=torch.device("cpu"),
        )
        # Re-run in reversed order on the EXACT SAME `pkv` to prove zero mutation or order leakage!
        rev = score_candidates_from_preserved_cache(
            model=self.tiny_model,
            past_kv=pkv,
            last_logits=last_logits,
            prompt_len=48,
            candidate_token_seqs=[("v2", cand2), ("v1", cand1)],
            device=torch.device("cpu"),
        )

        for label, ind in (("v1", ind1), ("v2", ind2)):
            for a, b, c in zip(ind["token_logps"], fwd[label]["token_logps"], rev[label]["token_logps"]):
                self.assertAlmostEqual(a, b, places=5)
                self.assertAlmostEqual(b, c, places=6)

    def test_query_switch_labels_and_ties(self):
        ok = evaluate_query_switch_table(q1_sum_v1=-10.0, q1_sum_v2=-15.0, q2_sum_v1=-16.0, q2_sum_v2=-11.0)
        self.assertTrue(ok["switched_both_directions"])
        self.assertEqual(ok["switch_status"], "switched_both_correct")
        self.assertAlmostEqual(ok["D_q1"], 5.0)
        self.assertAlmostEqual(ok["D_q2"], -5.0)
        self.assertAlmostEqual(ok["D_diff_q1_minus_q2"], 10.0)
        self.assertFalse(ok["has_tie"])

        fixed1 = evaluate_query_switch_table(q1_sum_v1=-10.0, q1_sum_v2=-12.0, q2_sum_v1=-10.0, q2_sum_v2=-13.0)
        self.assertFalse(fixed1["switched_both_directions"])
        self.assertEqual(fixed1["switch_status"], "fixed_value1")

        inv = evaluate_query_switch_table(q1_sum_v1=-15.0, q1_sum_v2=-10.0, q2_sum_v1=-10.0, q2_sum_v2=-15.0)
        self.assertFalse(inv["switched_both_directions"])
        self.assertEqual(inv["switch_status"], "switched_inverted")

        tie = evaluate_query_switch_table(q1_sum_v1=-10.0, q1_sum_v2=-10.0, q2_sum_v1=-15.0, q2_sum_v2=-11.0)
        self.assertFalse(tie["switched_both_directions"])
        self.assertTrue(tie["has_tie"])
        self.assertEqual(tie["switch_status"], "tie")

    def test_span_mapping_causal_softmax_and_natural_locator(self):
        rng = random.Random(311009)
        rows = [(_deterministic_uuid(rng), _deterministic_uuid(rng)) for _ in range(12)]
        q_key, gold_val = rows[5]
        _, wrong_val = rows[2]
        raw_prompt = HEADER_TEXT + "".join(_row_text(k, v) for k, v in rows) + _question_text(q_key, variant="A")
        rendered = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": raw_prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        layout = build_phase1b_span_layout(
            tokenizer=self.tokenizer,
            rendered_prompt=rendered,
            rows=rows,
            requested_row_1based=6,
            alternate_row_1based=8,
            query_key=q_key,
            actual_wrong_row_1based=3,
        )
        self.assertLessEqual(layout["bos_header_span"][1], layout["rows"][0][0][0])
        self.assertIn("actual_wrong", layout["landmarks"])
        self.assertEqual(layout["landmarks"]["actual_wrong"], 3)

        # Synthetic logits: verify full causal softmax normalization and wrong-row tracking
        K = layout["input_tokens"] + 5
        torch.manual_seed(0)
        rot = torch.randn(4, K)
        nope = torch.randn(4, K)
        tot = rot + nope
        out = measure_phase1b_query_row(logits_total=tot, logits_rot=rot, logits_nope=nope, layout=layout)
        self.assertEqual(len(out), 4)
        self.assertIn("actual_wrong", out[0]["landmarks"])
        self.assertGreater(out[0]["regions"]["generated_prefix_mass"], 0.0)
        self.assertGreater(out[0]["regions"]["final_question_mass"], 0.0)

        # Natural UUID token span locator
        gen_text = f"Looking through the text, the paired value is: {wrong_val}."
        gen_ids = self.tokenizer.encode(gen_text, add_special_tokens=False)
        loc = locate_natural_uuid_token_span(
            tokenizer=self.tokenizer,
            generated_token_ids=gen_ids,
            raw_generation=gen_text,
            target_uuid=wrong_val,
        )
        self.assertIsNotNone(loc)
        dec = self.tokenizer.decode(loc["span_token_ids"], skip_special_tokens=True).lower()
        self.assertIn(wrong_val.lower(), dec)

        # Distinguishing token helper
        self.assertEqual(first_distinguishing_token_index([1, 2, 3], [1, 2, 9]), 2)
        self.assertEqual(first_distinguishing_token_index([5, 2], [9, 2]), 0)

    def test_hook_parity_and_cleanup_on_exception(self):
        # Construct tiny synthetic layout matching a 48-token prompt
        prompt_ids = torch.randint(1, 240, (1, 48), dtype=torch.long)
        layout = {
            "input_tokens": 48,
            "bos_header_span": [0, 4],
            "final_question_span": [38, 45],
            "query_key_span": [40, 44],
            "question_start": 38,
            "last_question_pos": 44,
            "last_prompt_pos": 47,
            "rows": [[[4, 8], [8, 12]], [[14, 18], [18, 22]], [[24, 28], [28, 32]]],
            "row_full_spans": {"requested": [14, 22], "alternate": [24, 32], "first": [4, 12]},
            "landmarks": {"requested": 2, "alternate": 3, "first": 1},
        }
        orig_fwd = self.tiny_model.model.layers[1].self_attn.forward

        parity = verify_phase1b_probe_parity(
            model=self.tiny_model,
            input_ids=prompt_ids,
            layout=layout,
            capture_positions=[44, 47],
            prefill_chunk_size=16,
            expected_global_layers=(1,),
        )
        self.assertTrue(parity["passed"])
        self.assertLessEqual(parity["max_abs_diff"], 1e-5)
        self.assertEqual(self.tiny_model.model.layers[1].self_attn.forward, orig_fwd)
        self.assertNotIn("forward", self.tiny_model.model.layers[1].self_attn.__dict__)

        # Ensure hook is ALSO restored if an exception occurs inside the context!
        with self.assertRaises(RuntimeError):
            with phase1b_streaming_probe_context(
                self.tiny_model,
                capture_positions=[44],
                layout=layout,
                expected_global_layers=(1,),
            ):
                self.assertIn("forward", self.tiny_model.model.layers[1].self_attn.__dict__)
                raise RuntimeError("intentional failure")
        self.assertEqual(self.tiny_model.model.layers[1].self_attn.forward, orig_fwd)
        self.assertNotIn("forward", self.tiny_model.model.layers[1].self_attn.__dict__)


if __name__ == "__main__":
    unittest.main()
