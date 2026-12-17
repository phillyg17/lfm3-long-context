"""Unit tests for Retrieval v3 Phase 2A (todo_retrieval_phase2.md §2):
isolation, q1/q2 pairing, deterministic arm order, seed reset, prefix boundaries,
greedy argmax, baseline parity, no reference leakage, blinded operational logs,
resume safety, missing cells, capped answers, budget cutoff, and screening rule."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_retrieval_v3_phase1 as p1_an  # noqa: E402
from lfm3_lc.final_answer_scorer import extract_final_answer, score_final_answer_item  # noqa: E402
from lfm3_lc.phase2a import (  # noqa: E402
    PHASE2A_ARMS,
    PHASE2A_PREFIX_BYTES,
    PHASE2A_PREFIX_STR,
    build_phase2a_table_arm_schedule,
    build_rendered_arm_prompt,
    check_phase2a_budget_cutoff,
    evaluate_phase2a_screening_decision,
    generate_phase2a_32k_dataset,
    load_phase2a_dataset,
)
from lfm3_lc.retrieval_v3 import derive_group_seed, parse_prompt_rows  # noqa: E402
from lfm3_lc.runner import Lfm3LocalRunner  # noqa: E402
from run_retrieval_v3_phase2a_eval import verify_phase2a_saved_rows  # noqa: E402


class _TinyRunner(Lfm3LocalRunner):
    """Lightweight CPU Lfm3LocalRunner wrapping a tiny random Lfm3ForCausalLM for unit tests."""

    def __init__(self, tokenizer):
        cfg = AutoConfig.from_pretrained(str(ROOT / "models/LFM3-1.7B"), trust_remote_code=True)
        cfg.hidden_size = 64
        cfg.intermediate_size = 128
        cfg.num_attention_heads = 4
        cfg.num_key_value_heads = 2
        cfg.head_dim = 16
        cfg.vocab_size = len(tokenizer)
        cfg.pad_token_id = 0
        cfg.layer_types = ["conv", "full_attention", "conv", "sliding_attention"]
        cfg.num_hidden_layers = 4
        torch.manual_seed(99)
        self.model_dir = ROOT / "models/LFM3-1.7B"
        self.device = torch.device("cpu")
        self.dtype = torch.float32
        self.attn_implementation = "sdpa"
        self.tokenizer = tokenizer
        self.model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True).float()
        self.model.eval()
        self.eos_id = self.model.config.eos_token_id
        self.eos_ids = {int(self.eos_id)} if not isinstance(self.eos_id, list) else set(self.eos_id)
        self.end_think_id = int(self.tokenizer.convert_tokens_to_ids("</think>"))
        self.close_think_seq = [int(t) for t in self.tokenizer.encode("\n</think>\n", add_special_tokens=False)]


class Phase2ATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tokenizer = AutoTokenizer.from_pretrained(str(ROOT / "models/LFM3-1.7B"), local_files_only=True)
        cls.tiny_runner = _TinyRunner(cls.tokenizer)

    def test_isolation_and_reserved_seed_rejection(self):
        audit_p = ROOT / "data/retrieval_v3/phase2a/phase2a_isolation_audit.json"
        self.assertTrue(audit_p.is_file(), "Phase 2A isolation audit missing")
        audit = json.loads(audit_p.read_text(encoding="utf-8"))
        self.assertTrue(audit["audit_passed"])
        self.assertEqual(audit["collisions_with_prior"], 0)
        self.assertEqual(audit["collisions_timing_vs_dev"], 0)
        self.assertEqual(audit["cross_table_uuid_collisions"], 0)
        self.assertIn("data/retrieval_v3/phase1b/pilot_nested/prompts.jsonl.gz", audit["prior_files_checked"])
        self.assertIn("data/retrieval_v3/phase1b/eval_nested/prompts.jsonl.gz", audit["prior_files_checked"])
        self.assertTrue(audit["v2_confirm_and_transfer_untouched"])

        # Reject reserved confirmation seeds 320200-320299
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                generate_phase2a_32k_dataset(
                    tokenizer=self.tokenizer,
                    out_dir=Path(tmp) / "bad",
                    split_name="bad",
                    seeds=[320200],
                )

    def test_q1_q2_pairing_and_prefix_boundaries(self):
        items, prompts, meta = load_phase2a_dataset(ROOT / "data/retrieval_v3/phase2a/dev_32k")
        self.assertEqual(len(items), 8)
        self.assertEqual(meta["prefix_str"], "Answer:")
        self.assertEqual(bytes(meta["prefix_ascii_bytes"]), PHASE2A_PREFIX_BYTES)
        self.assertEqual(meta["prefix_token_ids"], [39630, 34])

        by_tq = {(it["table_id"], it["query_tag"]): it for it in items}
        tables = sorted({it["table_id"] for it in items})
        self.assertEqual(len(tables), 4)
        self.assertEqual(sum(by_tq[(t, "q1")]["pair1_first_in_body"] for t in tables), 2)

        for t in tables:
            q1 = by_tq[(t, "q1")]
            q2 = by_tq[(t, "q2")]
            self.assertEqual(q1["body_sha256"], q2["body_sha256"])
            self.assertEqual(q1["sampling_seed"], q2["sampling_seed"])
            self.assertEqual(q1["sampling_seed"], derive_group_seed(q1["base_group_id"], 42))
            self.assertEqual(q1["spans"]["input_tokens"], q2["spans"]["input_tokens"])
            self.assertEqual(q1["spans"]["prefixed_input_tokens"], q2["spans"]["prefixed_input_tokens"])
            self.assertEqual(q1["spans"]["prefixed_input_tokens"], q1["spans"]["input_tokens"] + 2)
            self.assertEqual(q1["spans"]["last_question_pos"], q2["spans"]["last_question_pos"])
            self.assertEqual(q1["spans"]["query_key_span"], q2["spans"]["query_key_span"])
            rows1, k1 = parse_prompt_rows(prompts[q1["item_id"]])
            rows2, k2 = parse_prompt_rows(prompts[q2["item_id"]])
            self.assertEqual(rows1, rows2)
            self.assertEqual(len(rows1), 560)
            self.assertEqual(k1, q1["key1"])
            self.assertEqual(k2, q2["key2"])

            # Verify prefix rendering leaves base tokens before prefix strictly unchanged
            r_a = build_rendered_arm_prompt(self.tokenizer, prompts[q1["item_id"]], "A")
            r_c = build_rendered_arm_prompt(self.tokenizer, prompts[q1["item_id"]], "C")
            self.assertEqual(r_a["base_rendered"], r_c["base_rendered"])
            self.assertEqual(r_c["rendered_with_prefix"], r_a["base_rendered"] + PHASE2A_PREFIX_STR)
            self.assertEqual(r_c["assistant_prefix_token_ids"], [39630, 34])
            self.assertEqual(r_c["total_input_tokens"], r_a["total_input_tokens"] + 2)

    def test_deterministic_latin_square_arm_order(self):
        expected_q_orders = [["q1", "q2"], ["q2", "q1"], ["q1", "q2"], ["q2", "q1"]]
        expected_first_arms = [
            ["A", "B", "C", "D"],
            ["B", "C", "D", "A"],
            ["C", "D", "A", "B"],
            ["D", "A", "B", "C"],
        ]
        for idx in range(4):
            s = build_phase2a_table_arm_schedule(idx)
            self.assertEqual(s["query_order"], expected_q_orders[idx])
            q_first, q_second = s["query_order"]
            self.assertEqual(s["arm_order_by_query"][q_first], expected_first_arms[idx])
            self.assertEqual(s["arm_order_by_query"][q_second], list(reversed(expected_first_arms[idx])))
            self.assertEqual(len(s["ordered_cells"]), 8)

    def test_seed_reset_greedy_argmax_and_baseline_parity(self):
        prompt = "What is the special magic uuid for 11111111-2222-4333-8444-555555555555?"
        orig_rend, _ = self.tiny_runner.render_prompt(prompt, enable_thinking=False)
        r_a = build_rendered_arm_prompt(self.tokenizer, prompt, "A")
        self.assertEqual(orig_rend, r_a["rendered_with_prefix"])

        # Arm A baseline parity & seed reset repeatability
        o1 = self.tiny_runner.generate_one(
            orig_rend, max_new_tokens=6, do_sample=True, temperature=0.6, top_p=0.95, seed=12345
        )
        o2 = self.tiny_runner.generate_one(
            r_a["rendered_with_prefix"], max_new_tokens=6, do_sample=True, temperature=0.6, top_p=0.95, seed=12345
        )
        self.assertEqual(o1["generated_token_ids"], o2["generated_token_ids"])

        # Greedy argmax is deterministic and invariant to seed
        g1 = self.tiny_runner.generate_one(
            r_a["rendered_with_prefix"], max_new_tokens=6, do_sample=False, temperature=0.0, top_p=1.0, seed=1
        )
        g2 = self.tiny_runner.generate_one(
            r_a["rendered_with_prefix"], max_new_tokens=6, do_sample=False, temperature=0.0, top_p=1.0, seed=999
        )
        self.assertEqual(g1["generated_token_ids"], g2["generated_token_ids"])
        # Verify step 0 literally equals argmax of model logits
        ids = self.tokenizer(r_a["rendered_with_prefix"], return_tensors="pt", add_special_tokens=False).input_ids
        with torch.no_grad():
            logits = self.tiny_runner.model(input_ids=ids).logits[0, -1, :]
        self.assertEqual(g1["generated_token_ids"][0], int(logits.argmax().item()))

    def test_no_reference_leakage_and_blinded_operational_logs(self):
        # Structural reference blindness: extract_final_answer takes no references
        gen = "Therefore, the UUID is 11111111-2222-4333-8444-555555555555."
        ext = extract_final_answer(gen, task="niah_multikey_3", prompt_text=None)
        self.assertEqual(ext.normalized_answer, "11111111-2222-4333-8444-555555555555")

        # Operational summary rejects live score leakage
        with tempfile.TemporaryDirectory() as tmp:
            ok_p = Path(tmp) / "ok.json"
            ok_p.write_text(json.dumps({"n_cells": 32, "operational_by_arm": {"A": {"cap_hits": 0}}}), encoding="utf-8")
            p1_an.check_operational_summary_no_scores(ok_p)

            bad_p = Path(tmp) / "bad.json"
            bad_p.write_text(json.dumps({"n_cells": 32, "operational_by_arm": {"A": {"final_answer_correct": 5}}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                p1_an.check_operational_summary_no_scores(bad_p)

    def test_capped_answers_and_prefix_sensitivity(self):
        prompt = "What is the special magic uuid for aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa mentioned in the provided text?"
        gold = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
        # Capped answer MUST score 0 even if gold UUID appears in text
        capped = score_final_answer_item(
            raw_generation=f"The answer is {gold} and more text...",
            task="niah_multikey_3",
            references=[gold],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=True,
            prompt_text=prompt,
        )
        self.assertEqual(capped["final_answer_correct"], 0)

        # Uncapped bare UUID after prefix scores 1 both continuation-only and displayed
        cont = score_final_answer_item(
            raw_generation=f" {gold}",
            task="niah_multikey_3",
            references=[gold],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=False,
            prompt_text=prompt,
        )
        disp = score_final_answer_item(
            raw_generation=f"Answer: {gold}",
            task="niah_multikey_3",
            references=[gold],
            thinking_requested=False,
            template_opened_think=False,
            hit_cap=False,
            prompt_text=prompt,
        )
        self.assertEqual(cont["final_answer_correct"], 1)
        self.assertEqual(disp["final_answer_correct"], 1)

    def test_resume_safety_missing_cells_and_mixed_backend_rejection(self):
        items, _, _ = load_phase2a_dataset(ROOT / "data/retrieval_v3/phase2a/dev_32k")
        items_by_id = {it["item_id"]: it for it in items}
        good_rows = []
        for it in items:
            for arm in ("A", "B", "C", "D"):
                good_rows.append(
                    {
                        "item_id": it["item_id"],
                        "arm": arm,
                        "provenance_binding_sha256": "bind123",
                        "device": "cuda",
                        "prompt_sha256": it["prompt_sha256"],
                        "max_new_tokens": 4096,
                        "seed_used": it["sampling_seed"],
                        "hook_call_counts": {},
                        "assistant_prefix": PHASE2A_ARMS[arm]["assistant_prefix"],
                    }
                )
        # Valid 32 cells pass
        verify_phase2a_saved_rows(
            rows=good_rows, items_by_id=items_by_id, expected_binding_sha="bind123", expected_device="cuda"
        )
        # Missing cell (31/32) rejected
        with self.assertRaises(ValueError):
            verify_phase2a_saved_rows(
                rows=good_rows[:-1], items_by_id=items_by_id, expected_binding_sha="bind123", expected_device="cuda"
            )
        # Duplicate cell rejected
        with self.assertRaises(ValueError):
            verify_phase2a_saved_rows(
                rows=good_rows + [good_rows[0]], items_by_id=items_by_id, expected_binding_sha="bind123", expected_device="cuda"
            )
        # Mixed backend rejected
        mixed = [dict(r) for r in good_rows]
        mixed[0]["device"] = "mps"
        with self.assertRaises(ValueError):
            verify_phase2a_saved_rows(
                rows=mixed, items_by_id=items_by_id, expected_binding_sha="bind123", expected_device="cuda"
            )
        # Wrong prompt hash rejected
        tampered = [dict(r) for r in good_rows]
        tampered[0]["prompt_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            verify_phase2a_saved_rows(
                rows=tampered, items_by_id=items_by_id, expected_binding_sha="bind123", expected_device="cuda"
            )

    def test_budget_cutoff_and_screening_rule(self):
        ok = check_phase2a_budget_cutoff(
            authorized_limit_usd=0.75,
            all_in_usd_per_hr=0.73,
            elapsed_pod_seconds=600.0,
            projected_next_batch_seconds=1800.0,
            export_buffer_seconds=180.0,
        )
        self.assertTrue(ok["allowed"])

        blocked = check_phase2a_budget_cutoff(
            authorized_limit_usd=0.75,
            all_in_usd_per_hr=0.73,
            elapsed_pod_seconds=3000.0,
            projected_next_batch_seconds=1000.0,
            export_buffer_seconds=180.0,
        )
        self.assertFalse(blocked["allowed"])

        # Screening rule: C fails because displayed_net_gain == 0; D qualifies and beats B by net_gain
        dec = evaluate_phase2a_screening_decision(
            arm_metrics={
                "A": {"cap_hits": 2, "median_latency_s": 60.0},
                "B": {"net_gain_vs_A": 2, "tables_improved_vs_A": 2, "item_losses_vs_A": 0, "cap_hits": 1, "displayed_net_gain_vs_A": 2, "median_latency_s": 50.0},
                "C": {"net_gain_vs_A": 3, "tables_improved_vs_A": 3, "item_losses_vs_A": 0, "cap_hits": 0, "displayed_net_gain_vs_A": 0, "median_latency_s": 20.0},
                "D": {"net_gain_vs_A": 3, "tables_improved_vs_A": 2, "item_losses_vs_A": 0, "cap_hits": 1, "displayed_net_gain_vs_A": 3, "median_latency_s": 30.0},
            }
        )
        self.assertEqual(dec["selected_arm"], "D")
        self.assertEqual(dec["qualifying_arms_ranked"], ["D", "B"])
        self.assertFalse(dec["per_arm_checks"]["C"]["qualifies"])

        # Screening rule: cap increase disqualifies even with +4 gain
        dec_cap = evaluate_phase2a_screening_decision(
            arm_metrics={
                "A": {"cap_hits": 1, "median_latency_s": 40.0},
                "B": {"net_gain_vs_A": 1, "tables_improved_vs_A": 1, "item_losses_vs_A": 0, "cap_hits": 0, "displayed_net_gain_vs_A": 1, "median_latency_s": 30.0},
                "C": {"net_gain_vs_A": 4, "tables_improved_vs_A": 3, "item_losses_vs_A": 0, "cap_hits": 2, "displayed_net_gain_vs_A": 4, "median_latency_s": 20.0},
                "D": {"net_gain_vs_A": 2, "tables_improved_vs_A": 1, "item_losses_vs_A": 0, "cap_hits": 0, "displayed_net_gain_vs_A": 2, "median_latency_s": 20.0},
            }
        )
        self.assertIsNone(dec_cap["selected_arm"])
        self.assertEqual(dec_cap["decision"], "RETAIN_BASELINE_A")


if __name__ == "__main__":
    unittest.main()
