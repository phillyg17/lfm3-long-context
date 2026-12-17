"""Hermetic unit tests for Phase 3 pure-PyTorch LoRA, exact loss, data isolation, and decision rules."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lfm3_lc.lora import (  # noqa: E402
    LoRAConfig,
    attach_lora,
    count_lora_parameters,
    exact_answer_only_loss,
    iter_lora_modules,
    load_lora_adapter,
    merge_lora,
    save_lora_adapter,
    set_lora_enabled,
    unmerge_lora,
)
from lfm3_lc.phase3_lora import (  # noqa: E402
    audit_phase3_isolation,
    evaluate_local_gate,
    evaluate_phase3_final_decision,
    grade_local_gate_item,
)


def _tiny_lfm3(dtype: torch.dtype = torch.float32) -> AutoModelForCausalLM:
    cfg = AutoConfig.from_pretrained(str(ROOT / "models" / "LFM3-1.7B"), trust_remote_code=True)
    cfg.vocab_size = 256
    cfg.pad_token_id = 0
    cfg.bos_token_id = 1
    cfg.eos_token_id = 2
    cfg.hidden_size = 64
    cfg.intermediate_size = 128
    cfg.num_hidden_layers = 6
    cfg.num_attention_heads = 4
    cfg.num_key_value_heads = 2
    cfg.head_dim = 16
    cfg.layer_types = ["conv", "conv", "full_attention", "conv", "sliding_attention", "full_attention"]
    cfg.sliding_window = 8
    cfg.conv_L_cache = 4
    cfg.use_cache = False
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(123)
    return AutoModelForCausalLM.from_config(cfg, trust_remote_code=True).to(dtype)


class TestPhase3LoRA(unittest.TestCase):
    def test_lora_attach_parity_backward_merge_and_io(self) -> None:
        model = _tiny_lfm3(torch.bfloat16)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        cfg = LoRAConfig(r=4, alpha=8.0, dropout=0.0, layer_indices=(2, 4, 5), init_seed=42)
        attach_lora(model, cfg)

        stats = count_lora_parameters(model)
        self.assertEqual(stats["num_lora_modules"], 12)
        self.assertGreater(stats["trainable_params"], 0)

        torch.manual_seed(0)
        prompt = torch.randint(3, 256, (1, 20))
        answer = torch.randint(3, 256, (1, 6))
        full = torch.cat([prompt, answer], dim=1)

        # Adapter-off vs zero-B-init parity must be exact 0.0
        model.eval()
        with torch.no_grad():
            set_lora_enabled(model, False)
            logits_off = model(input_ids=full, use_cache=False).logits
            set_lora_enabled(model, True)
            logits_init = model(input_ids=full, use_cache=False).logits
        self.assertEqual((logits_init - logits_off).abs().max().item(), 0.0)

        # Two training steps verify nonzero grads on all A and B and zero grads on frozen backbone
        model.train()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
        for step in range(2):
            opt.zero_grad()
            loss, ans_len = exact_answer_only_loss(model, prompt, answer)
            self.assertEqual(ans_len, 6)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            frozen_with_grad = sum(1 for p in model.parameters() if not p.requires_grad and p.grad is not None)
            self.assertEqual(frozen_with_grad, 0)
            if step == 1:
                for _, mod in iter_lora_modules(model):
                    self.assertGreater(mod.lora_A.grad.abs().sum().item(), 0.0)
                    self.assertGreater(mod.lora_B.grad.abs().sum().item(), 0.0)
            opt.step()

        # Adapter-off after training must still match pre-training logits bit-for-bit
        model.eval()
        with torch.no_grad():
            set_lora_enabled(model, False)
            logits_off_after = model(input_ids=full, use_cache=False).logits
            self.assertEqual((logits_off_after - logits_off).abs().max().item(), 0.0)

            # Active vs merged parity (within BF16 rounding) and unmerge restores exact 0.0
            set_lora_enabled(model, True)
            logits_active = model(input_ids=full, use_cache=False).logits
            self.assertGreater((logits_active - logits_off).abs().max().item(), 1e-3)

            merge_lora(model)
            logits_merged = model(input_ids=full, use_cache=False).logits
            self.assertLess((logits_merged - logits_active).abs().max().item(), 5e-2)

            unmerge_lora(model)
            set_lora_enabled(model, False)
            logits_unmerged_off = model(input_ids=full, use_cache=False).logits
            self.assertEqual((logits_unmerged_off - logits_off).abs().max().item(), 0.0)

            # Save + reload into a fresh identical backbone reproduces active logits exactly
            with tempfile.TemporaryDirectory() as tmp:
                receipt = save_lora_adapter(model, cfg, tmp)
                model2 = _tiny_lfm3(torch.bfloat16)
                load_lora_adapter(
                    model2,
                    tmp,
                    expected_weights_sha256=receipt["adapter_safetensors_sha256"],
                    expected_backbone_fingerprint=cfg.backbone_fingerprint,
                )
                model2.eval()
                logits_reloaded = model2(input_ids=full, use_cache=False).logits
                self.assertEqual((logits_reloaded - logits_active).abs().max().item(), 0.0)

    def test_exact_answer_only_loss_matches_full_sequence_labels(self) -> None:
        model = _tiny_lfm3(torch.float32)
        cfg = LoRAConfig(r=4, alpha=8.0, dropout=0.0, layer_indices=(2, 4, 5), init_seed=7)
        attach_lora(model, cfg)
        with torch.no_grad():
            for _, mod in iter_lora_modules(model):
                mod.lora_B.normal_(0.0, 0.02)

        torch.manual_seed(9)
        prompt = torch.randint(3, 256, (1, 24))
        answer = torch.randint(3, 256, (1, 7))
        full = torch.cat([prompt, answer], dim=1)
        labels = torch.cat([torch.full_like(prompt, -100), answer], dim=1)

        params = [p for p in model.parameters() if p.requires_grad]
        out_ref = model(input_ids=full, labels=labels, use_cache=False)
        out_ref.loss.backward()
        g_ref = [p.grad.clone() for p in params]
        for p in params:
            p.grad = None

        loss_fast, _ = exact_answer_only_loss(model, prompt, answer)
        loss_fast.backward()
        g_fast = [p.grad.clone() for p in params]

        self.assertAlmostEqual(out_ref.loss.item(), loss_fast.item(), places=6)
        max_diff = max((a - b).abs().max().item() for a, b in zip(g_ref, g_fast))
        self.assertLess(max_diff, 1e-6)

    def test_rejects_conv_layer_target(self) -> None:
        model = _tiny_lfm3(torch.float32)
        with self.assertRaises(ValueError):
            attach_lora(model, LoRAConfig(r=4, alpha=8.0, layer_indices=(0, 2)))

    def test_isolation_audit_catches_collisions(self) -> None:
        u = "12345678-1234-4234-8234-123456789abc"
        ok = audit_phase3_isolation(
            train_rows=[{"prompt_sha256": "a", "user_prompt": "clean train"}],
            gate_rows=[{"prompt_sha256": "b", "user_prompt": "clean gate"}],
            historical_prompt_hashes={"h"},
            historical_uuids={u},
        )
        self.assertTrue(ok["audit_passed"])

        bad = audit_phase3_isolation(
            train_rows=[{"prompt_sha256": "a", "user_prompt": f"leaked {u}"}],
            gate_rows=[{"prompt_sha256": "b", "user_prompt": "clean gate"}],
            historical_prompt_hashes={"h"},
            historical_uuids={u},
        )
        self.assertFalse(bad["audit_passed"])
        self.assertEqual(bad["train_vs_hist_uuid_collisions"], 1)

    def test_local_gate_grader_and_decision_rules(self) -> None:
        vt_item = {"task": "ctrl_vt", "references": ["ABCD", "EFGH", "JKLM"]}
        self.assertEqual(grade_local_gate_item(vt_item, "ABCD, EFGH, JKLM", hit_cap=False)["correct"], 1)
        self.assertEqual(grade_local_gate_item(vt_item, "ABCD, EFGH", hit_cap=False)["correct"], 0)
        self.assertEqual(grade_local_gate_item(vt_item, "ABCD, EFGH, JKLM", hit_cap=True)["correct"], 0)

        freq_item = {"task": "ctrl_freq", "references": ["balixor", "corenan", "delulas"]}
        self.assertEqual(grade_local_gate_item(freq_item, "balixor, corenan, delulas", hit_cap=False)["correct"], 1)
        self.assertEqual(
            grade_local_gate_item(freq_item, "thinking\n</think>\nbalixor, corenan, delulas", hit_cap=False)["correct"],
            1,
        )

        g_pass = evaluate_local_gate(
            dense_net_gain=10,
            control_net_delta=0,
            first_row_losses=0,
            dense_cap_delta=0,
            short_tool_passes_ni=True,
            short_tool_new_schema_failures=0,
            ifeval_passes_ni=True,
            long_tool_passes_ni=True,
        )
        self.assertEqual(g_pass["decision"], "PROCEED_TO_128K_HOLDOUT")

        g_fail = evaluate_local_gate(
            dense_net_gain=3,
            control_net_delta=0,
            first_row_losses=0,
            dense_cap_delta=0,
            short_tool_passes_ni=True,
            short_tool_new_schema_failures=0,
            ifeval_passes_ni=True,
            long_tool_passes_ni=True,
        )
        self.assertEqual(g_fail["decision"], "STOP_RETAIN_BASELINE_LOCAL_GATE_FAIL")

        f_pass = evaluate_phase3_final_decision(
            integrity_ok=True,
            fac_macro_diff_pp=8.2,
            fac_ci_low_pp=3.1,
            strict_macro_diff_pp=6.5,
            strict_ci_low_pp=2.0,
            mk3_net_gain=7,
            worst_task_fac_diff_pp=-5.0,
            all_preservation_guards_passed=True,
            latency_ratio=0.92,
            peak_vram_ratio=1.00,
        )
        self.assertEqual(f_pass["decision"], "PASS_ADOPT_LORA")

        f_fail = evaluate_phase3_final_decision(
            integrity_ok=True,
            fac_macro_diff_pp=4.2,
            fac_ci_low_pp=0.5,
            strict_macro_diff_pp=3.5,
            strict_ci_low_pp=0.2,
            mk3_net_gain=5,
            worst_task_fac_diff_pp=0.0,
            all_preservation_guards_passed=True,
            latency_ratio=0.98,
            peak_vram_ratio=1.00,
        )
        self.assertEqual(f_fail["decision"], "RETAIN_BASELINE")


if __name__ == "__main__":
    unittest.main()
