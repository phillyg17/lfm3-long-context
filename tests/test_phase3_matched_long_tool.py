"""Regression tests for chunking, baseline parity, and stale guard rows."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_phase3_local_guards as guards


class MatchedToolTests(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.out = Path(td.name)
        self.items = [dict(item_id=f"item_{i}", prompt_sha256=f"hash_{i}", messages=[], tools=[])
                      for i in range(200)]
        self.row = dict(raw_generation="ok", input_tokens=16900, output_tokens=1, hit_cap=False,
                        generated_token_ids=[10], stop_reason="eos", total_seconds=0.1)
        self.baseline = {it["item_id"]: self.row.copy() for it in self.items}
        self.calls = []
        tokenizer = SimpleNamespace(apply_chat_template=lambda *a, **kw: "prompt",
                                    decode=lambda *a, **kw: "ok")
        self.runner = SimpleNamespace(model=SimpleNamespace(), tokenizer=tokenizer,
                                      device=torch.device("mps"), dtype=torch.bfloat16,
                                      attn_implementation="sdpa", generate_one=self.generate)
        for name, kwargs in [
            ("generate_long_agent_tool_history_items", dict(return_value=self.items)),
            ("_long_baseline", dict(return_value=(self.baseline, {}))),
            ("set_lora_enabled", dict(side_effect=lambda model, flag: setattr(model, "on", flag))),
            ("_long_grade", dict(return_value=dict(passed=1, schema_valid=1, tool_name_match=1))),
        ]:
            mock = patch.object(guards, name, **kwargs)
            mock.start()
            self.addCleanup(mock.stop)

    def generate(self, prompt, **kwargs):
        self.calls.append((self.runner.model.on, kwargs))
        return self.row.copy()

    def test_both_batches_and_lora_receive_identical_settings(self):
        summary = guards._run_long_tool(self.runner, self.out)
        self.assertEqual(summary["n_pairs"], 200)
        self.assertEqual(len(summary["adapter_off_token_hashes"]), 6)
        self.assertEqual(len(self.calls), 206)
        for i, j in enumerate([0, 1, 2, 100, 101, 102]):
            self.assertEqual(self.calls[i], (False, self.calls[6 + j][1]))
        for i, (enabled, options) in enumerate(self.calls):
            self.assertEqual(enabled, i >= 6)
            self.assertEqual(options["prefill_chunk_size"], 4096)
            self.assertFalse(options["do_sample"])
            self.assertEqual(options["max_new_tokens"], 256)
        # A previous run with different chunking must never be resumed.
        path = self.out / "long_tool_manifest.json"
        manifest = json.loads(path.read_text())
        manifest["generation"]["prefill_chunk_size"] = None
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "settings changed"):
            guards._run_long_tool(self.runner, self.out)

    def test_token_mismatch_stops_before_candidate_even_if_text_matches(self):
        self.baseline["item_100"]["generated_token_ids"] = [11]
        with self.assertRaisesRegex(ValueError, "parity failed"):
            guards._run_long_tool(self.runner, self.out)
        self.assertFalse(any(flag for flag, _ in self.calls))
        self.assertFalse((self.out / "long_tool_summary.json").exists())

    def test_legacy_response_file_cannot_be_reused(self):
        (self.out / "long_tool_lora_responses.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "Unbound"):
            guards._run_long_tool(self.runner, self.out)
        self.assertEqual(self.calls, [])
