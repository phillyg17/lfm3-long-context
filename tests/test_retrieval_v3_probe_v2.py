"""Regression checks for the supplementary UUID-only and positional measurements."""
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_retrieval_v3_probe_v2 as v2


class TestUuidProbe(unittest.TestCase):
    def setUp(self):
        # Three rows with gaps for boilerplate. Middle row is the target.
        self.layout = {
            "rows": [[[2, 4], [5, 6]], [[7, 9], [10, 11]], [[12, 13], [14, 15]]],
            "question_start": 16,
            "landmarks": {"first": 1, "target": 2, "position75": 3,
                          "original_first": 3, "original75": 1},
        }
        self.x = torch.tensor([[12, 3, 2, 5, 11, 4, 3, 6, 1, 10, 8, 2, 7, 3, 4, 1, 13, 14.]])
        self.rot = torch.zeros_like(self.x)
        self.rot[0, [2, 7, 10, 12]] = torch.tensor([20., 1., 2., 3.])

    def test_only_other_uuid_tokens_can_win(self):
        result = v2.measure_uuid(self.x, self.rot, self.x-self.rot, self.layout)[0]
        comp = result["comparisons"]
        self.assertEqual(comp["any"]["target"]["pos"], 10)
        self.assertEqual(comp["any"]["competitor"]["pos"], 12)
        self.assertEqual(comp["any"]["margin"], {"total": 1, "rot": -1, "nope": 2})
        self.assertEqual(comp["key"]["target_rank"], 2)
        self.assertEqual(comp["key"]["margin"]["total"], -1)
        self.assertEqual(comp["value"]["competitor"]["pos"], 5)  # earlier tied value
        self.assertEqual(comp["value"]["margin"]["total"], 4)
        self.assertAlmostEqual(comp["value"]["target_mass"], self.x.softmax(-1)[0,10].item())
        marks = result["landmarks"]
        self.assertEqual(marks["original75"], marks["first"])
        self.assertEqual(marks["original_first"], marks["position75"])
        self.assertNotEqual(marks["first"], marks["position75"])

    def test_invalid_span_or_inconsistent_channels_fails_closed(self):
        from copy import deepcopy
        for bad in ([4,4], [2,4], [15,17], [-1,1]):
            layout = deepcopy(self.layout)
            layout["rows"][2][1] = bad
            with self.assertRaises(ValueError):
                v2.token_pools(layout, 18)
        with self.assertRaises(ValueError):
            v2.measure_uuid(self.x, self.rot, self.x, self.layout)

    def test_pilot_rendering_separates_identity_and_position(self):
        tokenizer = v2.AutoTokenizer.from_pretrained(v2.MODEL, local_files_only=True)
        from lfm3_lc.retrieval_v3 import generate_phase1_dataset
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            data = Path(td)
            generate_phase1_dataset(tokenizer=tokenizer, out_dir=data, split_name="test",
                                    n_groups=1, n_rows=12, variants=("A","B","F"), seed_start=922222)
            trials, meta = v2.prepare(tokenizer, data, 1, "ABF")
        pos = meta["landmark_rows_1based"]["idx_75"]
        for item, _, spans in trials:
            layout = spans["uuid_layout"]
            marks = layout["landmarks"]
            self.assertEqual(marks["position75"], pos)
            self.assertEqual(marks["original75"], 1 if item["variant"] == "B" else pos)
            labels, pools = v2.token_pools(layout, spans["input_tokens"])
            self.assertFalse(labels[layout["question_start"]:].any())
            self.assertFalse(labels[:spans["first_row_span"][0]].any())
            for field, (gold, other) in pools.items():
                self.assertEqual(set(abs(labels[gold])), {marks["target"]})
                self.assertNotIn(marks["target"], abs(labels[other]))
                self.assertEqual(len(set(abs(labels[other]))), 11)

    def test_real_hook_restores_forwards_and_preserves_logits_under_scaling(self):
        from transformers import AutoConfig, AutoModelForCausalLM
        from lfm3_lc.runner import global_logit_scale_intervention
        cfg = AutoConfig.from_pretrained(v2.MODEL, trust_remote_code=True, local_files_only=True)
        cfg.hidden_size, cfg.intermediate_size, cfg.head_dim = 128, 256, 32
        cfg.num_attention_heads, cfg.num_key_value_heads, cfg.vocab_size = 4, 2, 256
        cfg.pad_token_id, cfg.bos_token_id, cfg.eos_token_id = 0, 1, 2
        cfg._attn_implementation = "sdpa"
        hook = v2.load_hook()
        spans = {"uuid_layout": self.layout, "bos_header_span": [0,2], "query_key_span": [17,18]}
        for idx, prefix in enumerate(("first","target","swap75")):
            key, value = self.layout["rows"][idx]
            spans.update({prefix+"_key_span": key, prefix+"_value_span": value,
                          prefix+"_row_span": [key[0], value[1]]})
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(123)
            model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True).eval()
            original = [model.model.layers[i].self_attn.forward for i in v2.GLOBAL_LAYERS]
            ids = torch.randint(1, 200, (1, 21))
            with global_logit_scale_intervention(model, c=0.10, l0=8):
                _, expected = v2.chunked_prefill_with_cache(model, ids, prefill_chunk_size=9)
            with hook.phase1_streaming_probe_context(
                    model, capture_positions=[18,20], spans=spans, logit_scale_c=0.10,
                    logit_scale_l0=8) as state:
                _, actual = v2.chunked_prefill_with_cache(model, ids, prefill_chunk_size=9)
            torch.testing.assert_close(actual, expected, atol=1e-4, rtol=0)
            self.assertEqual(original, [model.model.layers[i].self_attn.forward for i in v2.GLOBAL_LAYERS])
            self.assertEqual(len(state["telemetry"]), 12)
            for heads in state["telemetry"].values():
                for head in heads:
                    self.assertIn("legacy", head)
                    self.assertIn(head["uuid"]["comparisons"]["any"]["competitor"]["row"], (1,3))


if __name__ == "__main__":
    unittest.main()
