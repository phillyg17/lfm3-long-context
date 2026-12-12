import math
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lfm3_lc.custom_probes import (
    check_partition_disjointness,
    generate_mk_interference_probes,
    generate_vt_multihop_probes,
)
from lfm3_lc.mechanistic import (
    NOPE_CHANNELS,
    ROT_CHANNELS,
    decompose_qk_logits,
    summarize_query_row_metrics,
)


class _WhitespaceMockTokenizer:
    """Fast deterministic tokenizer for unit-testing probe generation without loading weights."""

    def encode(self, text: str, add_special_tokens: bool = False):
        return [abs(hash(w)) % 10000 for w in text.split()]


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
        # Head 0 strongly attends to evidence pos 10 via NoPE channel
        ln[0, 10] = 6.0
        lr[0, 10] = 2.0
        lt[0, 10] = 8.0
        # Distractor at pos 20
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
        # Uniform head 1 should have normalized entropy ~ 1.0
        self.assertAlmostEqual(rows[1]["norm_entropy"], 1.0, places=4)


class CustomProbesTests(unittest.TestCase):
    def test_mk_interference_disjoint_and_aligned(self):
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
        # 2 groups * (2*3 factorial + 1 short + 1 missing) = 16 items
        self.assertEqual(len(m_dev), 16)
        self.assertEqual(len(p_dev), 16)
        self.assertTrue(check_partition_disjointness(m_dev, m_conf)["disjoint"])
        fact = [r for r in m_dev if r["variant_type"] == "factorial"]
        self.assertEqual(len(fact), 12)
        for r in fact:
            self.assertEqual(len(r["evidence_token_spans"]), 1)
            self.assertIsNotNone(r["corrupt_prompt_sha256"])

    def test_vt_multihop_disjoint_and_hop_spans(self):
        tok = _WhitespaceMockTokenizer()
        m_dev, _ = generate_vt_multihop_probes(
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
        h4 = [r for r in m_dev if r["variant_type"] == "factorial" and r["num_hops"] == 4]
        self.assertEqual(len(h4), 4)
        for r in h4:
            # 4 hops => 5 statements (root + 4 pointer hops)
            self.assertEqual(len(r["evidence_token_spans"]), 5)
            self.assertEqual(len(r["references"]), 5)
            self.assertIsNotNone(r["corrupt_prompt_sha256"])


if __name__ == "__main__":
    unittest.main()
