"""Unit tests for causal-position attention-logit scaling math (todo.md §9)."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from lfm3_lc.runner import causal_logit_scale


class CausalLogitScaleTests(unittest.TestCase):
    def test_identity_at_short_lengths_and_c_zero(self):
        vis = torch.tensor([[1, 128, 4096, 8192]])
        s_c0 = causal_logit_scale(vis, c=0.0, l0=8192)
        self.assertTrue(torch.allclose(s_c0, torch.ones_like(s_c0)))

        # Even with c > 0, N_t <= L0 MUST be exact 1.0 (strict short-context identity)
        s_short = causal_logit_scale(vis, c=0.20, l0=8192)
        self.assertTrue(torch.allclose(s_short, torch.ones_like(s_short)))

    def test_exact_log_formula_and_upper_cap(self):
        vis = torch.tensor([[8192, 16384, 32768, 65536, 131072, 10_000_000]])
        s = causal_logit_scale(vis, c=0.10, l0=8192, max_scale=1.5)
        self.assertAlmostEqual(float(s[0, 0]), 1.0, places=6)
        self.assertAlmostEqual(float(s[0, 1]), 1.0 + 0.10 * math.log(2.0), places=6)
        self.assertAlmostEqual(float(s[0, 4]), 1.0 + 0.10 * math.log(16.0), places=6)
        self.assertAlmostEqual(float(s[0, 5]), 1.5, places=6)


if __name__ == "__main__":
    unittest.main()
