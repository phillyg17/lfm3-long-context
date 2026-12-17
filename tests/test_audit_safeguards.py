"""Regression checks for immutable runs, source identity, and measurement claims."""
import argparse
from contextlib import redirect_stdout
import io
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from lfm3_lc.provenance import (
    execution_identity, require_incomplete_run, write_new_json,
    validate_frozen_head_groups, summarize_memory_samples, validate_chunk_parity,
)


class AuditSafeguardTests(unittest.TestCase):
    def test_completed_run_and_exclusive_write_preserve_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            require_incomplete_run(root)
            p = root / 'summary.json'
            write_new_json(p, {'original': True})
            original = p.read_bytes()
            with self.assertRaises(FileExistsError):
                require_incomplete_run(root)
            with self.assertRaises(FileExistsError):
                write_new_json(p, {'replacement': True})
            self.assertEqual(p.read_bytes(), original)

    def test_source_and_device_changes_alter_identity(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / 'src' / 'lfm3_lc'
            src.mkdir(parents=True)
            grader = src / 'scoring.py'
            grader.write_text('version = 1\n')
            script = root / 'eval.py'
            script.write_text('pass\n')
            first = execution_identity(root, script, 'cpu')
            self.assertEqual(first, execution_identity(root, script, 'cpu'))
            self.assertNotEqual(first, execution_identity(root, script, 'mps'))
            grader.write_text('version = 2\n')
            self.assertNotEqual(first, execution_identity(root, script, 'cpu'))

    def test_both_runners_bind_source_and_device(self):
        for name in ('run_ruler_screen', 'run_custom_probe_eval'):
            spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / (name + '.py'))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            args = argparse.Namespace(device='cpu', enable_thinking=False, max_new_tokens=16,
                temperature=0.0, top_p=0.95, seed=42, dtype='float32', attn_impl='sdpa',
                prefill_chunk=16, intervention_mode='none', logit_scale_c=0., logit_scale_l0=8192,
                think_budget_tokens=None, close_think_on_repeat=False)
            kwargs = dict(checkpoint_fp='test', dataset_meta={'items_manifest_sha256':'a',
                'prompts_gz_sha256':'b'}, selected_item_ids=['item'], args=args)
            first = mod.build_binding(**kwargs)
            self.assertIn('src/lfm3_lc/scoring.py', first['execution_identity']['source_sha256'])
            args.device = 'mps'
            self.assertNotEqual(first, mod.build_binding(**kwargs))

    def test_blinded_shard_summary_keeps_scores_off_stdout(self):
        spec = importlib.util.spec_from_file_location(
            'run_ruler_screen', ROOT / 'scripts' / 'run_ruler_screen.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        summary = dict(macro_official_score_pct=47.6, macro_strict_completion_pct=35.,
                       per_task={'probe': dict(official_score_pct=40., strict_completion_pct=20.,
                                              unclosed_think_rate_pct=0., cap_hit_rate_pct=0.,
                                              mean_output_tokens=8., p95_output_tokens=11.)})
        hidden, visible = io.StringIO(), io.StringIO()
        with redirect_stdout(hidden):
            mod.print_screen_summary(summary, suppress_live_scores=True)
        with redirect_stdout(visible):
            mod.print_screen_summary(summary, suppress_live_scores=False)
        self.assertEqual(hidden.getvalue().strip(), '[RULER screen] Complete. Saved verified run summary.')
        for value in ('47.60%', '35.00%', 'probe', '40.00%', '20.00%'):
            self.assertIn(value, visible.getvalue())

    def test_imported_head_selections_reject_unknown_or_overlapping_groups(self):
        for payload in ({}, {'search_groups': []}, {'search_groups':['g1']},
                        {'search_groups':['g2', 'g2']}):
            with self.assertRaises(ValueError):
                validate_frozen_head_groups(payload, ['g1'])
        self.assertEqual(validate_frozen_head_groups({'search_groups':['g2']}, ['g1']), ['g2'])

    def test_memory_samples_are_not_peaks_or_missing_zeroes(self):
        out = summarize_memory_samples([{'memory_measurements': {'mps_current_allocated_mb': 20}},
                                       {'memory_measurements': {'mps_current_allocated_mb': 30}}])
        self.assertEqual(out['max_sampled_mps_allocated_mb'], 30)
        self.assertIsNone(out['max_sampled_mps_driver_mb'])
        self.assertNotIn('peak_mps_allocated_mb', out)

    def test_chunk_parity_rejects_numeric_and_behavioral_failures(self):
        validate_chunk_parity(1e-5, True, atol=1e-4)
        for delta, top1, text in [(0.3125, True, True), (float('nan'), True, True),
                                   (0., False, True), (0., True, False)]:
            with self.assertRaises(RuntimeError):
                validate_chunk_parity(delta, top1, atol=1e-4, text_match=text)
        with self.assertRaises(ValueError):
            validate_chunk_parity(0., True, atol=float('inf'))


if __name__ == '__main__':
    unittest.main()
