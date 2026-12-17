"""Regression checks for Phase 2B.1. No GPU or weight loading."""
import gzip
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_retrieval_v3_phase2b1 as prep


class ConstructionTests(unittest.TestCase):
    def test_old_far_allocations_rejected(self):
        # Even table suffix collides with gap, odd table suffix with prefix.
        with self.assertRaises(ValueError):
            prep.check_intervals([(54000,111000),(102000,102400)], 120000)
        with self.assertRaises(ValueError):
            prep.check_intervals([(2000,59000),(54000,60000)], 120000)
        with self.assertRaises(ValueError):
            prep.check_intervals([(0,105001),(105000,120000)], 120000)
        for interval in ((0,11),(-1,2),(3,3)):
            with self.assertRaises(ValueError):
                prep.check_intervals([interval], 10)
        prep.check_intervals([(5,10),(0,5)],10)

    def test_full_factorial_query_and_physical_orders(self):
        combinations = set()
        for i in range(4):
            first, schedule = prep.schedule(i)
            combinations.add((first, next(iter(schedule))))
            self.assertEqual(set(schedule['q1']), set(prep.CONDITIONS))
            self.assertEqual(schedule['q1'], schedule['q2'][::-1])
        self.assertEqual(len(combinations), 4)

    def test_both_queries_checked(self):
        rows = {(cond,q): dict(input_tokens=64000, query_key_span=[63960,63980],
                               last_question_pos=63992, last_prompt_pos=63999,
                               distance_requested_to_query_tokens=32000,
                               distance_alternate_to_query_tokens=32400)
                for cond in prep.CONDITIONS for q in ("q1","q2")}
        prep.check_spans(rows)
        rows['far_0','q2']['distance_requested_to_query_tokens'] += 2
        with self.assertRaises(ValueError):
            prep.check_spans(rows)


@unittest.skipUnless((prep.DEFAULT/'allocation_audit.json').is_file(), 'Run Phase 2B.1 preparation first')
class PreparedInputs(unittest.TestCase):
    def test_disjoint_ranges_and_input_hashes(self):
        audit = json.loads((prep.DEFAULT/'allocation_audit.json').read_text())
        self.assertEqual(audit['generator_sha256'],prep.sha256_file(Path(prep.__file__)))
        self.assertEqual(audit['source_sha256'],prep.sha256_file(prep.CORPUS))
        self.assertEqual(len(audit['allocations']),5)
        blocks = []
        for table in audit['allocations']:
            blocks.extend(table['reserved'].values())
            for cond, intervals in table['used'].items():
                lo,hi = table['reserved'][cond.split('_')[0]]
                prep.check_intervals(intervals,hi)
                self.assertTrue(all(a>=lo for a,b in intervals))
        self.assertEqual(len(blocks),10)
        prep.check_intervals(blocks,audit['pool_tokens'])
        for name, digest in audit['outputs'].items():
            self.assertEqual(prep.sha256_file(prep.DEFAULT/name),digest)

    def test_saved_queries_and_density(self):
        observed = set()
        for split,seeds in prep.SEEDS.items():
            root = prep.DEFAULT/split
            items = list(map(json.loads,(root/'items_manifest.jsonl').read_text().splitlines()))
            with gzip.open(root/'prompts.jsonl.gz','rt') as f:
                prompts = {v['item_id']:v['prompt'] for v in map(json.loads,f)}
            self.assertEqual(len(items),len(seeds)*16)
            self.assertEqual(len(prompts),len(items))
            for seed in seeds:
                group = [it for it in items if it['generator_seed']==seed]
                self.assertEqual(len(group),16)
                by_cond = {}
                layouts = {}
                for it in group:
                    name, q = it['condition'],it['query_tag']
                    layouts[name,q] = it['spans']
                    prompt = prompts[it['item_id']]
                    self.assertEqual(prep.sha256_text(prompt),it['prompt_sha256'])
                    body = prompt.removesuffix(prep._question_text(it['target_key'],variant='A'))
                    self.assertEqual(prep.sha256_text(body),it['body_sha256'])
                    self.assertEqual(body,by_cond.setdefault(name,body))
                    self.assertIn(prep._row_text(it['target_key'],it['references'][0]),body)
                    self.assertEqual(len(prep.UUID_RE.findall(body)),2*it['n_total_uuid_rows'])
                    self.assertNotEqual(it['value1_token_ids'][0],it['value2_token_ids'][0])
                prep.check_spans(layouts)
                sets = [set(prep.UUID_RE.findall(by_cond[f'mid_{n}'])) for n in (0,140,280,560,1118)]
                self.assertEqual(list(map(len,sets)),[4,284,564,1124,2240])
                self.assertTrue(all(a < b for a,b in zip(sets,sets[1:])))
                self.assertEqual(sets[-1],set(prep.UUID_RE.findall(by_cond['far_1118'])))
                self.assertEqual(sets[0],set(prep.UUID_RE.findall(by_cond['mid_structured'])))
                self.assertEqual(by_cond['mid_structured'].count('One of the special magic uuids for '),1120)
                self.assertFalse(sets[-1] & observed)
                observed.update(sets[-1])
