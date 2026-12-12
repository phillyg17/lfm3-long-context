import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lfm3_lc.ruler_adapter import OFFICIAL_RULER_TASKS, TASK_META, task_seed


class RulerAdapterTests(unittest.TestCase):
    def test_exact_13_official_tasks_and_metrics(self):
        self.assertEqual(len(OFFICIAL_RULER_TASKS), 13)
        self.assertEqual(TASK_META["qa_1"]["metric"], "string_match_part")
        self.assertEqual(TASK_META["qa_2"]["metric"], "string_match_part")
        for t in OFFICIAL_RULER_TASKS:
            if t["family"] != "qa":
                self.assertEqual(t["metric"], "string_match_all")

    def test_disjoint_seeds_across_partitions_and_tasks(self):
        seen = set()
        for part in ("pilot", "dev", "confirm"):
            for t in OFFICIAL_RULER_TASKS:
                s = task_seed(part, t["task"])
                self.assertNotIn(s, seen)
                seen.add(s)


if __name__ == "__main__":
    unittest.main()
