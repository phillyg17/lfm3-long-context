import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lfm3_lc.ruler_adapter import OFFICIAL_RULER_TASKS, TASK_META, task_seed
from lfm3_lc.scoring import score_response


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

    def test_screen_grader_fields_match_score_response(self):
        g = score_response(
            "checking context</think>\n3495204",
            task="niah_single_1",
            references=["3495204"],
            thinking_requested=True,
            template_opened_think=True,
            hit_cap=False,
            stop_reason="eos",
            track="ruler",
        )
        for key in (
            "scoring_policy_id",
            "grader_score",
            "strict_completion_score",
            "thinking_opened",
            "thinking_closed",
            "spurious_think_tag",
            "repetition_flag",
            "reasoning_text",
            "final_text",
        ):
            self.assertIn(key, g)
        self.assertEqual(g["grader_score"], 1.0)
        self.assertEqual(g["strict_completion_score"], 1.0)


if __name__ == "__main__":
    unittest.main()
