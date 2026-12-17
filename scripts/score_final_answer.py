"""Offline CLI to score `final_answer_correct` on any completed RULER run directory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lfm3_lc.final_answer_scorer import rescore_run_directory  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Offline reference-blind final_answer_correct scorer.")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--arm-label", type=str, required=True)
    p.add_argument("--dataset-dir", type=Path, default=None)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    summary = rescore_run_directory(
        run_dir=args.run_dir,
        out_dir=args.out_dir,
        arm_label=args.arm_label,
        dataset_dir=args.dataset_dir,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
