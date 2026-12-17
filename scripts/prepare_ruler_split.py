"""Generate a deterministic, provenance-hashed Official NVIDIA RULER split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lfm3_lc.ruler_adapter import OFFICIAL_RULER_TASKS, prepare_ruler_split  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare deterministic Official RULER split.")
    p.add_argument("--partition", choices=["pilot", "dev", "confirm"], required=True)
    p.add_argument("--role", choices=["primary", "transfer", "preservation"], default="primary")
    p.add_argument("--length", type=int, required=True, help="max_seq_length (e.g. 16384, 32768)")
    p.add_argument("--num-samples", type=int, default=20, help="Items per task")
    p.add_argument(
        "--tasks",
        nargs="+",
        default=None,
        help=f"Subset of tasks (default: all 13: {[t['task'] for t in OFFICIAL_RULER_TASKS]})",
    )
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--study-id", type=str, default=None, help="Optional v2 study_id (e.g. v2_timing, v2_cap_dev, v2_screen, v2_confirm)")
    p.add_argument("--qa-allocation-json", type=Path, default=None, help="Optional stratified QA allocation JSON for v2 splits")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    out_dir = args.out_dir if args.out_dir.is_absolute() else (ROOT / args.out_dir)
    qa_alloc = None
    if args.qa_allocation_json is not None:
        qa_alloc = args.qa_allocation_json if args.qa_allocation_json.is_absolute() else (ROOT / args.qa_allocation_json)
    meta = prepare_ruler_split(
        repo_root=ROOT,
        partition=args.partition,
        role=args.role,
        max_seq_length=args.length,
        num_samples_per_task=args.num_samples,
        tasks=args.tasks,
        out_dir=out_dir,
        overwrite=args.overwrite,
        study_id=args.study_id,
        qa_allocation_json=qa_alloc,
    )
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
