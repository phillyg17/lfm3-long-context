"""Generate Phase 3 controlled custom probes (mk_interference & vt_multihop)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from transformers import AutoTokenizer  # noqa: E402

from lfm3_lc.custom_probes import (  # noqa: E402
    generate_dense_kv_interference_probes,
    generate_mk_interference_probes,
    generate_vt_multihop_probes,
    save_custom_probe_dataset,
)


def main() -> None:
    p = argparse.ArgumentParser(description="Prepare Phase 3 controlled custom probes.")
    p.add_argument("--family", choices=["mk_interference", "vt_multihop", "dense_kv_interference"], required=True)
    p.add_argument("--partition", choices=["pilot", "dev", "confirm"], required=True)
    p.add_argument("--role", choices=["primary", "transfer", "preservation"], default="primary")
    p.add_argument("--num-groups", type=int, default=10)
    p.add_argument("--lengths", type=int, nargs="+", default=[16384, 65536])
    p.add_argument("--distractor-levels", type=int, nargs="+", default=[0, 8, 32])
    p.add_argument("--density-levels", type=int, nargs="+", default=[0, 25, 100])
    p.add_argument("--key-style", choices=["uuid", "word_num", "transfer_record"], default="uuid")
    p.add_argument("--hop-levels", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, default=ROOT / "models" / "LFM3-1.7B")
    p.add_argument("--enable-thinking-offsets", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    out_dir = args.out_dir if args.out_dir.is_absolute() else (ROOT / args.out_dir)
    model_dir = args.model_dir if args.model_dir.is_absolute() else (ROOT / args.model_dir)
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)

    if args.family == "mk_interference":
        manifest, prompts = generate_mk_interference_probes(
            repo_root=ROOT,
            tokenizer=tok,
            partition=args.partition,
            role=args.role,
            num_groups=args.num_groups,
            lengths=args.lengths,
            distractor_levels=args.distractor_levels,
            enable_thinking_for_offsets=args.enable_thinking_offsets,
        )
        factor_meta = {"distractor_levels": args.distractor_levels}
    elif args.family == "dense_kv_interference":
        manifest, prompts = generate_dense_kv_interference_probes(
            repo_root=ROOT,
            tokenizer=tok,
            partition=args.partition,
            role=args.role,
            num_groups=args.num_groups,
            lengths=args.lengths,
            density_levels=args.density_levels,
            key_style=args.key_style,
            enable_thinking_for_offsets=args.enable_thinking_offsets,
        )
        factor_meta = {"density_levels": args.density_levels, "key_style": args.key_style}
    else:
        manifest, prompts = generate_vt_multihop_probes(
            repo_root=ROOT,
            tokenizer=tok,
            partition=args.partition,
            role=args.role,
            num_groups=args.num_groups,
            lengths=args.lengths,
            hop_levels=args.hop_levels,
            enable_thinking_for_offsets=args.enable_thinking_offsets,
        )
        factor_meta = {"hop_levels": args.hop_levels}

    meta = save_custom_probe_dataset(
        out_dir=out_dir,
        manifest_rows=manifest,
        prompt_rows=prompts,
        meta_extra={
            "family": args.family,
            "partition": args.partition,
            "role": args.role,
            "num_groups": args.num_groups,
            "lengths": args.lengths,
            **factor_meta,
        },
        overwrite=args.overwrite,
    )
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
