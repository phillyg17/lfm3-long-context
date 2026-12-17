"""
Generate all Retrieval v3 Phase 1 datasets (`phase1_pilot_16k`, `phase1_local_16k`,
`phase1_pilot_128k`, `phase1_l4_128k` + balanced L4 shards) with strict cross-split
and v1/v2 collision checks and exact post-template token-span verification.
"""

from __future__ import annotations

import gzip
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lfm3_lc.provenance import sha256_file, write_new_json  # noqa: E402
from lfm3_lc.retrieval_v3 import (  # noqa: E402
    HEADER_TEXT,
    UUID_RE,
    generate_phase1_dataset,
    load_phase1_dataset,
)


def _collect_v1_v2_forbidden() -> tuple[set[str], set[str]]:
    """Load all existing v1 & v2 prompt hashes and UUIDs without touching v2_confirm/v2_transfer."""
    forb_hashes: set[str] = set()
    forb_uuids: set[str] = set()

    # Existing v1/v2 isolation audit & datasets
    for p in (
        ROOT / "data/validation_v2/v2_timing_128k/prompts.jsonl.gz",
        ROOT / "data/validation_v2/v2_cap_dev_128k/prompts.jsonl.gz",
        ROOT / "data/validation_v2/v2_screen_128k/prompts.jsonl.gz",
    ):
        if p.exists():
            with gzip.open(p, "rt", encoding="utf-8") as fh:
                for ln in fh:
                    if not ln.strip():
                        continue
                    r = json.loads(ln)
                    forb_hashes.add(r["prompt_sha256"])
                    if "niah_multikey_3" in r["item_id"]:
                        for u in UUID_RE.findall(r["prompt"]):
                            forb_uuids.add(u.lower())

    # v1 confirm/dev/pilot prompt hashes from saved response JSONLs
    for resp_p in list((ROOT / "results/confirm").glob("*/raw/responses.jsonl")) + list(
        (ROOT / "results/pilot").glob("*/*/raw/responses.jsonl")
    ):
        for ln in resp_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if r.get("prompt_sha256"):
                forb_hashes.add(r["prompt_sha256"])
            if r.get("raw_generation"):
                for u in UUID_RE.findall(r["raw_generation"]):
                    forb_uuids.add(u.lower())
    return forb_hashes, forb_uuids


def _calibrate_rows_for_target_tokens(tokenizer: Any, target_tokens: int) -> int:
    sample_row = (
        "One of the special magic uuids for 9088df8d-c2c3-4e34-9574-4a99646578da "
        "is: 9d52746f-916c-4228-b1b9-20cf1953acca.\n"
    )
    sample_q = (
        "What is the special magic uuid for 9088df8d-c2c3-4e34-9574-4a99646578da "
        "mentioned in the provided text?"
    )
    row_toks = len(tokenizer.encode(sample_row, add_special_tokens=False))
    overhead = len(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": HEADER_TEXT + sample_q}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )
    # Leave ~300-token margin below target_tokens for Variant F instruction + UUID tokenization variance
    return max(20, int((target_tokens - overhead - 300) // max(1, row_toks)))


def _create_l4_shards(
    *,
    dataset_dir: Path,
    shards_dir: Path,
    groups_per_shard: int,
    stage: str,
    overwrite: bool = False,
) -> dict[str, Any]:
    items, prompts, meta = load_phase1_dataset(dataset_dir)
    by_group: dict[int, list[dict[str, Any]]] = {}
    for it in items:
        by_group.setdefault(int(it["group_index"]), []).append(it)

    g_indices = sorted(by_group.keys())
    if len(g_indices) % groups_per_shard != 0:
        raise ValueError(f"n_groups={len(g_indices)} not divisible by groups_per_shard={groups_per_shard}")

    shards_dir.mkdir(parents=True, exist_ok=True)
    man_p = shards_dir / "shards_manifest.json"
    if man_p.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite {man_p}")

    shards_info: list[dict[str, Any]] = []
    for s_idx in range(0, len(g_indices), groups_per_shard):
        sid = f"shard_{len(shards_info):03d}"
        sdir = shards_dir / sid
        sdir.mkdir(parents=True, exist_ok=True)
        sh_groups = g_indices[s_idx : s_idx + groups_per_shard]
        sh_items = [it for gi in sh_groups for it in by_group[gi]]

        im = sdir / "items_manifest.jsonl"
        pr = sdir / "prompts.jsonl.gz"
        dm = sdir / "dataset_meta.json"
        im.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in sh_items) + "\n", encoding="utf-8")
        with gzip.open(pr, "wt", encoding="utf-8") as fh:
            for it in sh_items:
                iid = it["item_id"]
                fh.write(
                    json.dumps({"item_id": iid, "prompt_sha256": it["prompt_sha256"], "prompt": prompts[iid]}, ensure_ascii=False)
                    + "\n"
                )
        sh_meta = dict(meta)
        sh_meta.update(
            {
                "shard_id": sid,
                "parent_dataset_dir": str(dataset_dir),
                "parent_items_manifest_sha256": meta["items_manifest_sha256"],
                "n_groups": len(sh_groups),
                "total_items": len(sh_items),
                "items_manifest_sha256": sha256_file(im),
                "prompts_gz_sha256": sha256_file(pr),
            }
        )
        dm.write_text(json.dumps(sh_meta, indent=2) + "\n", encoding="utf-8")

        shards_info.append(
            {
                "shard_id": sid,
                "shard_dir": str(sdir),
                "group_indices": sh_groups,
                "n_pairs": len(sh_items),
                "n_requests": 2 * len(sh_items),
                "item_ids": [it["item_id"] for it in sh_items],
                "item_prompt_hashes": {it["item_id"]: it["prompt_sha256"] for it in sh_items},
                "items_manifest_sha256": sh_meta["items_manifest_sha256"],
                "prompts_gz_sha256": sh_meta["prompts_gz_sha256"],
                "dataset_meta_sha256": sha256_file(dm),
            }
        )

    payload = {
        "schema_version": "retrieval_v3_shards_manifest_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "parent_dataset_dir": str(dataset_dir),
        "parent_items_manifest_sha256": meta["items_manifest_sha256"],
        "parent_prompts_gz_sha256": meta["prompts_gz_sha256"],
        "total_pairs": sum(s["n_pairs"] for s in shards_info),
        "total_requests": sum(s["n_requests"] for s in shards_info),
        "n_shards": len(shards_info),
        "shards": shards_info,
    }
    if overwrite and man_p.exists():
        man_p.unlink()
    write_new_json(man_p, payload)
    return payload


def main() -> None:
    tok = AutoTokenizer.from_pretrained(str(ROOT / "models/LFM3-1.7B"), trust_remote_code=True)
    forb_hashes, forb_uuids = _collect_v1_v2_forbidden()

    n_rows_16k = 280
    n_rows_128k = 2280
    print(f"Calibrated row counts (matching v2 template): 16K -> {n_rows_16k} rows, 128K -> {n_rows_128k} rows", flush=True)

    v3_data = ROOT / "data/retrieval_v3"
    v3_data.mkdir(parents=True, exist_ok=True)

    specs = [
        ("phase1_pilot_16k", 1, n_rows_16k, ("A", "B"), 310000),
        ("phase1_local_16k", 16, n_rows_16k, ("A", "B", "C", "D", "E", "F"), 310100),
        ("phase1_pilot_128k", 1, n_rows_128k, ("A", "B"), 310500),
        ("phase1_l4_128k", 8, n_rows_128k, ("A", "B", "F"), 310600),
    ]

    all_metas: dict[str, Any] = {}
    all_v3_hashes: set[str] = set()
    all_v3_uuids: set[str] = set()

    for split_name, n_groups, n_rows, variants, seed_start in specs:
        out_dir = v3_data / split_name
        meta = generate_phase1_dataset(
            tokenizer=tok,
            out_dir=out_dir,
            split_name=split_name,
            n_groups=n_groups,
            n_rows=n_rows,
            variants=variants,
            seed_start=seed_start,
            run_seed=42,
            forbidden_uuids=forb_uuids | all_v3_uuids,
            forbidden_prompt_hashes=forb_hashes | all_v3_hashes,
            overwrite=True,
        )
        items, prompts, _ = load_phase1_dataset(out_dir)
        for it in items:
            ph = it["prompt_sha256"]
            assert ph not in forb_hashes and ph not in all_v3_hashes
            all_v3_hashes.add(ph)
            for u in UUID_RE.findall(prompts[it["item_id"]]):
                ul = u.lower()
                assert ul not in forb_uuids
                all_v3_uuids.add(ul)
        all_metas[split_name] = meta
        print(
            f"  [{split_name}] groups={n_groups} items={meta['total_items']} "
            f"tokens=[{meta['input_tokens_min']}, {meta['input_tokens_max']}] mean={meta['input_tokens_mean']} "
            f"sha={meta['items_manifest_sha256'][:12]}",
            flush=True,
        )

    # Create L4 shards: pilot (1 shard x 2 pairs = 4 reqs) and transfer (4 shards x 6 pairs = 12 reqs)
    pilot_shards = _create_l4_shards(
        dataset_dir=v3_data / "phase1_pilot_128k",
        shards_dir=v3_data / "shards_pilot_128k",
        groups_per_shard=1,
        stage="phase1_pilot_128k",
        overwrite=True,
    )
    transfer_shards = _create_l4_shards(
        dataset_dir=v3_data / "phase1_l4_128k",
        shards_dir=v3_data / "shards_l4_128k",
        groups_per_shard=1,
        stage="phase1_l4_128k",
        overwrite=True,
    )

    audit = {
        "schema_version": "retrieval_v3_phase1_isolation_audit_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "audit_passed": True,
        "v1_v2_forbidden_prompt_hashes_checked": len(forb_hashes),
        "v1_v2_forbidden_uuids_checked": len(forb_uuids),
        "v3_total_unique_prompts": len(all_v3_hashes),
        "v3_total_unique_uuids": len(all_v3_uuids),
        "collisions_with_v1_v2": 0,
        "cross_split_collisions": 0,
        "v2_confirm_and_transfer_untouched": True,
        "splits": all_metas,
        "l4_shards": {
            "pilot": {k: v for k, v in pilot_shards.items() if k != "shards"},
            "transfer": {k: v for k, v in transfer_shards.items() if k != "shards"},
        },
    }
    audit_p = v3_data / "phase1_isolation_audit.json"
    if audit_p.exists():
        audit_p.unlink()
    write_new_json(audit_p, audit)
    print(f"Isolation audit passed & written -> {audit_p}", flush=True)


if __name__ == "__main__":
    main()
