"""Official NVIDIA RULER dataset generation & normalized manifest/prompt-store adapter."""

from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lfm3_lc.provenance import sha256_file, sha256_text

OFFICIAL_RULER_TASKS: list[dict[str, str]] = [
    {"task": "niah_single_1", "family": "niah", "metric": "string_match_all"},
    {"task": "niah_single_2", "family": "niah", "metric": "string_match_all"},
    {"task": "niah_single_3", "family": "niah", "metric": "string_match_all"},
    {"task": "niah_multikey_1", "family": "niah", "metric": "string_match_all"},
    {"task": "niah_multikey_2", "family": "niah", "metric": "string_match_all"},
    {"task": "niah_multikey_3", "family": "niah", "metric": "string_match_all"},
    {"task": "niah_multivalue", "family": "niah", "metric": "string_match_all"},
    {"task": "niah_multiquery", "family": "niah", "metric": "string_match_all"},
    {"task": "vt", "family": "variable_tracking", "metric": "string_match_all"},
    {"task": "cwe", "family": "common_words_extraction", "metric": "string_match_all"},
    {"task": "fwe", "family": "freq_words_extraction", "metric": "string_match_all"},
    {"task": "qa_1", "family": "qa", "metric": "string_match_part"},
    {"task": "qa_2", "family": "qa", "metric": "string_match_part"},
]

TASK_META: dict[str, dict[str, str]] = {t["task"]: t for t in OFFICIAL_RULER_TASKS}

# Disjoint seed namespaces & QA index offsets per study partition (pilot / dev / confirm).
PARTITION_SEED_BASE: dict[str, int] = {
    "pilot": 10_000,
    "dev": 20_000,
    "confirm": 50_000,
}

# For QA tasks (SQuAD / HotpotQA), prepare.py uses chunk_idx / chunk_amount to set pre_samples.
# We reserve strictly disjoint question-index ranges per partition:
#   pilot:   indices [0..49]
#   dev:     indices [100..299]
#   confirm: indices [400..999]
PARTITION_QA_CHUNK_SPEC: dict[str, tuple[int, int]] = {
    # (chunk_idx, chunk_amount) passed to prepare.py is derived dynamically from num_samples
    # using QA_OFFSET_INDEX below by invoking official prepare.py with chunk_idx/chunk_amount
    # or exact pre_samples check.
    "pilot": (0, 1),
    "dev": (1, 2),
    "confirm": (3, 4),
}


def task_seed(partition: str, task: str) -> int:
    if partition not in PARTITION_SEED_BASE:
        raise ValueError(f"Unknown partition {partition!r}; expected one of {sorted(PARTITION_SEED_BASE)}")
    if task not in TASK_META:
        raise ValueError(f"Unknown RULER task {task!r}")
    idx = [t["task"] for t in OFFICIAL_RULER_TASKS].index(task)
    return PARTITION_SEED_BASE[partition] + idx * 100


def prepare_ruler_split(
    *,
    repo_root: Path,
    partition: str,
    role: str,
    max_seq_length: int,
    num_samples_per_task: int,
    tasks: list[str] | None = None,
    out_dir: Path,
    subset_name: str = "validation",
    overwrite: bool = False,
) -> dict[str, Any]:
    """
    Run unmodified official NVIDIA RULER `prepare.py` for the selected tasks and
    normalize outputs into:
      - `<out_dir>/raw/<task>/<subset_name>.jsonl` (exact official RULER output)
      - `<out_dir>/items_manifest.jsonl` (lightweight metadata, references, prompt_sha256)
      - `<out_dir>/prompts.jsonl.gz` (compressed prompt store keyed by item_id)
      - `<out_dir>/dataset_meta.json` (provenance, hashes, seed table)
    """
    if partition not in PARTITION_SEED_BASE:
        raise ValueError(f"Invalid partition: {partition}")
    if role not in {"primary", "transfer", "preservation"}:
        raise ValueError(f"Invalid role: {role}")

    selected_tasks = tasks or [t["task"] for t in OFFICIAL_RULER_TASKS]
    for t in selected_tasks:
        if t not in TASK_META:
            raise ValueError(f"Unknown official RULER task: {t}")

    manifest_path = out_dir / "items_manifest.jsonl"
    prompts_path = out_dir / "prompts.jsonl.gz"
    meta_path = out_dir / "dataset_meta.json"
    if manifest_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing dataset manifest: {manifest_path}")

    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    ruler_root = repo_root / "third_party" / "RULER"
    ruler_data_dir = ruler_root / "scripts" / "data"
    synth_yaml_path = ruler_root / "scripts" / "synthetic.yaml"
    model_dir = repo_root / "models" / "LFM3-1.7B"
    nltk_dir = repo_root / "data" / "nltk_data"

    if not synth_yaml_path.exists():
        raise FileNotFoundError(f"Official RULER synthetic.yaml not found: {synth_yaml_path}")
    if not model_dir.exists():
        raise FileNotFoundError(f"Pinned LFM3-1.7B directory not found: {model_dir}")

    import importlib.util
    import yaml

    tasks_customized = yaml.safe_load(synth_yaml_path.read_text(encoding="utf-8"))
    const_spec = importlib.util.spec_from_file_location(
        "ruler_synthetic_constants",
        str(ruler_data_dir / "synthetic" / "constants.py"),
    )
    assert const_spec is not None and const_spec.loader is not None
    const_mod = importlib.util.module_from_spec(const_spec)
    const_spec.loader.exec_module(const_mod)
    tasks_base = const_mod.TASKS

    env = os.environ.copy()
    env["NLTK_DATA"] = str(nltk_dir)

    # Strictly disjoint SQuAD / HotpotQA question-index offsets across partitions:
    #   pilot:   [0 .. N-1]
    #   dev:     [100 .. 100+N-1]
    #   confirm: [400 .. 400+N-1]
    qa_offset_map = {"pilot": 0, "dev": 100, "confirm": 400}

    seed_table: dict[str, int] = {}
    qa_pre_samples: dict[str, int] = {}

    for t in selected_tasks:
        seed = task_seed(partition, t)
        seed_table[t] = seed
        raw_file = raw_dir / t / f"{subset_name}.jsonl"
        if raw_file.exists():
            if overwrite:
                raw_file.unlink()
            else:
                n_existing = sum(1 for ln in raw_file.read_text(encoding="utf-8").splitlines() if ln.strip())
                if n_existing == num_samples_per_task:
                    print(f"[RULER prepare] task={t} already generated ({n_existing} rows), reusing", flush=True)
                    continue
                raw_file.unlink()

        cfg = dict(tasks_customized[t])
        base_cfg = tasks_base[cfg["task"]]
        task_template = base_cfg["template"]
        answer_prefix = base_cfg.get("answer_prefix", "")
        full_template = task_template + answer_prefix
        script_path = ruler_data_dir / "synthetic" / f"{cfg['task']}.py"

        cmd = [
            sys.executable,
            str(script_path),
            "--save_dir",
            str(raw_dir),
            "--save_name",
            t,
            "--subset",
            subset_name,
            "--tokenizer_path",
            str(model_dir),
            "--tokenizer_type",
            "hf",
            "--max_seq_length",
            str(max_seq_length),
            "--tokens_to_generate",
            str(base_cfg["tokens_to_generate"]),
            "--num_samples",
            str(num_samples_per_task),
            "--random_seed",
            str(seed),
            "--template",
            full_template,
        ]
        for k, v in cfg.get("args", {}).items():
            cmd.extend([f"--{k}", str(v)])

        if cfg["task"] == "qa":
            offset = qa_offset_map[partition]
            cmd.extend(["--pre_samples", str(offset)])
            qa_pre_samples[t] = offset

        print(f"[RULER prepare] task={t} L={max_seq_length} n={num_samples_per_task} seed={seed}", flush=True)
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not raw_file.exists():
            raise RuntimeError(
                f"Official RULER {cfg['task']}.py failed for task={t} (rc={res.returncode}):\n"
                f"STDOUT:\n{res.stdout[-2000:]}\nSTDERR:\n{res.stderr[-2000:]}"
            )

    # Normalize into items_manifest.jsonl + compressed prompts.jsonl.gz
    manifest_rows: list[dict[str, Any]] = []
    prompt_rows: list[dict[str, Any]] = []
    seen_item_ids: set[str] = set()

    for t in selected_tasks:
        raw_file = raw_dir / t / f"{subset_name}.jsonl"
        lines = [json.loads(ln) for ln in raw_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(lines) != num_samples_per_task:
            raise RuntimeError(f"Task {t}: expected {num_samples_per_task} generated rows, got {len(lines)}")
        meta = TASK_META[t]
        for row in lines:
            idx = int(row["index"])
            item_id = f"ruler_{partition}_{max_seq_length}_{t}_{idx:04d}"
            if item_id in seen_item_ids:
                raise RuntimeError(f"Duplicate item_id generated: {item_id}")
            seen_item_ids.add(item_id)

            prompt_text = str(row["input"])
            p_hash = sha256_text(prompt_text)
            refs = [str(r) for r in row["outputs"]]
            if not refs:
                raise RuntimeError(f"Empty references in {item_id}")

            manifest_rows.append(
                {
                    "item_id": item_id,
                    "partition": partition,
                    "role": role,
                    "suite": "official_ruler",
                    "task": t,
                    "family": meta["family"],
                    "metric": meta["metric"],
                    "max_seq_length": int(max_seq_length),
                    "index": idx,
                    "qa_pre_sample_offset": qa_pre_samples.get(t),
                    "random_seed": seed_table[t],
                    "references": refs,
                    "answer_prefix": row.get("answer_prefix", ""),
                    "token_position_answer": row.get("token_position_answer"),
                    "ruler_reported_length": int(row.get("length", 0)),
                    "prompt_sha256": p_hash,
                    "prompt_chars": len(prompt_text),
                }
            )
            prompt_rows.append(
                {
                    "item_id": item_id,
                    "prompt_sha256": p_hash,
                    "prompt": prompt_text,
                }
            )

    with manifest_path.open("w", encoding="utf-8") as mf:
        for r in manifest_rows:
            mf.write(json.dumps(r, ensure_ascii=False) + "\n")

    with gzip.open(prompts_path, "wt", encoding="utf-8") as pf:
        for r in prompt_rows:
            pf.write(json.dumps(r, ensure_ascii=False) + "\n")

    ruler_commit = subprocess.check_output(
        ["git", "-C", str(ruler_root), "rev-parse", "HEAD"], text=True
    ).strip()

    dataset_meta = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "partition": partition,
        "role": role,
        "max_seq_length": int(max_seq_length),
        "num_samples_per_task": int(num_samples_per_task),
        "total_items": len(manifest_rows),
        "tasks": selected_tasks,
        "seed_table": seed_table,
        "qa_pre_samples": qa_pre_samples,
        "official_ruler_commit": ruler_commit,
        "tokenizer_path": str(model_dir),
        "items_manifest_sha256": sha256_file(manifest_path),
        "prompts_gz_sha256": sha256_file(prompts_path),
    }
    meta_path.write_text(json.dumps(dataset_meta, indent=2) + "\n", encoding="utf-8")
    return dataset_meta


def load_ruler_dataset(dataset_dir: Path) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, Any]]:
    """Load normalized items_manifest, prompt map (verified against file & row SHA256), and dataset_meta."""
    manifest_path = dataset_dir / "items_manifest.jsonl"
    prompts_path = dataset_dir / "prompts.jsonl.gz"
    meta_path = dataset_dir / "dataset_meta.json"

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("items_manifest_sha256") != sha256_file(manifest_path):
        raise ValueError(f"items_manifest.jsonl SHA256 mismatch in {dataset_dir}")
    if meta.get("prompts_gz_sha256") != sha256_file(prompts_path):
        raise ValueError(f"prompts.jsonl.gz SHA256 mismatch in {dataset_dir}")

    items = [json.loads(ln) for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    prompts: dict[str, str] = {}
    with gzip.open(prompts_path, "rt", encoding="utf-8") as pf:
        for ln in pf:
            if not ln.strip():
                continue
            row = json.loads(ln)
            iid = row["item_id"]
            text = row["prompt"]
            if sha256_text(text) != row["prompt_sha256"]:
                raise ValueError(f"Corrupt prompt_sha256 in prompt store for {iid}")
            prompts[iid] = text

    for it in items:
        iid = it["item_id"]
        if iid not in prompts:
            raise ValueError(f"Missing prompt in store for manifest item {iid}")
        if sha256_text(prompts[iid]) != it["prompt_sha256"]:
            raise ValueError(f"Prompt SHA256 mismatch between manifest and store for {iid}")

    return items, prompts, meta
