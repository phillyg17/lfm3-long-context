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

# Explicit disjoint seed namespaces for Validation v2 study IDs (never collide with v1).
V2_STUDY_SEED_BASE: dict[str, int] = {
    "v2_timing": 110_000,
    "v2_cap_dev": 120_000,
    "v2_screen": 130_000,
    "v2_confirm": 150_000,
    "v2_transfer": 170_000,
}


def task_seed(partition: str, task: str, *, study_id: str | None = None) -> int:
    if task not in TASK_META:
        raise ValueError(f"Unknown RULER task {task!r}")
    idx = [t["task"] for t in OFFICIAL_RULER_TASKS].index(task)
    if study_id is not None:
        if study_id not in V2_STUDY_SEED_BASE:
            raise ValueError(f"Unknown v2 study_id {study_id!r}; expected one of {sorted(V2_STUDY_SEED_BASE)}")
        return V2_STUDY_SEED_BASE[study_id] + idx * 100
    if partition not in PARTITION_SEED_BASE:
        raise ValueError(f"Unknown partition {partition!r}; expected one of {sorted(PARTITION_SEED_BASE)}")
    return PARTITION_SEED_BASE[partition] + idx * 100


def _generate_stratified_qa_raw(
    *,
    repo_root: Path,
    task: str,
    dataset_kind: str,
    allocation_rows: list[dict[str, Any]],
    max_seq_length: int,
    tokens_to_generate: int,
    seed: int,
    full_template: str,
    answer_prefix_marker: str,
    raw_file: Path,
) -> None:
    """
    Generate official-format RULER QA jsonl rows for an explicit stratified list of SQuAD or
    HotpotQA question indices, preserving official DOCUMENT_PROMPT, template, and binary-search
    haystack sizing while eliminating sequential single-article clustering.
    """
    import random as _random
    from transformers import AutoTokenizer

    from lfm3_lc.qa_stratification import _load_hotpotqa_indexed, _load_squad_indexed

    model_dir = repo_root / "models" / "LFM3-1.7B"
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    json_dir = repo_root / "third_party/RULER/scripts/data/synthetic/json"
    if dataset_kind == "squad":
        qas, docs = _load_squad_indexed(json_dir / "squad.json")
    elif dataset_kind == "hotpotqa":
        qas, docs = _load_hotpotqa_indexed(json_dir / "hotpotqa.json")
    else:
        raise ValueError(f"Unsupported QA dataset kind: {dataset_kind}")

    doc_prompt = "Document {i}:\n{document}"
    rng_pick = _random.Random(seed)

    def _build_prompt(qa_entry: dict[str, Any], num_docs: int) -> tuple[str, list[str]]:
        curr_docs = list(qa_entry["context"])
        curr_more = list(qa_entry.get("more_context", []))
        if num_docs < len(docs):
            if (num_docs - len(curr_docs)) > len(curr_more):
                excl = set(curr_docs) | set(curr_more)
                add_pool = [i for i in range(len(docs)) if i not in excl]
                all_idx = curr_docs + curr_more + rng_pick.sample(add_pool, max(0, num_docs - len(curr_docs) - len(curr_more)))
            else:
                all_idx = curr_docs + rng_pick.sample(curr_more, max(0, num_docs - len(curr_docs)))
            all_docs = [docs[i] for i in all_idx]
        else:
            repeats = (num_docs + len(docs) - 1) // len(docs)
            all_docs = (docs * repeats)[:num_docs]
        _random.Random(seed).shuffle(all_docs)
        context = "\n\n".join(doc_prompt.format(i=i + 1, document=d) for i, d in enumerate(all_docs))
        return full_template.format(context=context, query=qa_entry["query"]), list(qa_entry["outputs"])

    def _tok_len(text: str) -> int:
        return len(tok.encode(text, add_special_tokens=False))

    incremental = 10
    first_qa = qas[int(allocation_rows[0]["ruler_index"])]
    sample_text, _ = _build_prompt(first_qa, incremental)
    tokens_per_doc = max(1.0, _tok_len(sample_text) / incremental)
    lo = incremental
    hi = max(int((max_seq_length / tokens_per_doc) * 3), incremental * 2)
    optimal_num_docs = incremental
    while lo <= hi:
        mid = (lo + hi) // 2
        cand_text, _ = _build_prompt(first_qa, mid)
        tot = _tok_len(cand_text) + tokens_to_generate
        if tot <= max_seq_length:
            optimal_num_docs = mid
            lo = mid + 1
        else:
            hi = mid - 1

    raw_file.parent.mkdir(parents=True, exist_ok=True)
    out_rows: list[dict[str, Any]] = []
    for idx, alloc in enumerate(allocation_rows):
        qa_idx = int(alloc["ruler_index"])
        qa_entry = qas[qa_idx]
        if qa_entry["question_id"] != alloc["question_id"]:
            raise ValueError(f"QA allocation mismatch at index {qa_idx}: {qa_entry['question_id']} != {alloc['question_id']}")
        used_docs = optimal_num_docs
        while True:
            input_text, answer = _build_prompt(qa_entry, used_docs)
            length = _tok_len(input_text) + tokens_to_generate
            if length <= max_seq_length or used_docs <= incremental:
                break
            used_docs = max(incremental, used_docs - incremental)

        ap_idx = input_text.rfind(answer_prefix_marker[:10])
        if ap_idx != -1:
            answer_prefix = input_text[ap_idx:]
            input_text = input_text[:ap_idx]
        else:
            answer_prefix = ""

        out_rows.append(
            {
                "index": idx,
                "input": input_text,
                "outputs": answer,
                "length": int(length),
                "length_w_model_temp": int(length),
                "answer_prefix": answer_prefix,
                "question_id": qa_entry["question_id"],
                "source_id": qa_entry["source_id"],
                "source_group": qa_entry["source_group"],
                "paragraph_sha256": qa_entry["paragraph_sha256"],
                "ruler_source_index": qa_idx,
            }
        )

    with raw_file.open("w", encoding="utf-8") as fh:
        for r in out_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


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
    study_id: str | None = None,
    qa_allocation_json: Path | None = None,
    verify_max_output_tokens: int = 4096,
) -> dict[str, Any]:
    """
    Run unmodified official NVIDIA RULER `prepare.py` (or source-stratified QA renderer when
    `qa_allocation_json` is supplied for Validation v2) and normalize outputs into:
      - `<out_dir>/raw/<task>/<subset_name>.jsonl` + `.prep_meta.json` provenance sidecar
      - `<out_dir>/items_manifest.jsonl` (metadata, source_group, references, prompt_sha256)
      - `<out_dir>/prompts.jsonl.gz` (compressed prompt store keyed by item_id)
      - `<out_dir>/dataset_meta.json` (provenance, hashes, seed table)
    """
    if partition not in PARTITION_SEED_BASE:
        raise ValueError(f"Invalid partition: {partition}")
    if role not in {"primary", "transfer", "preservation"}:
        raise ValueError(f"Invalid role: {role}")
    if study_id is not None and study_id not in V2_STUDY_SEED_BASE:
        raise ValueError(f"Invalid study_id: {study_id}")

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

    ruler_commit = subprocess.check_output(
        ["git", "-C", str(ruler_root), "rev-parse", "HEAD"], text=True
    ).strip()

    qa_alloc_data: dict[str, Any] | None = None
    qa_alloc_sha: str | None = None
    if qa_allocation_json is not None:
        qa_alloc_data = json.loads(qa_allocation_json.read_text(encoding="utf-8"))
        qa_alloc_sha = sha256_file(qa_allocation_json)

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

    qa_offset_map = {"pilot": 0, "dev": 100, "confirm": 400}

    seed_table: dict[str, int] = {}
    qa_pre_samples: dict[str, int | None] = {}
    qa_stratified_tasks: list[str] = []

    for t in selected_tasks:
        seed = task_seed(partition, t, study_id=study_id)
        seed_table[t] = seed
        raw_file = raw_dir / t / f"{subset_name}.jsonl"
        prep_meta_file = raw_dir / t / ".prep_meta.json"

        cfg = dict(tasks_customized[t])
        base_cfg = tasks_base[cfg["task"]]
        task_template = base_cfg["template"]
        answer_prefix = base_cfg.get("answer_prefix", "")
        full_template = task_template + answer_prefix

        use_strat_qa = (
            cfg["task"] == "qa"
            and qa_alloc_data is not None
            and study_id is not None
        )
        alloc_rows: list[dict[str, Any]] | None = None
        if use_strat_qa:
            assert qa_alloc_data is not None
            ds_key = "qa_1_squad" if cfg.get("args", {}).get("dataset") == "squad" else "qa_2_hotpotqa"
            split_rows = qa_alloc_data[ds_key]["splits"][study_id]
            if len(split_rows) < num_samples_per_task:
                raise ValueError(f"QA allocation {study_id}/{ds_key} has {len(split_rows)} < {num_samples_per_task} items")
            alloc_rows = split_rows[:num_samples_per_task]
            qa_stratified_tasks.append(t)

        expected_prep_meta = {
            "task": t,
            "partition": partition,
            "study_id": study_id,
            "max_seq_length": int(max_seq_length),
            "num_samples": int(num_samples_per_task),
            "seed": int(seed),
            "official_ruler_commit": ruler_commit,
            "qa_stratified": bool(use_strat_qa),
            "qa_allocation_sha256": qa_alloc_sha if use_strat_qa else None,
            "qa_pre_samples": None if use_strat_qa else (qa_offset_map[partition] if cfg["task"] == "qa" else None),
        }

        if raw_file.exists():
            if overwrite:
                raw_file.unlink()
                if prep_meta_file.exists():
                    prep_meta_file.unlink()
            else:
                # Provenance-checked reuse ONLY (never reuse by row count alone!)
                if prep_meta_file.exists():
                    prev_meta = json.loads(prep_meta_file.read_text(encoding="utf-8"))
                    n_existing = sum(1 for ln in raw_file.read_text(encoding="utf-8").splitlines() if ln.strip())
                    if prev_meta == expected_prep_meta and n_existing == num_samples_per_task:
                        print(f"[RULER prepare] task={t} provenance-verified reuse ({n_existing} rows)", flush=True)
                        if cfg["task"] == "qa":
                            qa_pre_samples[t] = expected_prep_meta["qa_pre_samples"]
                        continue
                raise FileExistsError(
                    f"Existing raw file {raw_file} lacks matching .prep_meta.json provenance; refusing unsafe reuse (pass --overwrite or use a fresh --out-dir)."
                )

        if use_strat_qa:
            assert alloc_rows is not None
            ds_kind = str(cfg["args"]["dataset"])
            print(f"[RULER prepare] task={t} STRATIFIED({ds_kind}) L={max_seq_length} n={num_samples_per_task} seed={seed}", flush=True)
            _generate_stratified_qa_raw(
                repo_root=repo_root,
                task=t,
                dataset_kind=ds_kind,
                allocation_rows=alloc_rows,
                max_seq_length=max_seq_length,
                tokens_to_generate=int(base_cfg["tokens_to_generate"]),
                seed=seed,
                full_template=full_template,
                answer_prefix_marker=answer_prefix,
                raw_file=raw_file,
            )
            qa_pre_samples[t] = None
        else:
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

        prep_meta_file.write_text(json.dumps(expected_prep_meta, indent=2) + "\n", encoding="utf-8")

    # Measure actual post-template token lengths (think=off chat template) when study_id is set
    tok_for_check = None
    model_max_pos = 262144
    if study_id is not None:
        from transformers import AutoTokenizer

        tok_for_check = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
        cfg_json = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        model_max_pos = int(cfg_json.get("max_position_embeddings", 262144))

    # Normalize into items_manifest.jsonl + compressed prompts.jsonl.gz
    manifest_rows: list[dict[str, Any]] = []
    prompt_rows: list[dict[str, Any]] = []
    seen_item_ids: set[str] = set()
    id_ns = study_id if study_id is not None else partition

    for t in selected_tasks:
        raw_file = raw_dir / t / f"{subset_name}.jsonl"
        lines = [json.loads(ln) for ln in raw_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(lines) != num_samples_per_task:
            raise RuntimeError(f"Task {t}: expected {num_samples_per_task} generated rows, got {len(lines)}")
        meta = TASK_META[t]
        for row in lines:
            idx = int(row["index"])
            item_id = f"ruler_{id_ns}_{max_seq_length}_{t}_{idx:04d}"
            if item_id in seen_item_ids:
                raise RuntimeError(f"Duplicate item_id generated: {item_id}")
            seen_item_ids.add(item_id)

            prompt_text = str(row["input"])
            p_hash = sha256_text(prompt_text)
            refs = [str(r) for r in row["outputs"]]
            if not refs:
                raise RuntimeError(f"Empty references in {item_id}")

            post_tpl_tokens: int | None = None
            if tok_for_check is not None:
                rendered = tok_for_check.apply_chat_template(
                    [{"role": "user", "content": prompt_text}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                post_tpl_tokens = len(tok_for_check.encode(rendered, add_special_tokens=False))
                if post_tpl_tokens + verify_max_output_tokens > model_max_pos:
                    raise ValueError(
                        f"Window overflow on {item_id}: post_template_tokens={post_tpl_tokens} + {verify_max_output_tokens} > {model_max_pos}"
                    )

            m_row: dict[str, Any] = {
                "item_id": item_id,
                "partition": partition,
                "study_id": study_id,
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
                "post_template_input_tokens": post_tpl_tokens,
                "prompt_sha256": p_hash,
                "prompt_chars": len(prompt_text),
            }
            if row.get("source_group"):
                m_row["source_group"] = row["source_group"]
                m_row["source_id"] = row.get("source_id")
                m_row["question_id"] = row.get("question_id")
                m_row["paragraph_sha256"] = row.get("paragraph_sha256")
                m_row["ruler_source_index"] = row.get("ruler_source_index")
            manifest_rows.append(m_row)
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

    dataset_meta = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "partition": partition,
        "study_id": study_id,
        "role": role,
        "max_seq_length": int(max_seq_length),
        "num_samples_per_task": int(num_samples_per_task),
        "total_items": len(manifest_rows),
        "tasks": selected_tasks,
        "seed_table": seed_table,
        "qa_pre_samples": qa_pre_samples,
        "qa_stratified_tasks": qa_stratified_tasks,
        "qa_allocation_sha256": qa_alloc_sha,
        "model_max_position_embeddings": model_max_pos,
        "verified_max_output_tokens": verify_max_output_tokens if study_id is not None else None,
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
