"""
Deterministic balanced sharding, dry-run cost forecasting, verified shard merging,
and budget-ledger checks for LFM3 Validation v2 (todo_compute_plan.md Mac-2b & Mac-2c).
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from lfm3_lc.provenance import sha256_file, sha256_json, sha256_text, write_new_json  # noqa: E402
from lfm3_lc.ruler_adapter import load_ruler_dataset  # noqa: E402

# Verified planning rates (USD/sec and USD/hr)
MODAL_L4_USD_PER_SEC = 0.000206 + 2 * 0.0000131 + 16 * 0.00000222  # $0.963792 / hr
MODAL_L4_USD_PER_HR = MODAL_L4_USD_PER_SEC * 3600.0
RUNPOD_RTX4500_USD_PER_HR = 0.72
EXPECTED_FINGERPRINT = "877972c76376710f377f06b5"


def create_balanced_shards(
    *,
    dataset_dir: Path,
    out_dir: Path,
    stage: str,
    pairs_per_task_per_shard: int = 1,
    max_pairs_per_task: int | None = None,
    max_pairs_per_shard: int | None = None,
    seed: int = 42,
    cap: int = 512,
    overwrite: bool = False,
) -> dict[str, Any]:
    """
    Split a verified RULER dataset into deterministic balanced shards, alternating
    arm order (`baseline -> scaled` on even shards, `scaled -> baseline` on odd shards).
    When `max_pairs_per_shard` is set below the per-round item count, each round is
    interleaved into balanced sub-shards (separating long-output tasks across halves
    so every shard fits comfortably under the 1800s Modal container timeout).
    Each shard gets its own self-contained `dataset_meta.json`, `items_manifest.jsonl`,
    and `prompts.jsonl.gz` so workers only receive their exact shard items.
    """
    items, prompts, meta = load_ruler_dataset(dataset_dir)
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_task[it["task"]].append(it)

    tasks = sorted(by_task.keys())
    for t in tasks:
        by_task[t].sort(key=lambda r: int(r["index"]))
        if max_pairs_per_task is not None:
            if len(by_task[t]) < max_pairs_per_task:
                raise ValueError(f"Task {t} only has {len(by_task[t])} items < max_pairs_per_task={max_pairs_per_task}")
            by_task[t] = by_task[t][:max_pairs_per_task]

    counts = {len(by_task[t]) for t in tasks}
    if len(counts) != 1:
        raise ValueError(f"Unbalanced task counts in {dataset_dir}: { {t: len(by_task[t]) for t in tasks} }")
    n_per_task = next(iter(counts))
    if n_per_task % pairs_per_task_per_shard != 0:
        raise ValueError(f"n_per_task={n_per_task} not divisible by pairs_per_task_per_shard={pairs_per_task_per_shard}")

    n_rounds = n_per_task // pairs_per_task_per_shard
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "shards_manifest.json"
    if manifest_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing shards manifest: {manifest_path}")

    # Build round batches; if max_pairs_per_shard splits a round, interleave heavy tasks
    # (`cwe`, `niah_multikey_3`, `qa_2`, `qa_1`, ...) across sub-shards deterministically.
    heavy_order = [
        "cwe",
        "niah_multikey_3",
        "qa_2",
        "qa_1",
        "fwe",
        "vt",
        "niah_multikey_2",
        "niah_multivalue",
        "niah_multiquery",
        "niah_multikey_1",
        "niah_single_3",
        "niah_single_2",
        "niah_single_1",
    ]
    ordered_tasks = [t for t in heavy_order if t in by_task] + [t for t in tasks if t not in heavy_order]

    raw_batches: list[list[dict[str, Any]]] = []
    for r_idx in range(n_rounds):
        lo = r_idx * pairs_per_task_per_shard
        hi = lo + pairs_per_task_per_shard
        round_items: list[dict[str, Any]] = []
        for t in ordered_tasks:
            round_items.extend(by_task[t][lo:hi])
        if max_pairs_per_shard is not None and len(round_items) > max_pairs_per_shard:
            n_sub = (len(round_items) + max_pairs_per_shard - 1) // max_pairs_per_shard
            subs: list[list[dict[str, Any]]] = [[] for _ in range(n_sub)]
            for idx, it in enumerate(round_items):
                subs[idx % n_sub].append(it)
            for sub in subs:
                sub.sort(key=lambda r: (r["task"], int(r["index"])))
                raw_batches.append(sub)
        else:
            round_items.sort(key=lambda r: (r["task"], int(r["index"])))
            raw_batches.append(round_items)

    n_shards = len(raw_batches)
    shards_info: list[dict[str, Any]] = []
    for s_idx, shard_items in enumerate(raw_batches):
        shard_id = f"shard_{s_idx:03d}"
        shard_dir = out_dir / shard_id
        shard_dir.mkdir(parents=True, exist_ok=True)

        # Write self-contained shard dataset files
        s_man = shard_dir / "items_manifest.jsonl"
        s_prm = shard_dir / "prompts.jsonl.gz"
        s_meta = shard_dir / "dataset_meta.json"

        with s_man.open("w", encoding="utf-8") as mf:
            for it in shard_items:
                mf.write(json.dumps(it, ensure_ascii=False) + "\n")
        with gzip.open(s_prm, "wt", encoding="utf-8") as pf:
            for it in shard_items:
                iid = it["item_id"]
                pf.write(
                    json.dumps(
                        {"item_id": iid, "prompt_sha256": it["prompt_sha256"], "prompt": prompts[iid]},
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        shard_meta = dict(meta)
        shard_meta.update(
            {
                "shard_id": shard_id,
                "parent_dataset_dir": str(dataset_dir),
                "parent_items_manifest_sha256": meta["items_manifest_sha256"],
                "num_samples_per_task": pairs_per_task_per_shard,
                "total_items": len(shard_items),
                "items_manifest_sha256": sha256_file(s_man),
                "prompts_gz_sha256": sha256_file(s_prm),
            }
        )
        s_meta.write_text(json.dumps(shard_meta, indent=2) + "\n", encoding="utf-8")

        arm_order = ["baseline", "scaled"] if (s_idx % 2 == 0) else ["scaled", "baseline"]
        shards_info.append(
            {
                "shard_id": shard_id,
                "shard_dir": str(shard_dir),
                "arm_order": arm_order,
                "n_pairs": len(shard_items),
                "item_ids": [it["item_id"] for it in shard_items],
                "item_prompt_hashes": {it["item_id"]: it["prompt_sha256"] for it in shard_items},
                "items_manifest_sha256": shard_meta["items_manifest_sha256"],
                "prompts_gz_sha256": shard_meta["prompts_gz_sha256"],
                "dataset_meta_sha256": sha256_file(s_meta),
            }
        )

    all_expected_ids = [iid for s in shards_info for iid in s["item_ids"]]
    if len(all_expected_ids) != len(set(all_expected_ids)):
        raise ValueError("Duplicate item_ids across generated shards!")

    payload = {
        "schema_version": "validation_v2_shards_manifest_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "seed": int(seed),
        "cap": int(cap),
        "parent_dataset_dir": str(dataset_dir),
        "parent_items_manifest_sha256": meta["items_manifest_sha256"],
        "parent_prompts_gz_sha256": meta["prompts_gz_sha256"],
        "tasks": tasks,
        "pairs_per_task_total": n_per_task,
        "pairs_per_task_per_shard": pairs_per_task_per_shard,
        "total_pairs": len(all_expected_ids),
        "total_generations": 2 * len(all_expected_ids),
        "n_shards": n_shards,
        "shards": shards_info,
    }
    if overwrite and manifest_path.exists():
        manifest_path.unlink()
    write_new_json(manifest_path, payload)
    return payload


def _verify_single_arm_dir(
    arm_dir: Path,
    *,
    arm: str,
    expected_item_hashes: dict[str, str],
    expected_seed: int,
    expected_cap: int,
    expected_device: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    summary_p = arm_dir / "summary.json"
    manifest_p = arm_dir / "run_manifest.json"
    resp_p = arm_dir / "raw" / "responses.jsonl"
    grad_p = arm_dir / "raw" / "graded.jsonl"
    for p in (summary_p, manifest_p, resp_p, grad_p):
        if not p.exists():
            raise FileNotFoundError(f"Missing artifact in {arm_dir}: {p}")

    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    if sha256_file(resp_p) != summary.get("responses_jsonl_sha256"):
        raise ValueError(f"Altered responses.jsonl hash in {arm_dir}")
    if sha256_file(grad_p) != summary.get("graded_jsonl_sha256"):
        raise ValueError(f"Altered graded.jsonl hash in {arm_dir}")

    binding = summary.get("binding") or {}
    if binding.get("checkpoint_fingerprint") != EXPECTED_FINGERPRINT:
        raise ValueError(f"Checkpoint fingerprint mismatch in {arm_dir}: {binding.get('checkpoint_fingerprint')}")
    if int(binding.get("seed", -1)) != int(expected_seed):
        raise ValueError(f"Seed mismatch in {arm_dir}: {binding.get('seed')} != {expected_seed}")
    if int(binding.get("max_new_tokens", -1)) != int(expected_cap):
        raise ValueError(f"Cap mismatch in {arm_dir}: {binding.get('max_new_tokens')} != {expected_cap}")
    if expected_device is not None:
        exec_dev = (binding.get("execution_identity") or {}).get("device")
        if exec_dev != expected_device:
            raise ValueError(f"Device mismatch in {arm_dir}: {exec_dev} != {expected_device}")

    expected_mode = "global_logit_scale" if arm == "scaled" else "none"
    if binding.get("intervention_mode") != expected_mode:
        raise ValueError(f"Intervention mode mismatch in {arm_dir}: {binding.get('intervention_mode')} != {expected_mode}")

    resp_rows: list[dict[str, Any]] = []
    seen_r: set[str] = set()
    for ln in resp_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        iid = r["item_id"]
        if iid in seen_r:
            raise ValueError(f"Duplicate response item_id {iid} in {arm_dir}")
        if iid not in expected_item_hashes:
            raise ValueError(f"Unexpected item_id {iid} in {arm_dir}")
        if r.get("prompt_sha256") != expected_item_hashes[iid]:
            raise ValueError(f"Corrupt/changed prompt_sha256 for {iid} in {arm_dir}")
        if r.get("infrastructure_error") is not None:
            raise ValueError(f"Infrastructure error row for {iid} in {arm_dir}: {r.get('infrastructure_error')}")
        active_layers = {int(k) for k, v in (r.get("hook_call_counts") or {}).items() if int(v) > 0}
        exp_layers = {2, 6, 10, 14, 18, 22} if arm == "scaled" else set()
        if active_layers != exp_layers:
            raise ValueError(f"Unexpected active hook layers for {iid} ({arm}): {active_layers} != {exp_layers}")
        seen_r.add(iid)
        resp_rows.append(r)

    grad_rows: list[dict[str, Any]] = []
    seen_g: set[str] = set()
    for ln in grad_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        g = json.loads(ln)
        iid = g["item_id"]
        if iid in seen_g:
            raise ValueError(f"Duplicate graded item_id {iid} in {arm_dir}")
        seen_g.add(iid)
        grad_rows.append(g)

    if seen_r != set(expected_item_hashes):
        missing = sorted(set(expected_item_hashes) - seen_r)
        raise ValueError(f"Missing response items in {arm_dir}: {missing[:5]}")
    if seen_g != seen_r:
        raise ValueError(f"Graded vs response ID mismatch in {arm_dir}")

    return resp_rows, grad_rows, summary


def _select_verified_shard_pair(
    shard_root: Path,
    *,
    expected_item_hashes: dict[str, str],
    expected_seed: int,
    expected_cap: int,
    expected_device: str | None = None,
) -> tuple[Path, dict[str, Any]]:
    """
    Support either direct `<shard_root>/{baseline,scaled}` OR attempt subdirectories
    `<shard_root>/attempt_XX/{baseline,scaled}` (selecting exactly ONE verified pair and
    preserving failed attempts).
    """
    candidates: list[Path] = []
    if (shard_root / "baseline").exists() or (shard_root / "scaled").exists():
        candidates.append(shard_root)
    for sub in sorted(shard_root.glob("attempt_*")):
        if sub.is_dir():
            candidates.append(sub)
    if not candidates:
        raise FileNotFoundError(f"No shard output directory found under {shard_root}")

    verified: list[tuple[Path, dict[str, Any]]] = []
    errors: list[str] = []
    for cand in candidates:
        try:
            b_r, b_g, b_s = _verify_single_arm_dir(
                cand / "baseline",
                arm="baseline",
                expected_item_hashes=expected_item_hashes,
                expected_seed=expected_seed,
                expected_cap=expected_cap,
                expected_device=expected_device,
            )
            s_r, s_g, s_s = _verify_single_arm_dir(
                cand / "scaled",
                arm="scaled",
                expected_item_hashes=expected_item_hashes,
                expected_seed=expected_seed,
                expected_cap=expected_cap,
                expected_device=expected_device,
            )
            # Pairwise cross-arm invariants: identical item_id, prompt_sha256, seed_used, input_tokens, references
            b_map = {r["item_id"]: r for r in b_r}
            s_map = {r["item_id"]: r for r in s_r}
            bg_map = {g["item_id"]: g for g in b_g}
            sg_map = {g["item_id"]: g for g in s_g}
            for iid in expected_item_hashes:
                if b_map[iid]["seed_used"] != s_map[iid]["seed_used"]:
                    raise ValueError(f"Mismatched per-item seed on {iid}")
                if b_map[iid]["input_tokens"] != s_map[iid]["input_tokens"]:
                    raise ValueError(f"Mismatched input_tokens on {iid}")
                if bg_map[iid]["references"] != sg_map[iid]["references"]:
                    raise ValueError(f"Mismatched references on {iid}")
            # Same hardware/device across arms
            b_gpu = ((b_s.get("binding") or {}).get("execution_identity") or {}).get("cuda_gpu")
            s_gpu = ((s_s.get("binding") or {}).get("execution_identity") or {}).get("cuda_gpu")
            if b_gpu != s_gpu:
                raise ValueError(f"Mismatched GPU across arms in {cand}: {b_gpu} vs {s_gpu}")
            verified.append(
                (
                    cand,
                    {
                        "baseline": (b_r, b_g, b_s),
                        "scaled": (s_r, s_g, s_s),
                    },
                )
            )
        except Exception as exc:
            errors.append(f"{cand.name}: {exc}")

    if len(verified) == 0:
        raise ValueError(f"Zero verified pairs in {shard_root}. Failures: {'; '.join(errors)}")
    if len(verified) > 1:
        raise ValueError(f"Ambiguous multiple verified pairs in {shard_root}: {[str(p) for p, _ in verified]}")
    return verified[0]


def merge_verified_shards(
    *,
    shards_manifest_path: Path,
    results_stage_dir: Path,
    merged_out_dir: Path,
    expected_device: str | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """
    Strictly verify and merge all shards declared in `shards_manifest.json` into
    `<merged_out_dir>/{baseline,scaled}/{raw/responses.jsonl,raw/graded.jsonl,summary.json,run_manifest.json}`.
    Rejects dropped shards, duplicates, corrupt prompts, mismatched seeds, altered hashes,
    and mixed GPU/device/cap settings across shards.
    """
    manifest = json.loads(shards_manifest_path.read_text(encoding="utf-8"))
    expected_seed = int(manifest["seed"])
    expected_cap = int(manifest["cap"])

    merged_resp: dict[str, list[dict[str, Any]]] = {"baseline": [], "scaled": []}
    merged_grad: dict[str, list[dict[str, Any]]] = {"baseline": [], "scaled": []}
    seen_ids: dict[str, set[str]] = {"baseline": set(), "scaled": set()}
    gpu_identities: set[str] = set()
    selected_attempts: dict[str, str] = {}
    sample_bindings: dict[str, dict[str, Any]] = {}

    for shard in manifest["shards"]:
        sid = shard["shard_id"]
        shard_root = results_stage_dir / sid
        if not shard_root.exists():
            raise FileNotFoundError(f"Dropped/missing shard directory: {shard_root}")

        chosen_dir, arms_data = _select_verified_shard_pair(
            shard_root,
            expected_item_hashes=shard["item_prompt_hashes"],
            expected_seed=expected_seed,
            expected_cap=expected_cap,
            expected_device=expected_device,
        )
        selected_attempts[sid] = str(chosen_dir)

        for arm in ("baseline", "scaled"):
            r_rows, g_rows, s_obj = arms_data[arm]
            exec_id = (s_obj.get("binding") or {}).get("execution_identity") or {}
            gpu_tag = json.dumps({"device": exec_id.get("device"), "cuda_gpu": exec_id.get("cuda_gpu")}, sort_keys=True)
            gpu_identities.add(gpu_tag)
            sample_bindings.setdefault(arm, s_obj.get("binding") or {})
            for r in r_rows:
                iid = r["item_id"]
                if iid in seen_ids[arm]:
                    raise ValueError(f"Duplicate item_id across shards ({arm}): {iid}")
                seen_ids[arm].add(iid)
                merged_resp[arm].append(r)
            merged_grad[arm].extend(g_rows)

    if len(gpu_identities) != 1:
        raise ValueError(f"Mixed hardware/devices across shards! Refusing to pool: {sorted(gpu_identities)}")

    expected_all = {iid for s in manifest["shards"] for iid in s["item_ids"]}
    for arm in ("baseline", "scaled"):
        if seen_ids[arm] != expected_all:
            raise ValueError(f"Merged {arm} missing items: {sorted(expected_all - seen_ids[arm])[:5]}")

    if merged_out_dir.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite merged output dir: {merged_out_dir}")

    # Load full parent items_manifest for summarize_graded
    parent_items, _, _ = load_ruler_dataset(Path(manifest["parent_dataset_dir"]))
    parent_by_id = {it["item_id"]: it for it in parent_items}
    selected_items = [parent_by_id[iid] for iid in sorted(expected_all)]

    from scripts.run_ruler_screen import summarize_graded  # noqa: E402

    merge_report: dict[str, Any] = {
        "schema_version": "validation_v2_merged_shards_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "shards_manifest_sha256": sha256_file(shards_manifest_path),
        "stage": manifest["stage"],
        "seed": expected_seed,
        "cap": expected_cap,
        "n_shards_merged": len(manifest["shards"]),
        "n_pairs": len(selected_items),
        "gpu_identity": json.loads(next(iter(gpu_identities))),
        "selected_attempts": selected_attempts,
        "arms": {},
    }

    for arm in ("baseline", "scaled"):
        arm_out = merged_out_dir / arm
        (arm_out / "raw").mkdir(parents=True, exist_ok=True)
        resp_p = arm_out / "raw" / "responses.jsonl"
        grad_p = arm_out / "raw" / "graded.jsonl"

        r_sorted = sorted(merged_resp[arm], key=lambda x: x["item_id"])
        g_sorted = sorted(merged_grad[arm], key=lambda x: x["item_id"])
        with resp_p.open("w", encoding="utf-8") as rf:
            for r in r_sorted:
                rf.write(json.dumps(r, ensure_ascii=False) + "\n")
        with grad_p.open("w", encoding="utf-8") as gf:
            for g in g_sorted:
                gf.write(json.dumps(g, ensure_ascii=False) + "\n")

        summary = summarize_graded(
            selected_items,
            {r["item_id"]: r for r in r_sorted},
            {g["item_id"]: g for g in g_sorted},
        )
        summary["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        summary["merged_from_shards"] = len(manifest["shards"])
        summary["binding"] = sample_bindings[arm]
        summary["binding_sha256"] = sha256_json(sample_bindings[arm])
        summary["responses_jsonl_sha256"] = sha256_file(resp_p)
        summary["graded_jsonl_sha256"] = sha256_file(grad_p)

        sum_p = arm_out / "summary.json"
        man_p = arm_out / "run_manifest.json"
        if overwrite:
            for p in (sum_p, man_p):
                if p.exists():
                    p.unlink()
        write_new_json(sum_p, summary)
        write_new_json(
            man_p,
            {
                "merged_from_shards_manifest": str(shards_manifest_path),
                "shards_manifest_sha256": merge_report["shards_manifest_sha256"],
                "selected_attempts": selected_attempts,
                "binding": sample_bindings[arm],
            },
        )
        merge_report["arms"][arm] = {
            "macro_official_score_pct": summary["macro_official_score_pct"],
            "macro_strict_completion_pct": summary["macro_strict_completion_pct"],
            "responses_jsonl_sha256": summary["responses_jsonl_sha256"],
            "graded_jsonl_sha256": summary["graded_jsonl_sha256"],
        }

    rep_p = merged_out_dir / "merge_verification.json"
    if overwrite and rep_p.exists():
        rep_p.unlink()
    write_new_json(rep_p, merge_report)
    return merge_report


def forecast_stage_cost(
    *,
    shards_manifest_path: Path,
    sec_per_req_modal_l4: float = 39.453,
    sec_per_req_runpod_4500: float = 21.5,
    overhead_pct: float = 0.25,
) -> dict[str, Any]:
    m = json.loads(shards_manifest_path.read_text(encoding="utf-8"))
    n_gen = int(m["total_generations"])
    n_shards = int(m["n_shards"])
    # Add ~45s cold-start/load overhead per shard on Modal
    modal_raw_sec = n_gen * sec_per_req_modal_l4 + n_shards * 45.0
    modal_usd_base = modal_raw_sec * MODAL_L4_USD_PER_SEC
    modal_usd_with_cont = modal_usd_base * (1.0 + overhead_pct)

    runpod_raw_hr = (n_gen * sec_per_req_runpod_4500) / 3600.0 + 0.15  # +9m setup/export
    runpod_usd_base = runpod_raw_hr * RUNPOD_RTX4500_USD_PER_HR
    runpod_usd_with_cont = runpod_usd_base * (1.0 + overhead_pct)

    return {
        "stage": m["stage"],
        "cap": m["cap"],
        "seed": m["seed"],
        "n_pairs": m["total_pairs"],
        "n_generations": n_gen,
        "n_shards": n_shards,
        "modal_l4_forecast": {
            "assumed_sec_per_req": sec_per_req_modal_l4,
            "est_hours_raw": round(modal_raw_sec / 3600.0, 2),
            "est_usd_raw": round(modal_usd_base, 2),
            "est_usd_with_25pct_contingency": round(modal_usd_with_cont, 2),
            "per_shard_est_minutes": round((modal_raw_sec / max(1, n_shards)) / 60.0, 1),
        },
        "runpod_rtx4500_forecast": {
            "assumed_sec_per_req": sec_per_req_runpod_4500,
            "est_hours_raw": round(runpod_raw_hr, 2),
            "est_usd_raw": round(runpod_usd_base, 2),
            "est_usd_with_25pct_contingency": round(runpod_usd_with_cont, 2),
        },
        "runnable_commands": {
            "modal_dry_run": (
                f"~/.venvs/lfm3-modal/bin/python scripts/modal_validation.py "
                f"--shard-manifest {shards_manifest_path} --stage {m['stage']} --cap {m['cap']} --dry-run"
            ),
            "modal_run": (
                f"~/.venvs/lfm3-modal/bin/modal run scripts/modal_validation.py "
                f"--shard-manifest {shards_manifest_path} --stage {m['stage']} --cap {m['cap']}"
            ),
            "runpod_shard_0": (
                f"bash scripts/runpod_validation.sh shard {shards_manifest_path} shard_000 {m['cap']} {m['seed']}"
            ),
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Validation v2 deterministic sharding, dry-run forecast, and verified merge.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_sh = sub.add_parser("shard", help="Create deterministic balanced shards")
    p_sh.add_argument("--dataset-dir", type=Path, required=True)
    p_sh.add_argument("--out-dir", type=Path, required=True)
    p_sh.add_argument("--stage", type=str, required=True)
    p_sh.add_argument("--pairs-per-task-per-shard", type=int, default=1)
    p_sh.add_argument("--max-pairs-per-task", type=int, default=None)
    p_sh.add_argument("--max-pairs-per-shard", type=int, default=None)
    p_sh.add_argument("--seed", type=int, default=42)
    p_sh.add_argument("--cap", type=int, default=512)
    p_sh.add_argument("--overwrite", action="store_true")

    p_fc = sub.add_parser("dry-run", help="Forecast cost and emit runnable commands")
    p_fc.add_argument("--shards-manifest", type=Path, required=True)
    p_fc.add_argument("--sec-per-req-modal", type=float, default=39.453)
    p_fc.add_argument("--sec-per-req-runpod", type=float, default=21.5)

    p_mg = sub.add_parser("merge", help="Strictly verify and merge completed shards")
    p_mg.add_argument("--shards-manifest", type=Path, required=True)
    p_mg.add_argument("--results-stage-dir", type=Path, required=True)
    p_mg.add_argument("--merged-out-dir", type=Path, required=True)
    p_mg.add_argument("--expected-device", type=str, default=None)
    p_mg.add_argument("--overwrite", action="store_true")

    args = p.parse_args()
    if args.cmd == "shard":
        res = create_balanced_shards(
            dataset_dir=args.dataset_dir if args.dataset_dir.is_absolute() else (ROOT / args.dataset_dir),
            out_dir=args.out_dir if args.out_dir.is_absolute() else (ROOT / args.out_dir),
            stage=args.stage,
            pairs_per_task_per_shard=args.pairs_per_task_per_shard,
            max_pairs_per_task=args.max_pairs_per_task,
            max_pairs_per_shard=args.max_pairs_per_shard,
            seed=args.seed,
            cap=args.cap,
            overwrite=args.overwrite,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "shards"}, indent=2), flush=True)
    elif args.cmd == "dry-run":
        sm = args.shards_manifest if args.shards_manifest.is_absolute() else (ROOT / args.shards_manifest)
        print(
            json.dumps(
                forecast_stage_cost(
                    shards_manifest_path=sm,
                    sec_per_req_modal_l4=args.sec_per_req_modal,
                    sec_per_req_runpod_4500=args.sec_per_req_runpod,
                ),
                indent=2,
            ),
            flush=True,
        )
    elif args.cmd == "merge":
        sm = args.shards_manifest if args.shards_manifest.is_absolute() else (ROOT / args.shards_manifest)
        rs = args.results_stage_dir if args.results_stage_dir.is_absolute() else (ROOT / args.results_stage_dir)
        mo = args.merged_out_dir if args.merged_out_dir.is_absolute() else (ROOT / args.merged_out_dir)
        print(
            json.dumps(
                merge_verified_shards(
                    shards_manifest_path=sm,
                    results_stage_dir=rs,
                    merged_out_dir=mo,
                    expected_device=args.expected_device,
                    overwrite=args.overwrite,
                ),
                indent=2,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
