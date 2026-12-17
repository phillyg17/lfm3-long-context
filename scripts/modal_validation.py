"""
Validation v2 Modal L4 worker adapted from scripts/modal_ruler_pilot.py (Mac-2b).

Accepts a shards manifest, stage, cap, optional shard-id filter, and output root.
Runs the existing scripts/run_ruler_screen.py inside a single private L4 container
(`max_containers=1`, `cpu=2`, `memory=16384`, `timeout=1800`, `scaledown_window=10`),
saves each completed arm immediately on the Mac under:
    results/validation_v2/<stage>/modal_l4/seed<seed>/cap<cap>/<shard_id>/<arm>/
verifies both JSONL SHA256 hashes, prompt hashes, seeds, and exact active hook layers,
uses the latest verified promotional balance from `results/validation_v2/modal_ledger.json`
(never a hardcoded default), enforces persistent cumulative spend + timeout fit before
every shard, and accounts for completed, failed, interrupted, and orphaned GPU jobs.

Offline dry-run (no GPU started):
    ~/.venvs/lfm3-modal/bin/python scripts/modal_validation.py \
        --shard-manifest <path> --stage <stage> --cap <cap> --dry-run

Run on Modal L4 (promotional credits only):
    ~/.venvs/lfm3-modal/bin/modal run scripts/modal_validation.py \
        --shard-manifest <path> --stage <stage> --cap <cap> [--shard-ids shard_000]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import modal

ROOT = Path(__file__).resolve().parents[1]
REMOTE = Path("/opt/lfm3")
REVISION = "f382538cba9c99c6706a608e91c567c7b530b751"
FINGERPRINT = "877972c76376710f377f06b5"
INPUTS = ("dataset_meta.json", "items_manifest.jsonl", "prompts.jsonl.gz")
OUTPUTS = ("run_manifest.json", "summary.json", "raw/responses.jsonl", "raw/graded.jsonl")
ARMS = {
    "baseline": ["--intervention-mode", "none"],
    "scaled": [
        "--intervention-mode",
        "global_logit_scale",
        "--logit-scale-c",
        "0.10",
        "--logit-scale-l0",
        "8192",
    ],
}
# Modal list prices in USD/second for L4 GPU + 2 CPU cores + 16 GiB requested RAM ($0.963792/hr)
L4_RATE = 0.000206
REQUESTED_RATE = L4_RATE + 2 * 0.0000131 + 16 * 0.00000222
# Reconciled 30-minute container timeout matching todo_compute_plan.md and protocols/output_budget_v2.md
MODAL_JOB_TIMEOUT_SECONDS = 1800

app = modal.App("lfm3-validation-v2")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.15.0", "transformers==5.27.1")
    .run_commands(f"hf download LiquidAI/LFM3-1.7B --revision {REVISION} --local-dir /opt/LFM3-1.7B")
    .env({"HF_HUB_OFFLINE": "1"})
)
for source in (
    "scripts/run_ruler_screen.py",
    "src/lfm3_lc/__init__.py",
    "src/lfm3_lc/runner.py",
    "src/lfm3_lc/provenance.py",
    "src/lfm3_lc/ruler_adapter.py",
    "src/lfm3_lc/scoring.py",
):
    image = image.add_local_file(ROOT / source, str(REMOTE / source))


def _worker_cmd(
    data_dir: Path,
    out_dir: Path,
    *,
    arm: str,
    cap: int,
    seed: int,
    save_token_ids: bool,
    suppress_live_scores: bool,
) -> list[str]:
    cmd = [
        sys.executable,
        "-u",
        str(REMOTE / "scripts/run_ruler_screen.py"),
        "--dataset-dir",
        str(data_dir),
        "--model-dir",
        "/opt/LFM3-1.7B",
        "--out-dir",
        str(out_dir),
        "--device",
        "cuda",
        "--dtype",
        "bfloat16",
        "--attn-impl",
        "sdpa",
        "--no-enable-thinking",
        "--max-new-tokens",
        str(cap),
        "--temperature",
        "0.6",
        "--top-p",
        "0.95",
        "--seed",
        str(seed),
        "--prefill-chunk",
        "4096",
        *ARMS[arm],
    ]
    if save_token_ids:
        cmd.append("--save-token-ids")
    if suppress_live_scores:
        cmd.append("--suppress-live-scores")
    return cmd


@app.function(
    image=image,
    gpu="L4",
    cpu=2,
    memory=16384,
    timeout=MODAL_JOB_TIMEOUT_SECONDS,
    max_containers=1,
    min_containers=0,
    scaledown_window=10,
)
def run_shard_worker(
    files: dict[str, bytes],
    arm_order: list[str],
    cap: int,
    seed: int,
    save_token_ids: bool = False,
    suppress_live_scores: bool = False,
):
    sys.path.insert(0, str(REMOTE / "src"))
    from lfm3_lc.provenance import checkpoint_manifest_hashes
    from lfm3_lc.ruler_adapter import load_ruler_dataset

    if checkpoint_manifest_hashes("/opt/LFM3-1.7B")["checkpoint_fingerprint"] != FINGERPRINT:
        raise ValueError("Unexpected checkpoint fingerprint inside Modal worker!")

    t_container_start = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        data_dir = Path(tmp) / "shard"
        data_dir.mkdir(parents=True)
        for name in INPUTS:
            (data_dir / name).write_bytes(files[name])
        load_ruler_dataset(data_dir)
        for arm in arm_order:
            out_dir = Path(tmp) / arm
            t0 = time.monotonic()
            subprocess.run(
                _worker_cmd(
                    data_dir,
                    out_dir,
                    arm=arm,
                    cap=cap,
                    seed=seed,
                    save_token_ids=save_token_ids,
                    suppress_live_scores=suppress_live_scores,
                ),
                check=True,
            )
            elapsed = time.monotonic() - t0
            yield {
                "arm": arm,
                "subprocess_seconds": round(elapsed, 2),
                "container_elapsed_seconds": round(time.monotonic() - t_container_start, 2),
                "artifacts": {name: (out_dir / name).read_bytes() for name in OUTPUTS},
            }


def _verify_saved_arm(
    arm_dir: Path,
    *,
    arm: str,
    expected_hashes: dict[str, str],
    expected_cap: int,
    expected_seed: int,
) -> list[dict[str, Any]]:
    sys.path.insert(0, str(ROOT / "src"))
    from lfm3_lc.provenance import sha256_file, validate_response_rows

    summary = json.loads((arm_dir / "summary.json").read_text(encoding="utf-8"))
    for key in ("responses", "graded"):
        if sha256_file(arm_dir / "raw" / f"{key}.jsonl") != summary[f"{key}_jsonl_sha256"]:
            raise ValueError(f"SHA256 mismatch on {key}.jsonl for {arm_dir}")
    rows = [json.loads(ln) for ln in (arm_dir / "raw/responses.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    check = validate_response_rows(rows, list(expected_hashes), summary["binding_sha256"])
    if not check["valid"]:
        raise ValueError(f"validate_response_rows failed for {arm_dir}: {check}")
    if any(r["prompt_sha256"] != expected_hashes[r["item_id"]] for r in rows):
        raise ValueError(f"prompt_sha256 mismatch in {arm_dir}")
    binding = summary["binding"]
    if binding["checkpoint_fingerprint"] != FINGERPRINT:
        raise ValueError(f"Wrong checkpoint fingerprint in {arm_dir}")
    if int(binding["max_new_tokens"]) != int(expected_cap) or int(binding["seed"]) != int(expected_seed):
        raise ValueError(f"Cap/seed mismatch in {arm_dir}")
    exp_layers = {2, 6, 10, 14, 18, 22} if arm == "scaled" else set()
    for r in rows:
        active = {int(k) for k, v in (r.get("hook_call_counts") or {}).items() if int(v) > 0}
        if active != exp_layers:
            raise ValueError(f"Unexpected hook layers in {arm_dir} ({r['item_id']}): {active}")
    return rows


def _ledger_path() -> Path:
    return ROOT / "results/validation_v2/modal_ledger.json"


def _check_budget_before_shard(
    *,
    n_pairs: int,
    cap: int,
    max_cumulative_usd: float,
    verified_remaining_promo_usd: float | None,
    enforce_timeout_fit: bool = True,
) -> dict[str, Any]:
    sys.path.insert(0, str(ROOT / "src"))
    from lfm3_lc.modal_budget import check_modal_budget_for_next_shard

    return check_modal_budget_for_next_shard(
        _ledger_path(),
        n_pairs=n_pairs,
        cap=cap,
        stage_cumulative_limit_usd=max_cumulative_usd,
        verified_remaining_promo_usd=verified_remaining_promo_usd,
        job_timeout_seconds=MODAL_JOB_TIMEOUT_SECONDS,
        enforce_timeout_fit=enforce_timeout_fit,
    )


def _select_shards(manifest: dict[str, Any], shard_ids: str) -> list[dict[str, Any]]:
    if not shard_ids or shard_ids == "all":
        return list(manifest["shards"])
    wanted = {s.strip() for s in shard_ids.split(",") if s.strip()}
    chosen = [s for s in manifest["shards"] if s["shard_id"] in wanted]
    if len(chosen) != len(wanted):
        found = {s["shard_id"] for s in chosen}
        raise ValueError(f"Requested shard IDs not found: {sorted(wanted - found)}")
    return chosen


def _local_preflight(
    shard_manifest: str,
    stage: str,
    cap: int,
    shard_ids: str,
    out_root: str,
    max_usd_budget: float = 2.0,
    verified_remaining_promo_usd: float | None = None,
) -> dict[str, Any]:
    sys.path.insert(0, str(ROOT / "src"))
    from lfm3_lc.ruler_adapter import load_ruler_dataset

    sm_path = Path(shard_manifest)
    if not sm_path.is_absolute():
        sm_path = ROOT / sm_path
    manifest = json.loads(sm_path.read_text(encoding="utf-8"))
    selected = _select_shards(manifest, shard_ids)
    total_pairs = 0
    max_pairs_in_shard = 0
    for sh in selected:
        sdir = Path(sh["shard_dir"])
        items, _, _ = load_ruler_dataset(sdir)
        if len(items) != sh["n_pairs"]:
            raise ValueError(f"Shard {sh['shard_id']} item count mismatch")
        total_pairs += len(items)
        max_pairs_in_shard = max(max_pairs_in_shard, len(items))
    gate = _check_budget_before_shard(
        n_pairs=max(1, max_pairs_in_shard),
        cap=cap,
        max_cumulative_usd=max_usd_budget,
        verified_remaining_promo_usd=verified_remaining_promo_usd,
        enforce_timeout_fit=True,
    )
    return {
        "dry_run": True,
        "stage": stage,
        "cap": int(cap),
        "seed": int(manifest["seed"]),
        "job_timeout_seconds": MODAL_JOB_TIMEOUT_SECONDS,
        "n_shards_selected": len(selected),
        "shard_ids": [s["shard_id"] for s in selected],
        "total_pairs": total_pairs,
        "total_generations": 2 * total_pairs,
        "out_root": str(out_root),
        "budget_gate_next_shard": gate,
    }


@app.local_entrypoint()
def main(
    shard_manifest: str,
    stage: str,
    cap: int = 512,
    shard_ids: str = "all",
    out_root: str = "results/validation_v2",
    save_token_ids: bool = False,
    suppress_live_scores: bool = False,
    dry_run: bool = False,
    max_usd_budget: float = 2.0,
    verified_remaining_promo_usd: float | None = None,
):
    sys.path.insert(0, str(ROOT / "src"))
    from lfm3_lc.modal_budget import finalize_modal_job_entry, record_modal_job_start

    if dry_run:
        info = _local_preflight(
            shard_manifest,
            stage,
            cap,
            shard_ids,
            out_root,
            max_usd_budget=max_usd_budget,
            verified_remaining_promo_usd=verified_remaining_promo_usd,
        )
        print(json.dumps(info, indent=2))
        return

    sm_path = Path(shard_manifest)
    if not sm_path.is_absolute():
        sm_path = ROOT / sm_path
    manifest = json.loads(sm_path.read_text(encoding="utf-8"))
    seed = int(manifest["seed"])
    selected = _select_shards(manifest, shard_ids)
    out_base = Path(out_root) if Path(out_root).is_absolute() else (ROOT / out_root)

    for sh in selected:
        sid = sh["shard_id"]
        shard_dest = out_base / stage / "modal_l4" / f"seed{seed}" / f"cap{cap}" / sid
        # Skip already verified completed shards cleanly
        if (shard_dest / "baseline/summary.json").exists() and (shard_dest / "scaled/summary.json").exists():
            print(f"[modal_validation] {sid} already complete & present at {shard_dest}; verifying hashes...", flush=True)
            _verify_saved_arm(shard_dest / "baseline", arm="baseline", expected_hashes=sh["item_prompt_hashes"], expected_cap=cap, expected_seed=seed)
            _verify_saved_arm(shard_dest / "scaled", arm="scaled", expected_hashes=sh["item_prompt_hashes"], expected_cap=cap, expected_seed=seed)
            continue

        # Persistent cumulative budget & timeout check across restarts BEFORE launching shard!
        # Resolves latest verified promotional balance from modal_ledger.json when CLI override is None.
        gate = _check_budget_before_shard(
            n_pairs=sh["n_pairs"],
            cap=cap,
            max_cumulative_usd=max_usd_budget,
            verified_remaining_promo_usd=verified_remaining_promo_usd,
            enforce_timeout_fit=True,
        )
        if not gate["allowed"]:
            print(
                f"[modal_validation] HARD BUDGET/TIMEOUT STOP before {sid}: "
                f"reasons={gate['refusal_reasons']} "
                f"[cum=${gate['cumulative_spent_usd']:.3f}, proj=${gate['projected_next_shard_usd']:.3f}, "
                f"ceil=${gate['effective_ceiling_usd']:.3f}, bal_src={gate['balance_source']}]",
                flush=True,
            )
            break

        sdir = Path(sh["shard_dir"])
        files = {name: (sdir / name).read_bytes() for name in INPUTS}
        arm_order = list(sh["arm_order"])
        print(
            f"[modal_validation] Launching {sid} ({sh['n_pairs']} pairs, cap={cap}, seed={seed}, "
            f"timeout={MODAL_JOB_TIMEOUT_SECONDS}s, order={arm_order}) "
            f"[cum=${gate['cumulative_spent_usd']:.3f}, proj=${gate['projected_next_shard_usd']:.3f}, "
            f"ceil=${gate['effective_ceiling_usd']:.2f}, bal=${gate['verified_remaining_promo_usd']:.2f} ({gate['balance_source']})]",
            flush=True,
        )

        # Durably reserve in-progress job BEFORE remote GPU launch so even SIGKILL is accounted for
        job_id, _ = record_modal_job_start(
            _ledger_path(),
            stage=stage,
            shard_id=sid,
            cap=int(cap),
            seed=int(seed),
            n_pairs=int(sh["n_pairs"]),
            arm_order=arm_order,
            projected_est_usd=float(gate["projected_next_shard_usd"]),
            timeout_seconds=MODAL_JOB_TIMEOUT_SECONDS,
        )

        t_wall0 = time.monotonic()
        arm_rows: dict[str, list[dict[str, Any]]] = {}
        arm_secs: dict[str, float] = {}
        try:
            for msg in run_shard_worker.remote_gen(
                files,
                arm_order,
                int(cap),
                int(seed),
                bool(save_token_ids),
                bool(suppress_live_scores),
            ):
                arm = msg["arm"]
                arm_dir = shard_dest / arm
                (arm_dir / "raw").mkdir(parents=True, exist_ok=True)
                for name, raw_bytes in msg["artifacts"].items():
                    (arm_dir / name).write_bytes(raw_bytes)
                arm_rows[arm] = _verify_saved_arm(
                    arm_dir,
                    arm=arm,
                    expected_hashes=sh["item_prompt_hashes"],
                    expected_cap=cap,
                    expected_seed=seed,
                )
                arm_secs[arm] = float(msg["subprocess_seconds"])
                print(f"  [{sid}/{arm}] saved & SHA256-verified ({arm_secs[arm]:.1f}s subprocess)", flush=True)

            wall_s = time.monotonic() - t_wall0
            p_base = {(r["item_id"], r["seed_used"], r["input_tokens"]) for r in arm_rows["baseline"]}
            p_scal = {(r["item_id"], r["seed_used"], r["input_tokens"]) for r in arm_rows["scaled"]}
            if p_base != p_scal:
                raise ValueError(f"Cross-arm input/seed mismatch in {sid}!")

            est_sub_usd = sum(arm_secs.values()) * REQUESTED_RATE
            est_wall_usd = wall_s * REQUESTED_RATE
            updated_ledger = finalize_modal_job_entry(
                _ledger_path(),
                job_id=job_id,
                status="completed",
                wall_seconds=wall_s,
                est_wall_usd=est_wall_usd,
                est_subprocess_usd=est_sub_usd,
                subprocess_seconds=arm_secs,
                dest_dir=str(shard_dest),
            )
            print(
                f"  [{sid}] COMPLETE wall={wall_s:.1f}s est_wall_usd=${est_wall_usd:.3f} "
                f"cumulative_ledger=${updated_ledger['cumulative_estimated_usd_excluding_pilot']:.3f}",
                flush=True,
            )
        except KeyboardInterrupt:
            wall_s = time.monotonic() - t_wall0
            est_wall_usd = wall_s * REQUESTED_RATE
            updated_ledger = finalize_modal_job_entry(
                _ledger_path(),
                job_id=job_id,
                status="interrupted",
                wall_seconds=wall_s,
                est_wall_usd=est_wall_usd,
                subprocess_seconds=arm_secs or None,
                dest_dir=str(shard_dest),
                error="KeyboardInterrupt",
            )
            print(
                f"  [{sid}] INTERRUPTED after {wall_s:.1f}s (est_wall_usd=${est_wall_usd:.3f} recorded; "
                f"cumulative_ledger=${updated_ledger['cumulative_estimated_usd_excluding_pilot']:.3f})",
                flush=True,
            )
            raise
        except BaseException as exc:
            wall_s = time.monotonic() - t_wall0
            est_wall_usd = wall_s * REQUESTED_RATE
            updated_ledger = finalize_modal_job_entry(
                _ledger_path(),
                job_id=job_id,
                status="failed",
                wall_seconds=wall_s,
                est_wall_usd=est_wall_usd,
                subprocess_seconds=arm_secs or None,
                dest_dir=str(shard_dest),
                error=f"{type(exc).__name__}: {exc}",
            )
            print(
                f"  [{sid}] FAILED ({type(exc).__name__}: {exc}) after {wall_s:.1f}s "
                f"(est_wall_usd=${est_wall_usd:.3f} recorded; "
                f"cumulative_ledger=${updated_ledger['cumulative_estimated_usd_excluding_pilot']:.3f})",
                flush=True,
            )
            raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Offline preflight/dry-run for modal_validation.py (no GPU started).")
    p.add_argument("--shard-manifest", required=True)
    p.add_argument("--stage", required=True)
    p.add_argument("--cap", type=int, default=512)
    p.add_argument("--shard-ids", default="all")
    p.add_argument("--out-root", default="results/validation_v2")
    p.add_argument("--max-usd-budget", type=float, default=2.0)
    p.add_argument("--verified-remaining-promo-usd", type=float, default=None)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    print(
        json.dumps(
            _local_preflight(
                args.shard_manifest,
                args.stage,
                args.cap,
                args.shard_ids,
                args.out_root,
                max_usd_budget=args.max_usd_budget,
                verified_remaining_promo_usd=args.verified_remaining_promo_usd,
            ),
            indent=2,
        )
    )
