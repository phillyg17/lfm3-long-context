"""
Retrieval v3 Modal L4 runner (todo_retrieval_followup.md lines 24–26 & §Phase 1).

Enforces:
  - Single private L4 (`cpu=2`, `memory=16384`, `max_containers=1`, `min_containers=0`,
    `scaledown_window=10`, `retries=0` — NO automatic retry!).
  - Shorter timeout for small pilot (`600s`), `1200s` (`<= 1800s`) for 1-group (6-req) transfer shards.
  - Separate persistent ledger `results/retrieval_v3/ledger.json` via `src/lfm3_lc/v3_budget.py`.
  - Pre-job gate checks full timeout cost + overhead AND projected remaining phase with 25%
    contingency against phase ceiling ($1.75), overall v3 ceiling ($8.25), and verified
    promotional credits minus pending charges & $4 reserve.
  - Durable in-progress reservation + completed/failed/interrupted accounting.
  - Operational logging ONLY (`--suppress-live-scores`; zero scores printed).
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
OUTPUTS = ("run_manifest.json", "summary.json", "raw/responses.jsonl")
L4_RATE = 0.000206 + 2 * 0.0000131 + 16 * 0.00000222
PILOT_TIMEOUT_S = 600
SHARD_TIMEOUT_S = 1200

app = modal.App("lfm3-retrieval-v3")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.15.0", "transformers==5.27.1")
    .run_commands(f"hf download LiquidAI/LFM3-1.7B --revision {REVISION} --local-dir /opt/LFM3-1.7B")
    .env({"HF_HUB_OFFLINE": "1"})
)
for source in (
    "scripts/run_retrieval_v3_local.py",
    "src/lfm3_lc/__init__.py",
    "src/lfm3_lc/runner.py",
    "src/lfm3_lc/provenance.py",
    "src/lfm3_lc/scoring.py",
    "src/lfm3_lc/final_answer_scorer.py",
    "src/lfm3_lc/retrieval_v3.py",
):
    image = image.add_local_file(ROOT / source, str(REMOTE / source))


def _execute_remote_shard(files: dict[str, bytes], cap: int) -> dict[str, Any]:
    sys.path.insert(0, str(REMOTE / "src"))
    from lfm3_lc.provenance import checkpoint_manifest_hashes

    if checkpoint_manifest_hashes("/opt/LFM3-1.7B")["checkpoint_fingerprint"] != FINGERPRINT:
        raise ValueError("Unexpected checkpoint fingerprint inside Modal v3 worker!")

    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        data_dir = Path(tmp) / "shard"
        out_dir = Path(tmp) / "out"
        data_dir.mkdir(parents=True)
        for name in INPUTS:
            (data_dir / name).write_bytes(files[name])
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(REMOTE / "scripts/run_retrieval_v3_local.py"),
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
                "--max-new-tokens",
                str(cap),
                "--temperature",
                "0.6",
                "--top-p",
                "0.95",
                "--prefill-chunk",
                "4096",
                "--suppress-live-scores",
            ],
            check=True,
        )
        elapsed = time.monotonic() - t0
        return {
            "subprocess_seconds": round(elapsed, 2),
            "artifacts": {name: (out_dir / name).read_bytes() for name in OUTPUTS},
        }


@app.function(
    image=image,
    gpu="L4",
    cpu=2,
    memory=16384,
    timeout=PILOT_TIMEOUT_S,
    max_containers=1,
    min_containers=0,
    scaledown_window=10,
    retries=0,
)
def run_v3_pilot_worker(files: dict[str, bytes], cap: int = 4096) -> dict[str, Any]:
    return _execute_remote_shard(files, cap)


@app.function(
    image=image,
    gpu="L4",
    cpu=2,
    memory=16384,
    timeout=SHARD_TIMEOUT_S,
    max_containers=1,
    min_containers=0,
    scaledown_window=10,
    retries=0,
)
def run_v3_shard_worker(files: dict[str, bytes], cap: int = 4096) -> dict[str, Any]:
    return _execute_remote_shard(files, cap)


def _ledger_path() -> Path:
    return ROOT / "results/retrieval_v3/ledger.json"


def _verify_saved_v3_shard(shard_dest: Path, expected_hashes: dict[str, str], expected_cap: int) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from lfm3_lc.retrieval_v3 import verify_saved_v3_shard

    verify_saved_v3_shard(shard_dest, expected_hashes, expected_cap, expected_fingerprint=FINGERPRINT)


def _reconcile_live_billing_cli(stage_label: str) -> dict[str, Any]:
    sys.path.insert(0, str(ROOT / "src"))
    from lfm3_lc.v3_budget import reconcile_v3_billing

    modal_bin = Path("/Users/phillyg/.venvs/lfm3-modal/bin/modal")
    proc = subprocess.run(
        [str(modal_bin), "billing", "report", "--for", "this month", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    items = json.loads(proc.stdout)
    monthly = round(sum(float(x["cost"]) for x in items), 4)
    rem = round(max(0.0, 30.0 - monthly), 4)
    apps: dict[str, float] = {}
    for x in items:
        k = f"{x['description']}_{x['object_id']}_{x['interval_start'][:10]}"
        apps[k] = round(apps.get(k, 0.0) + float(x["cost"]), 6)
    return reconcile_v3_billing(
        _ledger_path(),
        stage=stage_label,
        monthly_total_billed_usd=monthly,
        verified_remaining_promo_usd=rem,
        pending_charges_usd=0.0,
        apps=apps,
    )


def _select_shards(manifest: dict[str, Any], shard_ids: str) -> list[dict[str, Any]]:
    if not shard_ids or shard_ids == "all":
        return list(manifest["shards"])
    wanted = {s.strip() for s in shard_ids.split(",") if s.strip()}
    chosen = [s for s in manifest["shards"] if s["shard_id"] in wanted]
    if len(chosen) != len(wanted):
        found = {s["shard_id"] for s in chosen}
        raise ValueError(f"Unknown shard IDs: {sorted(wanted - found)}")
    return chosen


@app.local_entrypoint()
def main(
    shard_manifest: str,
    stage: str,
    phase: str = "phase1",
    cap: int = 4096,
    shard_ids: str = "all",
    is_pilot: bool = False,
    projected_remaining_phase_raw_usd: float = 1.25,
    dry_run: bool = False,
):
    sys.path.insert(0, str(ROOT / "src"))
    from lfm3_lc.v3_budget import check_v3_modal_job_gate, finalize_v3_job, record_v3_job_start

    sm_p = Path(shard_manifest)
    if not sm_p.is_absolute():
        sm_p = ROOT / sm_p
    manifest = json.loads(sm_p.read_text(encoding="utf-8"))
    selected = _select_shards(manifest, shard_ids)
    timeout_s = PILOT_TIMEOUT_S if is_pilot else SHARD_TIMEOUT_S

    if dry_run:
        gate = check_v3_modal_job_gate(
            _ledger_path(),
            phase=phase,
            timeout_seconds=timeout_s,
            projected_remaining_phase_raw_usd=projected_remaining_phase_raw_usd,
        )
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "phase": phase,
                    "stage": stage,
                    "is_pilot": is_pilot,
                    "timeout_seconds": timeout_s,
                    "n_shards": len(selected),
                    "total_requests": sum(s["n_requests"] for s in selected),
                    "gate": gate,
                },
                indent=2,
            )
        )
        return

    out_base = ROOT / "results/retrieval_v3" / stage / "modal_l4" / f"cap{cap}"
    worker_fn = run_v3_pilot_worker if is_pilot else run_v3_shard_worker

    rem_shards_count = len(selected)
    for idx, sh in enumerate(selected):
        sid = sh["shard_id"]
        shard_dest = out_base / sid
        if (shard_dest / "summary.json").exists():
            print(f"[modal_retrieval_v3] {sid} already present; verifying SHA256...", flush=True)
            _verify_saved_v3_shard(shard_dest, sh["item_prompt_hashes"], cap)
            continue

        # Scale projected remaining phase cost proportionally across remaining shards in this call
        frac = max(1, rem_shards_count - idx) / max(1, rem_shards_count)
        proj_rem_now = projected_remaining_phase_raw_usd * frac
        gate = check_v3_modal_job_gate(
            _ledger_path(),
            phase=phase,
            timeout_seconds=timeout_s,
            projected_remaining_phase_raw_usd=proj_rem_now,
        )
        if not gate["allowed"]:
            print(
                f"[modal_retrieval_v3] HARD BUDGET STOP before {sid}: {gate['refusal_reasons']}",
                flush=True,
            )
            break

        sdir = Path(sh["shard_dir"])
        files = {name: (sdir / name).read_bytes() for name in INPUTS}
        print(
            f"[modal_retrieval_v3] Launching {sid} ({sh['n_requests']} reqs, cap={cap}, timeout={timeout_s}s) "
            f"[phase_spent=${gate['phase_spent_usd']:.3f}/${gate['phase_ceiling_usd']:.2f}, "
            f"timeout_cost=${gate['full_timeout_cost_plus_overhead_usd']:.3f}, "
            f"promo_rem=${gate['verified_remaining_promo_usd']:.2f}]",
            flush=True,
        )

        job_id, _ = record_v3_job_start(
            _ledger_path(),
            phase=phase,
            stage=stage,
            shard_id=sid,
            timeout_seconds=timeout_s,
            full_timeout_cost_usd=gate["full_timeout_cost_plus_overhead_usd"],
            n_requests=sh["n_requests"],
        )

        t0 = time.monotonic()
        try:
            res = worker_fn.remote(files, int(cap))
            (shard_dest / "raw").mkdir(parents=True, exist_ok=True)
            for name, raw_b in res["artifacts"].items():
                (shard_dest / name).write_bytes(raw_b)
            _verify_saved_v3_shard(shard_dest, sh["item_prompt_hashes"], cap)
            wall_s = time.monotonic() - t0
            est_usd = wall_s * L4_RATE
            finalize_v3_job(
                _ledger_path(),
                job_id=job_id,
                status="completed",
                wall_seconds=wall_s,
                est_wall_usd=est_usd,
                dest_dir=str(shard_dest),
            )
            # Reconcile live Modal billing after EVERY shard (todo_retrieval_followup.md line 25)
            rec = _reconcile_live_billing_cli(f"{stage}_{sid}")
            print(
                f"  [{sid}] COMPLETE wall={wall_s:.1f}s est=${est_usd:.3f} "
                f"phase_spent=${rec['spend_by_phase_usd'].get(phase, 0.0):.3f} "
                f"promo_rem=${rec['verified_remaining_promo_usd']:.4f}",
                flush=True,
            )
        except KeyboardInterrupt:
            wall_s = time.monotonic() - t0
            finalize_v3_job(
                _ledger_path(),
                job_id=job_id,
                status="interrupted",
                wall_seconds=wall_s,
                est_wall_usd=wall_s * L4_RATE,
                dest_dir=str(shard_dest),
                error="KeyboardInterrupt",
            )
            raise
        except BaseException as exc:
            wall_s = time.monotonic() - t0
            finalize_v3_job(
                _ledger_path(),
                job_id=job_id,
                status="failed",
                wall_seconds=wall_s,
                est_wall_usd=wall_s * L4_RATE,
                dest_dir=str(shard_dest),
                error=f"{type(exc).__name__}: {exc}",
            )
            raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Offline dry-run check for modal_retrieval_v3.py")
    p.add_argument("--shard-manifest", required=True)
    p.add_argument("--stage", required=True)
    p.add_argument("--phase", default="phase1")
    p.add_argument("--cap", type=int, default=4096)
    p.add_argument("--shard-ids", default="all")
    p.add_argument("--is-pilot", action="store_true")
    p.add_argument("--projected-remaining-phase-raw-usd", type=float, default=1.25)
    args = p.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    from lfm3_lc.v3_budget import check_v3_modal_job_gate

    sm_p = Path(args.shard_manifest)
    if not sm_p.is_absolute():
        sm_p = ROOT / sm_p
    manifest = json.loads(sm_p.read_text(encoding="utf-8"))
    selected = _select_shards(manifest, args.shard_ids)
    timeout_s = PILOT_TIMEOUT_S if args.is_pilot else SHARD_TIMEOUT_S
    gate = check_v3_modal_job_gate(
        _ledger_path(),
        phase=args.phase,
        timeout_seconds=timeout_s,
        projected_remaining_phase_raw_usd=args.projected_remaining_phase_raw_usd,
    )
    print(json.dumps({"dry_run": True, "timeout_seconds": timeout_s, "n_shards": len(selected), "gate": gate}, indent=2))
