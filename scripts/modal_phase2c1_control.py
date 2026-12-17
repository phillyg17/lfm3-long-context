"""
Phase 2C-1 Matched Prose Control Separate Modal Entry Point (`todo_retrieval_phase2c1_control.md` §5):
  - Separate Modal app (`lfm3-retrieval-v3-phase2c1-control`); does NOT touch `scripts/modal_phase2c1.py`.
  - Single private NVIDIA A10 (`gpu="A10"`, `cpu=2`, `memory=16384`, `max_containers=1`,
    `min_containers=0`, `scaledown_window=10`, `retries=0` — zero idle billing, zero retries).
  - Reuses the exact cached `torch==2.15.0` / `transformers==5.27.1` / pinned `LiquidAI/LFM3-1.7B`
    (`f382538cba9c99c6706a608e91c567c7b530b751`, fingerprint `877972c76376710f377f06b5`) image layers.
  - Strict locked server-side timeouts:
      * Pilot (`timing_64k` `mid_0`): `450s` (`<= 450s`)
      * Sequential Shard 0 (`t000`, `t001`, 8 cells): `720s` (`<= 720s`)
      * Sequential Shard 1 (`t002`, `t003`, 8 cells): `720s` (`<= 720s`)
  - Persistent cumulative journal (`results/retrieval_v3/phase2c1_control/budget_journal.json`)
    independent of launcher restarts + immutable dated billing baseline + per-job billing receipts,
    synchronized with `results/retrieval_v3/ledger.json`.
  - Refuses to launch unless live pricing, pending charges, promo balance ($4 reserve), Phase 2
    cumulative ceiling ($2.75), v3 cumulative ceiling ($8.25), study ceiling ($0.75 promo only),
    and time bounds are verified. Never clears a persisted `stop_flag` or changes locked policy.

DO NOT DEPLOY OR EXECUTE WITHOUT FRESH EXPLICIT OWNER APPROVAL.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal

ROOT = Path(__file__).resolve().parents[1]
REMOTE = Path("/opt/lfm3")
REVISION = "f382538cba9c99c6706a608e91c567c7b530b751"
FINGERPRINT = "877972c76376710f377f06b5"
MODAL_BIN = Path("/Users/phillyg/.venvs/lfm3-modal/bin/modal")

# Historical Modal A10 rate ($0.000275/s + 2*$0.0000131/s + 16*$0.00000222/s = $0.00033672/s)
# Must be verified live before any paid/promo launch!
HISTORICAL_A10_RATE_USD_PER_SEC = 0.000275 + 2 * 0.0000131 + 16 * 0.00000222
PILOT_TIMEOUT_S = 450
SHARD_TIMEOUT_S = 720
PROPOSED_STUDY_CEILING_USD = 0.75

app = modal.App("lfm3-retrieval-v3-phase2c1-control")

# Intentionally matches cached base image layers from `scripts/modal_phase2c1.py`
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.15.0", "transformers==5.27.1")
    .run_commands(f"hf download LiquidAI/LFM3-1.7B --revision {REVISION} --local-dir /opt/LFM3-1.7B")
    .env({"HF_HUB_OFFLINE": "1"})
)

_LOCAL_FILES = [
    *(str(p.relative_to(ROOT)) for p in sorted((ROOT / "src/lfm3_lc").glob("*.py"))),
    "scripts/prepare_retrieval_v3_phase2b1.py",
    "scripts/run_retrieval_v3_phase2c1_control_pilot.py",
    "scripts/run_retrieval_v3_phase2c1_control_eval.py",
    "data/retrieval_v3/phase2b1/allocation_audit.json",
    "data/retrieval_v3/phase2b1/timing_64k/dataset_meta.json",
    "data/retrieval_v3/phase2b1/timing_64k/items_manifest.jsonl",
    "data/retrieval_v3/phase2b1/timing_64k/prompts.jsonl.gz",
    "data/retrieval_v3/phase2b1/dev_64k/dataset_meta.json",
    "data/retrieval_v3/phase2b1/dev_64k/items_manifest.jsonl",
    "data/retrieval_v3/phase2b1/dev_64k/prompts.jsonl.gz",
]
for _rel in _LOCAL_FILES:
    image = image.add_local_file(ROOT / _rel, str(REMOTE / _rel))


def _check_remote_ckpt() -> None:
    sys.path.insert(0, str(REMOTE / "src"))
    from lfm3_lc.provenance import checkpoint_manifest_hashes

    fp = checkpoint_manifest_hashes("/opt/LFM3-1.7B")["checkpoint_fingerprint"]
    if fp != FINGERPRINT:
        raise ValueError(f"Unexpected checkpoint fingerprint inside Modal A10 worker: {fp} != {FINGERPRINT}")


@app.function(
    image=image,
    gpu="A10",
    cpu=2,
    memory=16384,
    timeout=PILOT_TIMEOUT_S,
    max_containers=1,
    min_containers=0,
    scaledown_window=10,
    retries=0,
)
def run_phase2c1_control_pilot_worker(
    rate_usd_per_sec: float = HISTORICAL_A10_RATE_USD_PER_SEC,
    study_ceiling_usd: float = PROPOSED_STUDY_CEILING_USD,
) -> dict[str, Any]:
    _check_remote_ckpt()
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        out_file = Path(tmp) / "cuda_pilot_report.json"
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(REMOTE / "scripts/run_retrieval_v3_phase2c1_control_pilot.py"),
                "--data-root",
                str(REMOTE / "data/retrieval_v3/phase2b1"),
                "--model-dir",
                "/opt/LFM3-1.7B",
                "--out-file",
                str(out_file),
                "--device",
                "cuda",
                "--decode-steps",
                "128",
                "--prefill-chunk",
                "4096",
                "--rate-usd-per-sec",
                f"{rate_usd_per_sec:.10f}",
                "--study-ceiling-usd",
                f"{study_ceiling_usd:.4f}",
            ],
            check=True,
        )
        elapsed = time.monotonic() - t0
        return {
            "subprocess_seconds": round(elapsed, 2),
            "pilot_report_bytes": out_file.read_bytes(),
        }


@app.function(
    image=image,
    gpu="A10",
    cpu=2,
    memory=16384,
    timeout=SHARD_TIMEOUT_S,
    max_containers=1,
    min_containers=0,
    scaledown_window=10,
    retries=0,
)
def run_phase2c1_control_shard_worker(
    protocol_bytes: bytes,
    protocol_name: str,
    pilot_bytes: bytes,
    shard: str,
) -> dict[str, Any]:
    if shard not in ("shard_0", "shard_1"):
        raise ValueError(f"Unsupported control shard: {shard!r}")
    _check_remote_ckpt()
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        proto_p = Path(tmp) / protocol_name
        proto_p.write_bytes(protocol_bytes)
        pilot_p = Path(tmp) / "cuda_pilot_report.json"
        pilot_p.write_bytes(pilot_bytes)
        out_dir = Path(tmp) / shard
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(REMOTE / "scripts/run_retrieval_v3_phase2c1_control_eval.py"),
                "--data-root",
                str(REMOTE / "data/retrieval_v3/phase2b1"),
                "--model-dir",
                "/opt/LFM3-1.7B",
                "--protocol",
                str(proto_p),
                "--pilot-report",
                str(pilot_p),
                "--out-dir",
                str(out_dir),
                "--device",
                "cuda",
                "--dtype",
                "bfloat16",
                "--attn-impl",
                "sdpa",
                "--max-new-tokens",
                "4096",
                "--prefill-chunk",
                "4096",
                "--shard",
                shard,
            ],
            check=True,
        )
        elapsed = time.monotonic() - t0
        return {
            "subprocess_seconds": round(elapsed, 2),
            "artifacts": {
                "run_manifest.json": (out_dir / "run_manifest.json").read_bytes(),
                "shard_summary.json": (out_dir / "shard_summary.json").read_bytes(),
                "raw/responses.jsonl": (out_dir / "raw/responses.jsonl").read_bytes(),
                "raw/candidate_scores.jsonl": (out_dir / "raw/candidate_scores.jsonl").read_bytes(),
            },
        }


def _v3_ledger_path() -> Path:
    return ROOT / "results/retrieval_v3/ledger.json"


def _query_live_modal_billing() -> dict[str, Any]:
    proc = subprocess.run(
        [str(MODAL_BIN), "billing", "report", "--for", "this month", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    items = json.loads(proc.stdout)
    monthly = round(sum(float(x["cost"]) for x in items), 4)
    if not items or not math.isfinite(monthly) or monthly < 0:
        raise ValueError("No usable posted billing report")
    apps: dict[str, float] = {}
    for x in items:
        k = f"{x['description']}_{x['object_id']}_{x['interval_start'][:10]}"
        apps[k] = round(apps.get(k, 0.0) + float(x["cost"]), 6)
    return {
        "monthly_total_billed_usd": monthly,
        "apps": apps,
    }


def _write_artifacts(dest_dir: Path, artifacts: dict[str, bytes]) -> None:
    for rel, raw_b in artifacts.items():
        target = dest_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as output:
            output.write(raw_b)


def _export_cumulative_receipts(journal: dict[str, Any], out_path: Path) -> list[dict[str, Any]]:
    """Build cumulative per-job billing receipts from the persistent journal (never dropping earlier jobs)."""
    receipts = [
        {
            "job_id": e.get("job_id"),
            "job_name": e.get("job_name"),
            "artifact_sha256": e.get("artifact_sha256"),
            "status": e.get("status"),
            "started_at_utc": e.get("started_at_utc"),
            "completed_at_utc": e.get("completed_at_utc"),
            "timeout_seconds": e.get("timeout_seconds"),
            "wall_seconds": e.get("wall_seconds"),
            "subprocess_seconds": e.get("subprocess_seconds"),
            "est_wall_usd": e.get("est_wall_usd"),
            "projected_est_usd": e.get("projected_est_usd"),
            "dest_dir": e.get("dest_dir"),
        }
        for e in journal.get("entries", [])
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(receipts, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out_path)
    return receipts


@app.local_entrypoint()
def main(
    mode: str = "dry-run",
    run_id: str = "phase2c1_control_v1",
    protocol: str = "protocols/retrieval_v3_phase2c1_control.md",
    out_dir: str = "results/retrieval_v3/phase2c1_control/eval_modal_a10",
    pilot_file: str = "results/retrieval_v3/phase2c1_control/pilot/cuda_pilot_report.json",
    journal_file: str = "results/retrieval_v3/phase2c1_control/budget_journal.json",
    verified_rate_usd_per_sec: float = HISTORICAL_A10_RATE_USD_PER_SEC,
    pricing_verified: bool = False,
    pending_charges_usd: float = -1.0,
    pending_verified: bool = False,
    verified_remaining_promo_usd: float = -1.0,
    study_ceiling_usd: float = PROPOSED_STUDY_CEILING_USD,
):
    sys.path.insert(0, str(ROOT / "src"))
    from lfm3_lc.phase2c1_control import (
        CONTROL_ARMS,
        verify_control_draft,
        check_control_pilot_receipt,
        verify_control_shard,
        BudgetStopActiveError,
        build_locked_control_budget_policy,
        compute_phase2c1_control_forecast,
        evaluate_and_record_control_budget_gate,
        finalize_control_job,
        init_or_load_control_journal,
        record_control_billing_baseline,
        record_control_billing_sync,
        record_control_job_start,
    )
    from lfm3_lc.provenance import sha256_file
    from lfm3_lc.v3_budget import (
        compute_v3_spend_summary,
        finalize_v3_job,
        load_v3_ledger,
        reconcile_v3_billing,
        record_v3_job_start,
    )

    if mode not in ("dry-run", "pilot", "eval"):
        raise ValueError(f"Unsupported mode: {mode!r}; expected dry-run, pilot, or eval")

    policy = build_locked_control_budget_policy(
        rate_usd_per_sec=verified_rate_usd_per_sec,
        study_ceiling_usd=study_ceiling_usd,
        pilot_timeout_seconds=PILOT_TIMEOUT_S,
        shard_timeout_seconds=SHARD_TIMEOUT_S,
    )

    if mode == "dry-run":
        v3_ledger = load_v3_ledger(_v3_ledger_path())
        v3_sum = compute_v3_spend_summary(v3_ledger)
        plan_all = compute_phase2c1_control_forecast(
            policy=policy,
            remaining_cells_by_arm={"baseline_unhooked": 8, "mask_prose_keep_two": 8},
            n_remaining_jobs=3,
            next_job_name="pilot",
            next_job_cells_by_arm={"baseline_unhooked": 0, "mask_prose_keep_two": 0},
            next_job_timeout_seconds=PILOT_TIMEOUT_S,
            include_pilot=True,
        )
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "cloud_spend_usd": 0.0,
                    "app_name": "lfm3-retrieval-v3-phase2c1-control",
                    "gpu": "A10",
                    "locked_policy": policy,
                    "historical_v3_snapshot": {
                        "phase2_spent_usd": v3_sum["by_phase_usd"].get("phase2", 0.0),
                        "overall_v3_spent_usd": v3_sum["total_usd"],
                        "last_snapshot_promo_rem_usd": v3_ledger.get("verified_remaining_promo_usd"),
                        "note": "Historical snapshot only; live pricing, pending charges, and promo balance must be verified before launch.",
                    },
                    "planning_forecast_all_3_jobs": plan_all,
                },
                indent=2,
            ),
            flush=True,
        )
        return

    # Fail closed if pricing or pending charges were not explicitly verified before live launch
    if not pricing_verified or verified_rate_usd_per_sec <= 0:
        raise RuntimeError(
            "Declining to start: live Modal A10 pricing must be verified (--pricing-verified --verified-rate-usd-per-sec ...)."
        )
    if not math.isfinite(verified_remaining_promo_usd) or verified_remaining_promo_usd < 0:
        raise RuntimeError("Provide independently verified remaining promotional credit via --verified-remaining-promo-usd")
    if not pending_verified or not math.isfinite(pending_charges_usd) or pending_charges_usd < 0:
        raise RuntimeError(
            "Declining to start: pending Modal charges must be verified (--pending-verified --pending-charges-usd ...)."
        )

    out_p = Path(out_dir) if Path(out_dir).is_absolute() else (ROOT / out_dir)
    pilot_p = Path(pilot_file) if Path(pilot_file).is_absolute() else (ROOT / pilot_file)
    proto_p = Path(protocol) if Path(protocol).is_absolute() else (ROOT / protocol)
    journal_p = Path(journal_file) if Path(journal_file).is_absolute() else (ROOT / journal_file)
    receipts_p = out_p / "per_job_billing_receipts.json"

    draft = verify_control_draft(ROOT)
    if mode == "eval" and not journal_p.is_file():
        raise RuntimeError("Scoring requires the original pilot journal")
    # Load or initialize persistent cumulative journal (verifies locked policy SHA256; never clears stop_flag)
    journal = init_or_load_control_journal(journal_p, run_id=run_id, policy=policy)
    if journal.get("stop_flag"):
        raise BudgetStopActiveError(
            f"Persistent stop_flag is active in {journal_p}; restart requires a separate dated decision and new run ID."
        )

    # Sync live billing & preserve immutable dated billing baseline on first live check
    if any(e["status"] != "completed" for e in journal["entries"]):
        raise BudgetStopActiveError("Failed or unresolved previous attempt. Stop for review.")
    if mode == "pilot" and (journal["entries"] or journal["gate_checks"]):
        raise BudgetStopActiveError("Pilot already attempted. Stop for review.")
    live = _query_live_modal_billing()
    live["verified_remaining_promo_usd"] = verified_remaining_promo_usd

    def billing_after_job():
        posted = _query_live_modal_billing()
        delta = posted["monthly_total_billed_usd"] - live["monthly_total_billed_usd"]
        if delta < 0:
            raise RuntimeError("Billing period or charges changed. Reconcile before continuing.")
        posted["verified_remaining_promo_usd"] = round(max(0.0, verified_remaining_promo_usd - delta), 4)
        return posted

    v3_ledger = reconcile_v3_billing(
        _v3_ledger_path(),
        stage=f"phase2c1_control_{mode}_precheck",
        monthly_total_billed_usd=live["monthly_total_billed_usd"],
        verified_remaining_promo_usd=live["verified_remaining_promo_usd"],
        pending_charges_usd=pending_charges_usd,
        apps=live["apps"],
    )
    if journal.get("billing_baseline") is None:
        v3_sum = compute_v3_spend_summary(v3_ledger)
        today = datetime.now(timezone.utc).strftime("%Y%m%d")
        baseline_p = journal_p.parent / f"billing_baseline_{today}.json"
        journal = record_control_billing_baseline(
            journal_p,
            baseline_out_path=baseline_p,
            monthly_total_billed_usd=live["monthly_total_billed_usd"],
            verified_remaining_promo_usd=live["verified_remaining_promo_usd"],
            pending_charges_usd=pending_charges_usd,
            phase2_prior_usd=float(v3_sum["by_phase_usd"].get("phase2", 0.0)),
            overall_v3_prior_usd=float(v3_sum["total_usd"]),
            pricing_verified=pricing_verified,
            pending_verified=pending_verified,
            rate_usd_per_sec=verified_rate_usd_per_sec,
            apps=live["apps"],
        )
    else:
        journal = record_control_billing_sync(
            journal_p,
            stage=f"phase2c1_control_{mode}_precheck",
            monthly_total_billed_usd=live["monthly_total_billed_usd"],
            verified_remaining_promo_usd=live["verified_remaining_promo_usd"],
            pending_charges_usd=pending_charges_usd,
            apps=live["apps"],
        )

    if mode == "pilot":
        if pilot_p.exists():
            raise FileExistsError(f"Refusing to overwrite existing pilot report: {pilot_p}")
        gate = evaluate_and_record_control_budget_gate(
            journal_p,
            expected_policy=policy,
            next_job_name="pilot",
            next_job_timeout_seconds=PILOT_TIMEOUT_S,
            next_job_cells_by_arm={"baseline_unhooked": 0, "mask_prose_keep_two": 0},
            remaining_cells_by_arm={"baseline_unhooked": 8, "mask_prose_keep_two": 8},
            n_remaining_jobs=3,
            include_pilot=True,
            pricing_verified=pricing_verified,
            pending_verified=pending_verified,
        )
        if not gate["allowed"]:
            print(f"[modal_phase2c1_control] HARD BUDGET STOP before pilot: {gate['refusal_reasons']}", flush=True)
            raise SystemExit(2)

        exp_usd = gate["forecast"]["next_job_timeout_exposure_usd"]
        c_jid, _ = record_control_job_start(
            journal_p,
            expected_policy=policy,
            job_name="pilot",
            timeout_seconds=PILOT_TIMEOUT_S,
            timeout_exposure_usd=exp_usd,
            n_cells=2,
        )
        v3_jid, _ = record_v3_job_start(
            _v3_ledger_path(),
            phase="phase2",
            stage="phase2c1_control_pilot_a10",
            shard_id="timing_64k",
            timeout_seconds=PILOT_TIMEOUT_S,
            full_timeout_cost_usd=exp_usd,
            n_requests=4,
        )
        t0 = time.monotonic()
        try:
            res = run_phase2c1_control_pilot_worker.remote(
                rate_usd_per_sec=verified_rate_usd_per_sec,
                study_ceiling_usd=study_ceiling_usd,
            )
            pilot_p.parent.mkdir(parents=True, exist_ok=True)
            with pilot_p.open("xb") as output:
                output.write(res["pilot_report_bytes"])
            passed, reasons, _ = check_control_pilot_receipt(pilot_p, None)
            if not passed:
                raise ValueError(f"Pilot evidence failed: {reasons}")
            wall_s = time.monotonic() - t0
            est_usd = wall_s * verified_rate_usd_per_sec
            journal = finalize_control_job(
                journal_p,
                job_id=c_jid,
                status="completed",
                wall_seconds=wall_s,
                est_wall_usd=est_usd,
                subprocess_seconds=res["subprocess_seconds"],
                artifact_sha256=sha256_file(pilot_p),
                dest_dir=str(pilot_p.parent),
            )
            finalize_v3_job(
                _v3_ledger_path(),
                job_id=v3_jid,
                status="completed",
                wall_seconds=wall_s,
                est_wall_usd=est_usd,
                dest_dir=str(pilot_p.parent),
            )
            live_after = billing_after_job()
            journal = record_control_billing_sync(
                journal_p,
                stage="phase2c1_control_pilot_post",
                monthly_total_billed_usd=live_after["monthly_total_billed_usd"],
                verified_remaining_promo_usd=live_after["verified_remaining_promo_usd"],
                pending_charges_usd=pending_charges_usd,
                apps=live_after["apps"],
            )
            reconcile_v3_billing(
                _v3_ledger_path(),
                stage="phase2c1_control_pilot_a10",
                monthly_total_billed_usd=live_after["monthly_total_billed_usd"],
                verified_remaining_promo_usd=live_after["verified_remaining_promo_usd"],
                pending_charges_usd=pending_charges_usd,
                apps=live_after["apps"],
            )
            _export_cumulative_receipts(journal, receipts_p)
            print(
                json.dumps(
                    {
                        "pilot_completed": True,
                        "pilot_file": str(pilot_p),
                        "pilot_sha256": sha256_file(pilot_p),
                        "wall_seconds": round(wall_s, 2),
                        "est_wall_usd": round(est_usd, 4),
                        "promo_rem_usd": live_after["verified_remaining_promo_usd"],
                    },
                    indent=2,
                ),
                flush=True,
            )
        except BaseException as exc:
            # Never relabel successful compute if a subsequent billing or export step fails.
            saved = json.loads(journal_p.read_text())
            if any(e["job_id"] == c_jid and e["status"] != "in_progress" for e in saved["entries"]):
                _export_cumulative_receipts(saved, receipts_p)
                raise
            wall_s = time.monotonic() - t0
            st_lbl = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            journal = finalize_control_job(
                journal_p,
                job_id=c_jid,
                status=st_lbl,
                wall_seconds=wall_s,
                est_wall_usd=wall_s * verified_rate_usd_per_sec,
                dest_dir=str(pilot_p.parent),
                error=f"{type(exc).__name__}: {exc}",
            )
            finalize_v3_job(
                _v3_ledger_path(),
                job_id=v3_jid,
                status=st_lbl,
                wall_seconds=wall_s,
                est_wall_usd=wall_s * verified_rate_usd_per_sec,
                dest_dir=str(pilot_p.parent),
                error=f"{type(exc).__name__}: {exc}",
            )
            _export_cumulative_receipts(journal, receipts_p)
            raise
        return

    # --- MODE == "eval": Requires frozen non-DRAFT protocol + passing pilot report ---
    if not proto_p.is_file():
        raise FileNotFoundError(f"Frozen protocol required before scored eval: {proto_p}")
    if "DRAFT" in proto_p.name.upper():
        raise ValueError(f"Refusing scored Modal eval against DRAFT protocol: {proto_p}")
    if not pilot_p.is_file():
        raise FileNotFoundError(f"Passing pilot report required before scored eval: {pilot_p}")
    if (out_p / "summary.json").exists():
        raise FileExistsError(f"Refusing to overwrite completed assembled run: {out_p / 'summary.json'}")

    if not journal["entries"] or journal["entries"][0]["job_name"] != "pilot":
        raise RuntimeError("Journal is missing the pilot")
    pilot_hash = journal["entries"][0].get("artifact_sha256")
    passed, reasons, _ = check_control_pilot_receipt(pilot_p, pilot_hash)
    if not passed or not pilot_hash:
        raise RuntimeError(f"Invalid pilot receipt: {reasons}")
    frozen = proto_p.read_text()
    if (f"Pilot SHA256 {pilot_hash}" not in frozen.splitlines() or "DRAFT" in frozen
            or frozen.partition("## 1. Question")[2] != draft.read_text().partition("## 1. Question")[2]):
        raise ValueError("Freeze the reviewed draft body unchanged and bind the passing pilot in the header")
    pilot_doc = json.loads(pilot_p.read_text(encoding="utf-8"))
    if not (pilot_doc.get("checks") or {}).get("all_passed"):
        raise RuntimeError("Pilot report did not pass all checks; refusing scored eval")
    pilot_speeds = dict(pilot_doc["measured_speeds_by_arm"])
    proto_bytes = proto_p.read_bytes()
    pilot_bytes = pilot_p.read_bytes()

    shards_root = out_p / "shards"
    shard_names = ("shard_0", "shard_1")
    obs_tokens_by_arm: dict[str, list[int]] = {arm: [] for arm in CONTROL_ARMS}

    for idx, sh_name in enumerate(shard_names):
        sh_dir = shards_root / sh_name
        if (sh_dir / "shard_summary.json").is_file():
            ss = verify_control_shard(sh_dir, sh_name, sha256_file(proto_p), pilot_hash)
            if not any(e["job_name"] == sh_name and e.get("artifact_sha256") == sha256_file(sh_dir / "shard_summary.json")
                       and e.get("observed_output_tokens_by_arm") == ss["observed_output_tokens_by_arm"] for e in journal["entries"]):
                raise RuntimeError(f"Prior {sh_name} missing or changed since billing receipt")
            for arm in CONTROL_ARMS:
                obs_tokens_by_arm[arm].extend(int(x) for x in (ss.get("observed_output_tokens_by_arm") or {}).get(arm, []))
            print(f"[modal_phase2c1_control] {sh_name} already present; reusing verified shard.", flush=True)
            continue

        if sh_dir.exists() or [e["job_name"] for e in journal["entries"]] != ["pilot", *shard_names[:idx]]:
            raise RuntimeError("Partial or inconsistent attempt. Stop for review.")
        rem_shards = len(shard_names) - idx
        obs_means: dict[str, float | None] = {
            arm: (sum(obs_tokens_by_arm[arm]) / len(obs_tokens_by_arm[arm])) if obs_tokens_by_arm[arm] else None
            for arm in CONTROL_ARMS
        }
        gate = evaluate_and_record_control_budget_gate(
            journal_p,
            expected_policy=policy,
            next_job_name=sh_name,
            next_job_timeout_seconds=SHARD_TIMEOUT_S,
            next_job_cells_by_arm={"baseline_unhooked": 4, "mask_prose_keep_two": 4},
            remaining_cells_by_arm={"baseline_unhooked": 4 * rem_shards, "mask_prose_keep_two": 4 * rem_shards},
            n_remaining_jobs=rem_shards,
            include_pilot=False,
            speeds_by_arm=pilot_speeds,
            observed_mean_tokens_by_arm=obs_means,
            pricing_verified=pricing_verified,
            pending_verified=pending_verified,
        )
        if not gate["allowed"]:
            journal = json.loads(journal_p.read_text(encoding="utf-8"))
            _export_cumulative_receipts(journal, receipts_p)
            print(f"[modal_phase2c1_control] HARD BUDGET STOP before {sh_name}: {gate['refusal_reasons']}", flush=True)
            raise SystemExit(2)

        exp_usd = gate["forecast"]["next_job_timeout_exposure_usd"]
        c_jid, _ = record_control_job_start(
            journal_p,
            expected_policy=policy,
            job_name=sh_name,
            timeout_seconds=SHARD_TIMEOUT_S,
            timeout_exposure_usd=exp_usd,
            n_cells=8,
        )
        v3_jid, _ = record_v3_job_start(
            _v3_ledger_path(),
            phase="phase2",
            stage="phase2c1_control_eval_a10",
            shard_id=sh_name,
            timeout_seconds=SHARD_TIMEOUT_S,
            full_timeout_cost_usd=exp_usd,
            n_requests=8,
        )
        t0 = time.monotonic()
        try:
            res = run_phase2c1_control_shard_worker.remote(proto_bytes, proto_p.name, pilot_bytes, sh_name)
            _write_artifacts(sh_dir, res["artifacts"])
            wall_s = time.monotonic() - t0
            est_usd = wall_s * verified_rate_usd_per_sec
            ss = verify_control_shard(sh_dir, sh_name, sha256_file(proto_p), pilot_hash)
            sh_obs = {
                arm: [int(x) for x in (ss.get("observed_output_tokens_by_arm") or {}).get(arm, [])]
                for arm in CONTROL_ARMS
            }
            for arm in CONTROL_ARMS:
                obs_tokens_by_arm[arm].extend(sh_obs[arm])
            journal = finalize_control_job(
                journal_p,
                job_id=c_jid,
                status="completed",
                wall_seconds=wall_s,
                est_wall_usd=est_usd,
                subprocess_seconds=res["subprocess_seconds"],
                dest_dir=str(sh_dir),
                observed_output_tokens_by_arm=sh_obs,
                artifact_sha256=sha256_file(sh_dir / "shard_summary.json"),
            )
            finalize_v3_job(
                _v3_ledger_path(),
                job_id=v3_jid,
                status="completed",
                wall_seconds=wall_s,
                est_wall_usd=est_usd,
                dest_dir=str(sh_dir),
            )
            live_after = billing_after_job()
            journal = record_control_billing_sync(
                journal_p,
                stage=f"phase2c1_control_{sh_name}_post",
                monthly_total_billed_usd=live_after["monthly_total_billed_usd"],
                verified_remaining_promo_usd=live_after["verified_remaining_promo_usd"],
                pending_charges_usd=pending_charges_usd,
                apps=live_after["apps"],
            )
            reconcile_v3_billing(
                _v3_ledger_path(),
                stage=f"phase2c1_control_{sh_name}",
                monthly_total_billed_usd=live_after["monthly_total_billed_usd"],
                verified_remaining_promo_usd=live_after["verified_remaining_promo_usd"],
                pending_charges_usd=pending_charges_usd,
                apps=live_after["apps"],
            )
            _export_cumulative_receipts(journal, receipts_p)
            print(
                f"  [{sh_name}] DONE wall={wall_s:.1f}s est=${est_usd:.4f} "
                f"out_toks={ss.get('total_output_tokens')} promo_rem=${live_after['verified_remaining_promo_usd']:.4f}",
                flush=True,
            )
        except BaseException as exc:
            # Never relabel successful compute if a subsequent billing or export step fails.
            saved = json.loads(journal_p.read_text())
            if any(e["job_id"] == c_jid and e["status"] != "in_progress" for e in saved["entries"]):
                _export_cumulative_receipts(saved, receipts_p)
                raise
            wall_s = time.monotonic() - t0
            st_lbl = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            journal = finalize_control_job(
                journal_p,
                job_id=c_jid,
                status=st_lbl,
                wall_seconds=wall_s,
                est_wall_usd=wall_s * verified_rate_usd_per_sec,
                dest_dir=str(sh_dir),
                error=f"{type(exc).__name__}: {exc}",
            )
            finalize_v3_job(
                _v3_ledger_path(),
                job_id=v3_jid,
                status=st_lbl,
                wall_seconds=wall_s,
                est_wall_usd=wall_s * verified_rate_usd_per_sec,
                dest_dir=str(sh_dir),
                error=f"{type(exc).__name__}: {exc}",
            )
            _export_cumulative_receipts(journal, receipts_p)
            raise

    # Assemble & verify all 16 cells via local .venv Python
    journal = json.loads(journal_p.read_text(encoding="utf-8"))
    _export_cumulative_receipts(journal, receipts_p)
    subprocess.run(
        [
            str(ROOT / ".venv/bin/python"),
            str(ROOT / "scripts/run_retrieval_v3_phase2c1_control_eval.py"),
            "--assemble-shards",
            "--shards-root",
            str(shards_root),
            "--protocol",
            str(proto_p),
            "--pilot-report",
            str(pilot_p),
            "--out-dir",
            str(out_p),
            "--device",
            "cuda",
            "--billing-receipts-json",
            str(receipts_p),
        ],
        check=True,
    )
