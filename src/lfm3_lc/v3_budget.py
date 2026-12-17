"""
Retrieval v3 persistent Modal promotional-credit ledger & strict pre-job gates
(todo_retrieval_followup.md lines 24–26).

Reuses `MODAL_L4_USD_PER_SEC` and `PROMO_SAFETY_RESERVE_USD` from `src/lfm3_lc/modal_budget.py`,
storing all v3 activity in a separate `results/retrieval_v3/ledger.json` without touching v2.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lfm3_lc.modal_budget import (
    MODAL_L4_USD_PER_SEC,
    PROMO_SAFETY_RESERVE_USD,
    compute_entry_cost_usd,
)

# Modal A10 (24 GB, 600 GB/s) + 2 CPU + 16 GiB RAM ($1.212192/hr)
MODAL_A10_USD_PER_SEC = 0.000275 + 2 * 0.0000131 + 16 * 0.00000222

MAX_V3_JOB_TIMEOUT_SECONDS = 1800
OVERALL_V3_CEILING_USD = 8.25
PHASE_CEILINGS_USD = {
    "phase1": 1.75,
    "phase2": 2.75,
    "phase3": 3.75,
}
DEFAULT_V3_LEDGER_PATH = Path("results/retrieval_v3/ledger.json")


def load_v3_ledger(ledger_path: Path) -> dict[str, Any]:
    if ledger_path.exists():
        return json.loads(ledger_path.read_text(encoding="utf-8"))
    return {
        "schema_version": "retrieval_v3_ledger_v1",
        "policy": {
            "planned_cash_spend_usd": 0.0,
            "overall_v3_ceiling_usd": OVERALL_V3_CEILING_USD,
            "phase_ceilings_usd": dict(PHASE_CEILINGS_USD),
            "promo_safety_reserve_usd": PROMO_SAFETY_RESERVE_USD,
            "max_job_timeout_seconds": MAX_V3_JOB_TIMEOUT_SECONDS,
            "rate_usd_per_sec": round(MODAL_L4_USD_PER_SEC, 8),
            "rate_usd_per_hr": round(MODAL_L4_USD_PER_SEC * 3600.0, 6),
        },
        "verified_remaining_promo_usd": None,
        "pending_charges_usd": 0.0,
        "billing_reconciliations": [],
        "entries": [],
        "spend_by_phase_usd": {},
        "cumulative_v3_estimated_usd": 0.0,
    }


def compute_v3_spend_summary(ledger: dict[str, Any]) -> dict[str, Any]:
    by_phase: dict[str, float] = {}
    completed = 0.0
    failed_or_int = 0.0
    in_prog = 0.0
    counts = {"completed": 0, "failed": 0, "interrupted": 0, "in_progress": 0}
    for e in ledger.get("entries", []):
        st = str(e.get("status", "completed"))
        c = compute_entry_cost_usd(e)
        ph = str(e.get("phase", "unknown"))
        by_phase[ph] = round(by_phase.get(ph, 0.0) + c, 4)
        if st == "in_progress":
            in_prog += c
            counts["in_progress"] += 1
        elif st in ("failed", "interrupted"):
            failed_or_int += c
            counts[st] += 1
        else:
            completed += c
            counts["completed"] += 1
    total = round(completed + failed_or_int + in_prog, 4)
    return {
        "total_usd": total,
        "completed_usd": round(completed, 4),
        "failed_or_interrupted_usd": round(failed_or_int, 4),
        "in_progress_reserved_usd": round(in_prog, 4),
        "by_phase_usd": by_phase,
        "counts": counts,
    }


def save_v3_ledger(ledger_path: Path, ledger: dict[str, Any]) -> None:
    summ = compute_v3_spend_summary(ledger)
    ledger["cumulative_v3_estimated_usd"] = summ["total_usd"]
    ledger["spend_by_phase_usd"] = summ["by_phase_usd"]
    ledger["spend_breakdown_usd"] = summ
    ledger["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ledger_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    tmp.replace(ledger_path)


def reconcile_v3_billing(
    ledger_path: Path,
    *,
    stage: str,
    monthly_total_billed_usd: float,
    verified_remaining_promo_usd: float,
    pending_charges_usd: float = 0.0,
    credit_expiry_note: str = "Starter monthly promotional credits",
    apps: dict[str, float] | None = None,
) -> dict[str, Any]:
    ledger = load_v3_ledger(ledger_path)
    summ = compute_v3_spend_summary(ledger)
    ledger["verified_remaining_promo_usd"] = round(float(verified_remaining_promo_usd), 4)
    ledger["pending_charges_usd"] = round(max(0.0, float(pending_charges_usd)), 4)
    ledger.setdefault("billing_reconciliations", []).append(
        {
            "synced_at_utc": datetime.now(timezone.utc).isoformat(),
            "stage": stage,
            "monthly_total_billed_usd": round(float(monthly_total_billed_usd), 4),
            "v3_ledger_est_at_sync_usd": summ["total_usd"],
            "verified_remaining_promo_usd": round(float(verified_remaining_promo_usd), 4),
            "pending_charges_usd": round(max(0.0, float(pending_charges_usd)), 4),
            "credit_expiry_note": credit_expiry_note,
            "apps": dict(apps or {}),
        }
    )
    save_v3_ledger(ledger_path, ledger)
    return ledger


def _resolve_latest_v3_promo_balance(ledger: dict[str, Any]) -> dict[str, Any]:
    recs = ledger.get("billing_reconciliations") or []
    if recs and recs[-1].get("verified_remaining_promo_usd") is not None:
        latest = recs[-1]
        return {
            "verified_remaining_promo_usd": float(latest["verified_remaining_promo_usd"]),
            "v3_spend_at_sync_usd": float(latest.get("v3_ledger_est_at_sync_usd", 0.0)),
            "pending_charges_usd": float(latest.get("pending_charges_usd", 0.0)),
            "source": f"billing_reconciliations[{len(recs) - 1}] ({latest.get('stage', 'unknown')})",
        }
    if ledger.get("verified_remaining_promo_usd") is not None:
        return {
            "verified_remaining_promo_usd": float(ledger["verified_remaining_promo_usd"]),
            "v3_spend_at_sync_usd": 0.0,
            "pending_charges_usd": float(ledger.get("pending_charges_usd", 0.0)),
            "source": "ledger.verified_remaining_promo_usd",
        }
    raise ValueError(
        "No verified Modal promotional balance recorded in retrieval_v3 ledger. "
        "Reconcile live `modal billing report` first."
    )


def check_v3_modal_job_gate(
    ledger_path: Path,
    *,
    phase: str,
    timeout_seconds: int,
    projected_remaining_phase_raw_usd: float,
    overhead_usd: float = 0.02,
    contingency: float = 0.25,
    rate_usd_per_sec: float = MODAL_L4_USD_PER_SEC,
    verified_remaining_promo_usd: float | None = None,
    pending_charges_usd: float | None = None,
) -> dict[str, Any]:
    """
    Enforce all Retrieval v3 pre-job financial & operational gates:
      1. timeout_seconds in (0, 1800]
      2. full_timeout_cost + overhead fits remaining phase ceiling, remaining $8.25 overall,
         and verified remaining free credits after pending charges and $4 reserve.
      3. projected_remaining_phase_raw_usd * (1 + 0.25) fits remaining phase ceiling,
         remaining $8.25 overall, and verified remaining free credits after $4 reserve.
    """
    if phase not in PHASE_CEILINGS_USD:
        raise ValueError(f"Unknown v3 phase: {phase!r}")
    ledger = load_v3_ledger(ledger_path)
    summ = compute_v3_spend_summary(ledger)
    overall_spent = summ["total_usd"]
    phase_spent = summ["by_phase_usd"].get(phase, 0.0)
    phase_ceiling = PHASE_CEILINGS_USD[phase]

    if verified_remaining_promo_usd is not None:
        rem_promo = float(verified_remaining_promo_usd)
        spend_at_sync = 0.0
        pend = float(pending_charges_usd or 0.0)
        bal_src = "explicit_arg"
    else:
        bal = _resolve_latest_v3_promo_balance(ledger)
        rem_promo = bal["verified_remaining_promo_usd"]
        spend_at_sync = bal["v3_spend_at_sync_usd"]
        pend = float(pending_charges_usd) if pending_charges_usd is not None else bal["pending_charges_usd"]
        bal_src = bal["source"]

    unreconciled = max(0.0, overall_spent - spend_at_sync)
    rem_phase = max(0.0, phase_ceiling - phase_spent)
    rem_overall = max(0.0, OVERALL_V3_CEILING_USD - overall_spent)
    rem_promo_spendable = max(0.0, rem_promo - pend - unreconciled - PROMO_SAFETY_RESERVE_USD)
    binding_remaining = min(rem_phase, rem_overall, rem_promo_spendable)

    full_timeout_cost = float(timeout_seconds) * float(rate_usd_per_sec) + float(overhead_usd)
    proj_phase_with_cont = max(0.0, float(projected_remaining_phase_raw_usd)) * (1.0 + float(contingency))

    reasons: list[str] = []
    if timeout_seconds <= 0 or timeout_seconds > MAX_V3_JOB_TIMEOUT_SECONDS:
        reasons.append(f"timeout_seconds={timeout_seconds} outside (0, {MAX_V3_JOB_TIMEOUT_SECONDS}]")
    if full_timeout_cost > rem_phase:
        reasons.append(f"full_timeout_cost=${full_timeout_cost:.4f} > remaining_{phase}=${rem_phase:.4f}")
    if full_timeout_cost > rem_overall:
        reasons.append(f"full_timeout_cost=${full_timeout_cost:.4f} > remaining_overall_v3=${rem_overall:.4f}")
    if full_timeout_cost > rem_promo_spendable:
        reasons.append(f"full_timeout_cost=${full_timeout_cost:.4f} > remaining_promo_after_reserve=${rem_promo_spendable:.4f}")
    if proj_phase_with_cont > binding_remaining:
        reasons.append(
            f"projected_remaining_phase_with_25pct=${proj_phase_with_cont:.4f} > binding_remaining=${binding_remaining:.4f}"
        )

    return {
        "allowed": len(reasons) == 0,
        "phase": phase,
        "timeout_seconds": int(timeout_seconds),
        "full_timeout_cost_plus_overhead_usd": round(full_timeout_cost, 4),
        "projected_remaining_phase_with_contingency_usd": round(proj_phase_with_cont, 4),
        "phase_spent_usd": round(phase_spent, 4),
        "phase_ceiling_usd": round(phase_ceiling, 4),
        "remaining_phase_usd": round(rem_phase, 4),
        "overall_v3_spent_usd": round(overall_spent, 4),
        "remaining_overall_v3_usd": round(rem_overall, 4),
        "verified_remaining_promo_usd": round(rem_promo, 4),
        "pending_charges_usd": round(pend, 4),
        "unreconciled_since_sync_usd": round(unreconciled, 4),
        "remaining_promo_after_reserve_usd": round(rem_promo_spendable, 4),
        "binding_remaining_usd": round(binding_remaining, 4),
        "balance_source": bal_src,
        "refusal_reasons": reasons,
    }


def record_v3_job_start(
    ledger_path: Path,
    *,
    phase: str,
    stage: str,
    shard_id: str,
    timeout_seconds: int,
    full_timeout_cost_usd: float,
    n_requests: int,
    job_id: str | None = None,
) -> tuple[str, dict[str, Any]]:
    jid = job_id or f"{phase}_{stage}_{shard_id}_{uuid.uuid4().hex[:8]}"
    entry = {
        "job_id": jid,
        "phase": phase,
        "stage": stage,
        "shard_id": shard_id,
        "status": "in_progress",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "timeout_seconds": int(timeout_seconds),
        "n_requests": int(n_requests),
        "projected_est_usd": round(max(0.0, float(full_timeout_cost_usd)), 4),
        "est_wall_usd": round(max(0.0, float(full_timeout_cost_usd)), 4),
    }
    ledger = load_v3_ledger(ledger_path)
    ledger.setdefault("entries", []).append(entry)
    save_v3_ledger(ledger_path, ledger)
    return jid, ledger


def finalize_v3_job(
    ledger_path: Path,
    *,
    job_id: str,
    status: str,
    wall_seconds: float,
    est_wall_usd: float,
    dest_dir: str | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    if status not in ("completed", "failed", "interrupted"):
        raise ValueError(f"Invalid final status: {status}")
    ledger = load_v3_ledger(ledger_path)
    entries = ledger.setdefault("entries", [])
    target = None
    for e in reversed(entries):
        if e.get("job_id") == job_id:
            target = e
            break
    if target is None:
        target = {"job_id": job_id}
        entries.append(target)
    target["status"] = status
    target["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    target["wall_seconds"] = round(max(0.0, float(wall_seconds)), 2)
    target["est_wall_usd"] = round(max(0.0, float(est_wall_usd)), 4)
    if dest_dir is not None:
        target["dest_dir"] = dest_dir
    if error is not None:
        target["error"] = str(error)
    save_v3_ledger(ledger_path, ledger)
    return ledger
