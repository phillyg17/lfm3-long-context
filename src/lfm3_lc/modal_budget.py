"""
Persistent cumulative Modal promotional-credit ledger and pre-launch projected-cost gate
(todo_compute_plan.md lines 14–20).

Pure standard library (zero modal/torch imports) so unit tests verify restart persistence,
latest verified promotional balance resolution, failed/interrupted/orphaned job accounting,
and budget refusal directly.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Modal L4 + 2 CPU + 16 GiB RAM ($0.963792/hr)
MODAL_L4_USD_PER_SEC = 0.000206 + 2 * 0.0000131 + 16 * 0.00000222
MAX_ADDITIONAL_CREDITS_USD = 20.0
PROMO_SAFETY_RESERVE_USD = 4.0
MODAL_JOB_TIMEOUT_SECONDS = 1800

# Conservative default per-request seconds by cap when no empirical entries exist for that cap yet
DEFAULT_SEC_PER_REQ_BY_CAP = {
    512: 42.0,
    2048: 80.0,
    4096: 120.0,
}


def load_modal_ledger(ledger_path: Path) -> dict[str, Any]:
    if ledger_path.exists():
        return json.loads(ledger_path.read_text(encoding="utf-8"))
    return {
        "schema_version": "modal_credit_ledger_v1",
        "policy_note": "Promotional credits only. Max <= min($20 additional, verified_remaining_promo_balance - $4). No paid overages.",
        "pilot_reference_est_usd": 0.294,
        "verified_billing_baseline_usd": None,
        "verified_remaining_promo_usd": None,
        "billing_reconciliations": [],
        "entries": [],
        "cumulative_estimated_usd_excluding_pilot": 0.0,
    }


def compute_entry_cost_usd(entry: dict[str, Any]) -> float:
    """
    Account for completed, failed, interrupted, AND orphaned in-progress GPU jobs:
      - `in_progress` (e.g., hard SIGKILL before finalization): conservatively count
        `max(projected_est_usd, est_wall_usd)` until reconciled.
      - `completed` / `failed` / `interrupted` / legacy entries: count `max(0.0, est_wall_usd)`.
    """
    status = str(entry.get("status", "completed"))
    est_wall = max(0.0, float(entry.get("est_wall_usd", 0.0)))
    if status == "in_progress":
        proj = max(0.0, float(entry.get("projected_est_usd", 0.0)))
        return max(est_wall, proj)
    return est_wall


def compute_cumulative_modal_spend(ledger: dict[str, Any]) -> dict[str, Any]:
    entries = ledger.get("entries", [])
    completed_usd = 0.0
    failed_or_interrupted_usd = 0.0
    in_progress_reserved_usd = 0.0
    counts = {"completed": 0, "failed": 0, "interrupted": 0, "in_progress": 0}
    for e in entries:
        st = str(e.get("status", "completed"))
        c = compute_entry_cost_usd(e)
        if st == "in_progress":
            in_progress_reserved_usd += c
            counts["in_progress"] += 1
        elif st in ("failed", "interrupted"):
            failed_or_interrupted_usd += c
            counts[st] += 1
        else:
            completed_usd += c
            counts["completed"] += 1
    total = completed_usd + failed_or_interrupted_usd + in_progress_reserved_usd
    return {
        "total_usd": round(total, 4),
        "completed_usd": round(completed_usd, 4),
        "failed_or_interrupted_usd": round(failed_or_interrupted_usd, 4),
        "in_progress_reserved_usd": round(in_progress_reserved_usd, 4),
        "counts": counts,
    }


def save_modal_ledger(ledger_path: Path, ledger: dict[str, Any]) -> None:
    breakdown = compute_cumulative_modal_spend(ledger)
    ledger["cumulative_estimated_usd_excluding_pilot"] = breakdown["total_usd"]
    ledger["spend_breakdown_usd"] = breakdown
    ledger["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ledger_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(ledger_path)


def append_modal_ledger_entry(ledger_path: Path, entry: dict[str, Any]) -> dict[str, Any]:
    ledger = load_modal_ledger(ledger_path)
    entry = dict(entry)
    entry.setdefault("status", "completed")
    ledger.setdefault("entries", []).append(entry)
    save_modal_ledger(ledger_path, ledger)
    return ledger


def record_modal_job_start(
    ledger_path: Path,
    *,
    stage: str,
    shard_id: str,
    cap: int,
    seed: int,
    n_pairs: int,
    arm_order: list[str],
    projected_est_usd: float,
    timeout_seconds: int = MODAL_JOB_TIMEOUT_SECONDS,
    job_id: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """
    Durably record an in-progress GPU job BEFORE calling Modal remote execution so even
    an abrupt SIGKILL or crash reserves its conservative projected cost across restarts.
    """
    jid = job_id or f"{stage}_{shard_id}_cap{cap}_{uuid.uuid4().hex[:8]}"
    entry = {
        "job_id": jid,
        "status": "in_progress",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "shard_id": shard_id,
        "cap": int(cap),
        "seed": int(seed),
        "n_pairs": int(n_pairs),
        "arm_order": list(arm_order),
        "timeout_seconds": int(timeout_seconds),
        "projected_est_usd": round(max(0.0, float(projected_est_usd)), 4),
        "est_wall_usd": round(max(0.0, float(projected_est_usd)), 4),
    }
    ledger = load_modal_ledger(ledger_path)
    ledger.setdefault("entries", []).append(entry)
    save_modal_ledger(ledger_path, ledger)
    return jid, ledger


def finalize_modal_job_entry(
    ledger_path: Path,
    *,
    job_id: str,
    status: str,
    wall_seconds: float,
    est_wall_usd: float,
    est_subprocess_usd: float | None = None,
    subprocess_seconds: dict[str, float] | None = None,
    dest_dir: str | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    """
    Finalize a previously started Modal job entry as `completed`, `failed`, or `interrupted`,
    recording actual elapsed wall-clock cost even when the GPU job errored or was cancelled.
    """
    if status not in ("completed", "failed", "interrupted"):
        raise ValueError(f"Invalid final job status: {status}")
    ledger = load_modal_ledger(ledger_path)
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
    if est_subprocess_usd is not None:
        target["est_subprocess_usd"] = round(max(0.0, float(est_subprocess_usd)), 4)
    if subprocess_seconds is not None:
        target["subprocess_seconds"] = dict(subprocess_seconds)
    if dest_dir is not None:
        target["dest_dir"] = dest_dir
    if error is not None:
        target["error"] = str(error)
    save_modal_ledger(ledger_path, ledger)
    return ledger


def record_billing_reconciliation(
    ledger_path: Path,
    *,
    stage: str,
    monthly_total_billed_usd: float,
    v2_billed_usd: float,
    verified_remaining_promo_usd: float,
    apps: dict[str, float] | None = None,
) -> dict[str, Any]:
    ledger = load_modal_ledger(ledger_path)
    breakdown = compute_cumulative_modal_spend(ledger)
    ledger["verified_remaining_promo_usd"] = round(float(verified_remaining_promo_usd), 4)
    ledger.setdefault("billing_reconciliations", []).append(
        {
            "synced_at_utc": datetime.now(timezone.utc).isoformat(),
            "stage": stage,
            "monthly_total_billed_usd": round(float(monthly_total_billed_usd), 4),
            "v2_billed_usd": round(float(v2_billed_usd), 4),
            "v2_ledger_est_usd": breakdown["total_usd"],
            "verified_remaining_promo_usd": round(float(verified_remaining_promo_usd), 4),
            "apps": dict(apps or {}),
        }
    )
    save_modal_ledger(ledger_path, ledger)
    return ledger


def get_latest_verified_promo_balance(ledger: dict[str, Any]) -> dict[str, Any]:
    """
    Resolve the latest verified promotional balance strictly from `modal_ledger.json`.
    NEVER falls back to a hardcoded default; fails closed with ValueError if absent.
    """
    recs = ledger.get("billing_reconciliations") or []
    if recs:
        latest = recs[-1]
        if latest.get("verified_remaining_promo_usd") is not None:
            return {
                "verified_remaining_promo_usd": float(latest["verified_remaining_promo_usd"]),
                "v2_ledger_est_at_sync_usd": float(latest.get("v2_ledger_est_usd", 0.0)),
                "source": f"billing_reconciliations[{len(recs) - 1}] ({latest.get('stage', 'unknown')})",
                "synced_at_utc": latest.get("synced_at_utc"),
            }
    if ledger.get("verified_remaining_promo_usd") is not None:
        return {
            "verified_remaining_promo_usd": float(ledger["verified_remaining_promo_usd"]),
            "v2_ledger_est_at_sync_usd": 0.0,
            "source": "ledger.verified_remaining_promo_usd",
            "synced_at_utc": ledger.get("updated_at_utc"),
        }
    raise ValueError(
        "No verified Modal promotional balance recorded in modal_ledger.json and none supplied explicitly. "
        "Run `modal billing report --for \"this month\" --json` and reconcile the ledger before launching GPU jobs."
    )


def estimate_next_shard_usd(
    ledger: dict[str, Any],
    *,
    n_pairs: int,
    cap: int,
    cold_start_seconds: float = 60.0,
    contingency: float = 0.25,
    override_sec_per_req: float | None = None,
) -> dict[str, Any]:
    """
    Estimate next shard cost and wall-time conservatively using completed empirical entries
    at the same cap when available, else cap-scaled defaults.
    """
    n_gen = 2 * int(n_pairs)
    if override_sec_per_req is not None:
        sec_per_req = float(override_sec_per_req)
        source = "override"
    else:
        same_cap = [
            float(e["wall_seconds"]) / max(1, 2 * int(e["n_pairs"]))
            for e in ledger.get("entries", [])
            if str(e.get("status", "completed")) == "completed"
            and int(e.get("cap", -1)) == int(cap)
            and float(e.get("wall_seconds", 0.0)) > 0
        ]
        if same_cap:
            sec_per_req = max(same_cap)
            source = f"empirical_max_cap_{cap} (n={len(same_cap)})"
        else:
            sec_per_req = DEFAULT_SEC_PER_REQ_BY_CAP.get(int(cap), 120.0)
            source = f"conservative_default_cap_{cap}"

    raw_sec = n_gen * sec_per_req + cold_start_seconds
    proj_sec = raw_sec * (1.0 + contingency)
    raw_usd = raw_sec * MODAL_L4_USD_PER_SEC
    proj_usd = proj_sec * MODAL_L4_USD_PER_SEC
    return {
        "n_pairs": int(n_pairs),
        "n_generations": n_gen,
        "cap": int(cap),
        "assumed_sec_per_req": round(sec_per_req, 2),
        "estimate_source": source,
        "projected_raw_seconds": round(raw_sec, 1),
        "projected_with_contingency_seconds": round(proj_sec, 1),
        "projected_raw_usd": round(raw_usd, 4),
        "projected_with_contingency_usd": round(proj_usd, 4),
    }


def check_modal_budget_for_next_shard(
    ledger_path: Path,
    *,
    n_pairs: int,
    cap: int,
    stage_cumulative_limit_usd: float | None = None,
    verified_remaining_promo_usd: float | None = None,
    pending_unbilled_usd: float = 0.0,
    override_sec_per_req: float | None = None,
    job_timeout_seconds: int = MODAL_JOB_TIMEOUT_SECONDS,
    enforce_timeout_fit: bool = False,
) -> dict[str, Any]:
    """
    Enforce persistent cumulative Modal credit limit across script restarts BEFORE launching a shard.
    Accounts for completed, failed, interrupted, and orphaned in-progress GPU jobs, resolves the
    latest verified promotional balance from `modal_ledger.json` (never a hardcoded default), and
    subtracts unreconciled spend accrued since the last billing sync.
    """
    ledger = load_modal_ledger(ledger_path)
    spend = compute_cumulative_modal_spend(ledger)
    cum_spent = spend["total_usd"]

    if verified_remaining_promo_usd is not None:
        rem_promo = float(verified_remaining_promo_usd)
        balance_source = "explicit_arg"
        # Conservative: if an explicit balance was supplied without a reconciliation snapshot,
        # treat unrecorded prior entries as unbilled unless a matching reconciliation exists.
        recs = ledger.get("billing_reconciliations") or []
        if recs and abs(float(recs[-1].get("verified_remaining_promo_usd", -1.0)) - rem_promo) < 1e-4:
            spend_at_sync = float(recs[-1].get("v2_ledger_est_usd", 0.0))
        else:
            spend_at_sync = 0.0
    else:
        bal = get_latest_verified_promo_balance(ledger)
        rem_promo = bal["verified_remaining_promo_usd"]
        spend_at_sync = bal["v2_ledger_est_at_sync_usd"]
        balance_source = bal["source"]

    unreconciled_since_sync = max(0.0, cum_spent - spend_at_sync)
    remaining_promo_spendable = max(
        0.0,
        rem_promo - PROMO_SAFETY_RESERVE_USD - unreconciled_since_sync - float(pending_unbilled_usd),
    )
    remaining_additional_20 = max(0.0, MAX_ADDITIONAL_CREDITS_USD - cum_spent)
    # Global ceiling on cumulative v2 spend:
    # must respect BOTH <= $20 additional credits AND <= (verified_remaining_promo - $4 - unreconciled)
    global_additional_ceiling = min(
        MAX_ADDITIONAL_CREDITS_USD,
        round(cum_spent + remaining_promo_spendable, 4),
    )
    # Also respect the direct `remaining_promo - $4` ceiling when spend_at_sync == 0
    if spend_at_sync == 0.0:
        global_additional_ceiling = min(
            global_additional_ceiling,
            max(0.0, round(rem_promo - PROMO_SAFETY_RESERVE_USD - float(pending_unbilled_usd), 4)),
        )

    effective_ceiling = global_additional_ceiling
    if stage_cumulative_limit_usd is not None:
        effective_ceiling = min(effective_ceiling, float(stage_cumulative_limit_usd))

    proj = estimate_next_shard_usd(
        ledger,
        n_pairs=n_pairs,
        cap=cap,
        override_sec_per_req=override_sec_per_req,
    )
    projected_total = cum_spent + proj["projected_with_contingency_usd"]
    budget_allowed = (
        projected_total <= effective_ceiling
        and proj["projected_with_contingency_usd"] <= remaining_promo_spendable
        and proj["projected_with_contingency_usd"] <= remaining_additional_20
    )
    timeout_fits = proj["projected_raw_seconds"] <= float(job_timeout_seconds)
    allowed = budget_allowed and (timeout_fits if enforce_timeout_fit else True)

    reasons: list[str] = []
    if not budget_allowed:
        reasons.append(
            f"projected_total=${projected_total:.3f} exceeds effective_ceiling=${effective_ceiling:.3f} "
            f"(promo_spendable=${remaining_promo_spendable:.3f}, additional_20_rem=${remaining_additional_20:.3f})"
        )
    if enforce_timeout_fit and not timeout_fits:
        reasons.append(
            f"projected_raw_seconds={proj['projected_raw_seconds']:.1f}s exceeds job_timeout_seconds={job_timeout_seconds}s"
        )

    return {
        "allowed": allowed,
        "budget_allowed": budget_allowed,
        "timeout_fits": timeout_fits,
        "job_timeout_seconds": int(job_timeout_seconds),
        "refusal_reasons": reasons,
        "cumulative_spent_usd": round(cum_spent, 4),
        "spend_breakdown_usd": spend,
        "unreconciled_since_sync_usd": round(unreconciled_since_sync, 4),
        "balance_source": balance_source,
        "verified_remaining_promo_usd": round(rem_promo, 4),
        "remaining_promo_spendable_usd": round(remaining_promo_spendable, 4),
        "projected_next_shard_usd": proj["projected_with_contingency_usd"],
        "projected_cumulative_after_shard_usd": round(projected_total, 4),
        "effective_ceiling_usd": round(effective_ceiling, 4),
        "global_additional_ceiling_usd": round(global_additional_ceiling, 4),
        "remaining_after_shard_usd": round(effective_ceiling - projected_total, 4),
        "estimate_details": proj,
    }
