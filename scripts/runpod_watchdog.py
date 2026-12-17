"""
Hard budget & independent termination deadline calculator, armer, and verifier for RunPod
(todo_compute_plan.md lines 15–18).

Computes remaining working dollars strictly from persistent `runpod_ledger.json`:
    funded = min(18.0, 8.0 + owner_confirmed_top_up)
    remaining_working = max(0.0, min(funded - cumulative_study_cost, current_available_balance) - unposted_charges - 2.0)

Arms an independent detached pod-side watchdog script that terminates the pod at the
hard deadline via `runpodctl remove pod "$RUNPOD_POD_ID"` (or GraphQL fallback), writes
a verifiable receipt JSON, and verifies live PID + command identity + pod ID + active
termination channel + unexpired budget-compliant deadline BEFORE any RunPod GPU workload
is allowed to execute.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEDGER = ROOT / "results/validation_v2/runpod_ledger.json"
DEFAULT_WATCHDOG_SCRIPT = Path("/tmp/runpod_deadline_watchdog.sh")
DEFAULT_WATCHDOG_RECEIPT = Path("/tmp/lfm3_runpod_watchdog.json")
DEFAULT_WATCHDOG_LOCK = Path("/tmp/lfm3_runpod_watchdog.lock")


def compute_runpod_budget_envelope(
    ledger: dict[str, Any],
    *,
    current_available_balance_usd: float,
    all_in_usd_per_hr: float = 0.72,
    fixed_overhead_usd: float = 0.05,
    unposted_charges_usd: float | None = None,
) -> dict[str, Any]:
    pol = ledger.get("policy") or {}
    base_funded = float(pol.get("funded_prepaid_usd", 8.0))
    top_up = float(pol.get("owner_confirmed_top_up_usd", 0.0))
    abs_ceil = float(pol.get("absolute_ceiling_usd", 18.0))
    reserve = float(pol.get("reserve_usd", 2.0))

    funded = min(abs_ceil, base_funded + top_up)
    cum_cost = float(ledger.get("cumulative_study_cost_usd", 0.0))
    unposted = float(
        unposted_charges_usd if unposted_charges_usd is not None else ledger.get("unposted_charges_usd", 0.0)
    )

    remaining_working = max(
        0.0,
        min(funded - cum_cost, float(current_available_balance_usd)) - unposted - reserve,
    )
    net_for_runtime = max(0.0, remaining_working - float(fixed_overhead_usd))
    max_runtime_seconds = int((net_for_runtime / max(all_in_usd_per_hr, 1e-6)) * 3600.0)
    now_utc = datetime.now(timezone.utc)
    deadline_utc = now_utc + timedelta(seconds=max_runtime_seconds)

    return {
        "computed_at_utc": now_utc.isoformat(),
        "funded_ceiling_usd": round(funded, 4),
        "cumulative_study_cost_usd": round(cum_cost, 4),
        "current_available_balance_usd": round(float(current_available_balance_usd), 4),
        "unposted_charges_usd": round(unposted, 4),
        "reserve_usd": round(reserve, 4),
        "remaining_working_usd": round(remaining_working, 4),
        "fixed_overhead_usd": round(float(fixed_overhead_usd), 4),
        "all_in_usd_per_hr": round(float(all_in_usd_per_hr), 4),
        "max_runtime_seconds": max_runtime_seconds,
        "max_runtime_minutes": round(max_runtime_seconds / 60.0, 1),
        "hard_deadline_utc": deadline_utc.isoformat(),
        "hard_deadline_epoch": int(deadline_utc.timestamp()),
        "can_provision": max_runtime_seconds >= 600,  # Need >= 10m safe runtime to even start & export
    }


def check_shard_fits_deadline(
    *,
    envelope: dict[str, Any],
    projected_shard_seconds: float,
    export_buffer_seconds: float = 300.0,
) -> dict[str, Any]:
    needed = float(projected_shard_seconds) + float(export_buffer_seconds)
    avail = int(envelope["max_runtime_seconds"])
    fits = envelope["can_provision"] and (needed <= avail)
    return {
        "fits_hard_deadline": fits,
        "projected_shard_seconds": round(float(projected_shard_seconds), 1),
        "export_buffer_seconds": round(float(export_buffer_seconds), 1),
        "total_needed_seconds": round(needed, 1),
        "available_seconds": avail,
        "remaining_working_usd": envelope["remaining_working_usd"],
    }


def detect_termination_channels(*, pod_id: str | None = None) -> dict[str, Any]:
    resolved_pod_id = (pod_id if pod_id is not None else os.environ.get("RUNPOD_POD_ID", "")).strip()
    methods: list[str] = []
    if shutil.which("runpodctl"):
        methods.append("runpodctl")
    if os.environ.get("RUNPOD_API_KEY", "").strip():
        methods.append("graphql_api")
    errors: list[str] = []
    if not resolved_pod_id:
        errors.append("RUNPOD_POD_ID is unset or empty")
    if not methods:
        errors.append("Neither runpodctl in PATH nor RUNPOD_API_KEY env var is available for termination")
    return {
        "ok": len(errors) == 0,
        "pod_id": resolved_pod_id,
        "methods": methods,
        "errors": errors,
    }


def render_independent_watchdog_script(
    max_runtime_seconds: int,
    *,
    pod_id_env: str = "RUNPOD_POD_ID",
    pod_id_literal: str | None = None,
    lock_file: Path = DEFAULT_WATCHDOG_LOCK,
    python_bin: str | None = None,
) -> str:
    """
    Generate a self-contained detached bash watchdog to run inside a RunPod instance.
    Holds an OS-kernel exclusive `flock` while waiting for the hard deadline so live
    verification is immune to PID recycling and works across both Linux and macOS.
    Independent of SSH connections and worker script exit codes.
    """
    if max_runtime_seconds <= 0:
        raise ValueError("Refusing to render watchdog with non-positive max_runtime_seconds")
    pod_fallback = pod_id_literal or ""
    py_exe = python_bin or sys.executable or "python3"
    return f"""#!/usr/bin/env bash
# Independent RunPod hard-deadline termination safeguard (auto-generated by scripts/runpod_watchdog.py)
# Survives SSH disconnect and worker crashes; terminates pod at hard budget ceiling.
set -uo pipefail
DEADLINE_SECS={int(max_runtime_seconds)}
POD_ID="${{{pod_id_env}:-{pod_fallback}}}"
LOCK_FILE="{str(lock_file)}"
PY_BIN="{py_exe}"
echo "[watchdog] Armed at $(date -u +%Y-%m-%dT%H:%M:%SZ) for ${{DEADLINE_SECS}}s (pod=${{POD_ID:-unset}})"
"$PY_BIN" -c 'import fcntl, os, sys, time
p, wd_pid, secs = sys.argv[1], sys.argv[2], float(sys.argv[3])
fh = open(p, "a+")
fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
fh.seek(0); fh.truncate(); fh.write(f"{{wd_pid}}\\n"); fh.flush()
time.sleep(secs)
' "$LOCK_FILE" "$$" "$DEADLINE_SECS"
echo "[watchdog] HARD DEADLINE REACHED at $(date -u +%Y-%m-%dT%H:%M:%SZ) — terminating pod!"
if [ -n "$POD_ID" ] && command -v runpodctl >/dev/null 2>&1; then
  runpodctl remove pod "$POD_ID" || true
fi
if [ -n "$POD_ID" ] && [ -n "${{RUNPOD_API_KEY:-}}" ]; then
  curl -sS -X POST "https://api.runpod.io/graphql?api_key=${{RUNPOD_API_KEY}}" \\
    -H "Content-Type: application/json" \\
    -d "{{\\"query\\":\\"mutation {{ podTerminate(input: {{podId: \\\\\\"$POD_ID\\\\\\"}}) }}\\"}}" || true
fi
echo "[watchdog] Termination signal dispatched at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
"""


def _check_watchdog_lock_held(lock_path: Path, expected_pid: int) -> tuple[bool, str]:
    """Return (lock_actively_held_by_expected_pid, detail)."""
    if not lock_path.exists():
        return False, f"Watchdog lockfile missing: {lock_path}"
    try:
        content = lock_path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        return False, f"Failed reading watchdog lockfile {lock_path}: {exc}"
    if content != str(expected_pid):
        return False, f"Lockfile PID '{content}' != receipt watchdog_pid '{expected_pid}'"
    fh = lock_path.open("a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Acquiring LOCK_EX succeeded -> watchdog is NOT holding the lock (dead/exited)!
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        return False, f"Watchdog lockfile {lock_path} is NOT actively locked (watchdog exited)"
    except BlockingIOError:
        return True, "exclusive_flock_held"
    finally:
        fh.close()


def _read_pid_cmdline(pid: int) -> tuple[bool, str | None]:
    """Return (is_alive_non_zombie, cmdline_or_None_if_unavailable) for `pid`."""
    if pid <= 1:
        return False, ""
    try:
        os.kill(pid, 0)
    except OSError:
        return False, ""
    # Linux /proc (RunPod containers): zero subprocess overhead
    proc_stat = Path(f"/proc/{pid}/stat")
    proc_cmd = Path(f"/proc/{pid}/cmdline")
    if proc_stat.exists() and proc_cmd.exists():
        try:
            st_txt = proc_stat.read_text(encoding="utf-8", errors="ignore")
            rp = st_txt.rfind(")")
            state = st_txt[rp + 2 : rp + 3] if rp != -1 else ""
            if state == "Z":
                return False, ""
            cmd = proc_cmd.read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore").strip()
            return True, cmd
        except OSError:
            return False, ""
    # Fallback to `ps` where permitted (may be restricted in hardened sandboxes)
    try:
        proc = subprocess.run(
            ["ps", "-p", str(pid), "-o", "stat=,args="],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return False, ""
        line = proc.stdout.strip()
        parts = line.split(None, 1)
        stat = parts[0] if parts else ""
        cmdline = parts[1] if len(parts) > 1 else ""
        if "Z" in stat:
            return False, cmdline
        return True, cmdline
    except PermissionError:
        # `os.kill(pid, 0)` succeeded; defer identity confirmation to exclusive OS flock check
        return True, None


def arm_independent_watchdog(
    *,
    ledger_path: Path,
    current_available_balance_usd: float,
    all_in_usd_per_hr: float = 0.72,
    fixed_overhead_usd: float = 0.05,
    unposted_charges_usd: float | None = None,
    watchdog_script_path: Path = DEFAULT_WATCHDOG_SCRIPT,
    receipt_path: Path = DEFAULT_WATCHDOG_RECEIPT,
    log_path: Path = Path("/tmp/runpod_watchdog.log"),
    pod_id: str | None = None,
    min_runtime_seconds: int = 600,
) -> dict[str, Any]:
    """
    Validate budget + termination channels, write watchdog script, spawn detached watchdog
    process, write atomic receipt JSON, and immediately verify the armed watchdog is live.
    """
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    env = compute_runpod_budget_envelope(
        ledger,
        current_available_balance_usd=current_available_balance_usd,
        all_in_usd_per_hr=all_in_usd_per_hr,
        fixed_overhead_usd=fixed_overhead_usd,
        unposted_charges_usd=unposted_charges_usd,
    )
    if env["max_runtime_seconds"] < int(min_runtime_seconds):
        raise ValueError(
            f"Refusing to arm RunPod watchdog: safe runtime {env['max_runtime_seconds']}s "
            f"< required minimum {min_runtime_seconds}s (remaining_working_usd=${env['remaining_working_usd']:.2f})"
        )

    channels = detect_termination_channels(pod_id=pod_id)
    if not channels["ok"]:
        raise ValueError("Refusing to arm RunPod watchdog: " + "; ".join(channels["errors"]))

    lock_path = receipt_path.with_suffix(".lock")
    script_text = render_independent_watchdog_script(
        env["max_runtime_seconds"],
        pod_id_literal=channels["pod_id"],
        lock_file=lock_path.resolve(),
    )
    watchdog_script_path.parent.mkdir(parents=True, exist_ok=True)
    watchdog_script_path.write_text(script_text, encoding="utf-8")
    watchdog_script_path.chmod(0o700)
    if lock_path.exists():
        lock_path.unlink()

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab") as log_fh:
        proc = subprocess.Popen(
            ["bash", str(watchdog_script_path)],
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )

    try:
        # Wait up to 2.0s for the detached watchdog to acquire its exclusive kernel flock
        locked = False
        for _ in range(40):
            locked, _ = _check_watchdog_lock_held(lock_path, int(proc.pid))
            if locked:
                break
            time.sleep(0.05)

        now_epoch = time.time()
        receipt = {
            "schema_version": "runpod_watchdog_receipt_v1",
            "pod_id": channels["pod_id"],
            "watchdog_pid": int(proc.pid),
            "watchdog_script": str(watchdog_script_path.resolve()),
            "watchdog_lock": str(lock_path.resolve()),
            "watchdog_log": str(log_path.resolve()),
            "termination_methods": list(channels["methods"]),
            "armed_at_epoch": int(now_epoch),
            "armed_at_utc": datetime.fromtimestamp(now_epoch, tz=timezone.utc).isoformat(),
            "hard_deadline_epoch": int(now_epoch + env["max_runtime_seconds"]),
            "hard_deadline_utc": datetime.fromtimestamp(
                now_epoch + env["max_runtime_seconds"], tz=timezone.utc
            ).isoformat(),
            "max_runtime_seconds": int(env["max_runtime_seconds"]),
            "reserve_usd": env["reserve_usd"],
            "funded_ceiling_usd": env["funded_ceiling_usd"],
            "remaining_working_usd": env["remaining_working_usd"],
            "all_in_usd_per_hr": env["all_in_usd_per_hr"],
            "ledger_path": str(ledger_path.resolve()),
        }
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_receipt = receipt_path.with_suffix(".json.tmp")
        tmp_receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        tmp_receipt.replace(receipt_path)

        ver = verify_armed_watchdog(
            receipt_path,
            expected_pod_id=channels["pod_id"],
            min_remaining_seconds=min(60, env["max_runtime_seconds"]),
            ledger_path=ledger_path,
            current_available_balance_usd=current_available_balance_usd,
            all_in_usd_per_hr=all_in_usd_per_hr,
        )
        if not ver["verified"]:
            raise RuntimeError("Watchdog failed immediate post-arm verification: " + "; ".join(ver["errors"]))
        return {"envelope": env, "receipt": receipt, "verification": ver}
    except BaseException:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except OSError:
            pass
        raise


def verify_armed_watchdog(
    receipt_path: Path,
    *,
    expected_pod_id: str | None = None,
    min_remaining_seconds: int = 60,
    ledger_path: Path | None = None,
    current_available_balance_usd: float | None = None,
    all_in_usd_per_hr: float = 0.72,
) -> dict[str, Any]:
    """
    Verify that an independent RunPod termination watchdog is armed, alive, matches the
    target pod and watchdog script, has an active termination channel, obeys the $2 reserve
    and $18 ceiling, and has not expired.
    """
    errors: list[str] = []
    if not receipt_path.exists():
        return {
            "verified": False,
            "receipt_path": str(receipt_path),
            "errors": [f"Watchdog receipt not found at {receipt_path}; run `arm-watchdog` before GPU execution"],
        }

    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "verified": False,
            "receipt_path": str(receipt_path),
            "errors": [f"Failed to parse watchdog receipt JSON: {exc}"],
        }

    if receipt.get("schema_version") != "runpod_watchdog_receipt_v1":
        errors.append(f"Unexpected receipt schema_version: {receipt.get('schema_version')}")

    rec_pod_id = str(receipt.get("pod_id") or "").strip()
    env_pod_id = (expected_pod_id if expected_pod_id is not None else os.environ.get("RUNPOD_POD_ID", "")).strip()
    if not rec_pod_id:
        errors.append("Receipt pod_id is empty")
    elif env_pod_id and rec_pod_id != env_pod_id:
        errors.append(f"Receipt pod_id '{rec_pod_id}' does not match current RUNPOD_POD_ID '{env_pod_id}'")

    channels = detect_termination_channels(pod_id=rec_pod_id or env_pod_id)
    if not channels["methods"]:
        errors.append("No active termination channel available now (need runpodctl in PATH or RUNPOD_API_KEY)")

    script_str = str(receipt.get("watchdog_script") or "")
    script_path = Path(script_str) if script_str else None
    if not script_path or not script_path.exists():
        errors.append(f"Watchdog script missing on disk: {script_str}")

    pid = receipt.get("watchdog_pid")
    alive = False
    cmdline: str | None = ""
    lock_held = False
    lock_detail = ""
    if not isinstance(pid, int) or pid <= 1:
        errors.append(f"Invalid watchdog_pid in receipt: {pid}")
    else:
        alive, cmdline = _read_pid_cmdline(pid)
        if not alive:
            errors.append(f"Watchdog process PID {pid} is not running")
        elif cmdline is not None and script_path and script_path.name not in cmdline:
            errors.append(
                f"PID {pid} command '{cmdline}' does not match watchdog script '{script_path.name}' (stale/recycled PID)"
            )
        lock_str = str(receipt.get("watchdog_lock") or "")
        if not lock_str:
            errors.append("Receipt missing watchdog_lock path")
        else:
            lock_held, lock_detail = _check_watchdog_lock_held(Path(lock_str), pid)
            if not lock_held:
                errors.append(lock_detail)

    reserve_usd = float(receipt.get("reserve_usd", 0.0))
    funded_ceil = float(receipt.get("funded_ceiling_usd", 999.0))
    if reserve_usd < 2.0:
        errors.append(f"Receipt reserve_usd={reserve_usd:.2f} violates $2.00 minimum reserve")
    if funded_ceil > 18.0:
        errors.append(f"Receipt funded_ceiling_usd={funded_ceil:.2f} violates $18.00 absolute ceiling")

    now_epoch = time.time()
    deadline_epoch = float(receipt.get("hard_deadline_epoch", 0.0))
    remaining_s = deadline_epoch - now_epoch
    if remaining_s < float(min_remaining_seconds):
        errors.append(
            f"Watchdog remaining time {remaining_s:.1f}s < required minimum {min_remaining_seconds}s"
        )

    if ledger_path is not None and current_available_balance_usd is not None:
        ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
        fresh_env = compute_runpod_budget_envelope(
            ledger,
            current_available_balance_usd=current_available_balance_usd,
            all_in_usd_per_hr=all_in_usd_per_hr,
        )
        if deadline_epoch > float(fresh_env["hard_deadline_epoch"]) + 60.0:
            errors.append(
                f"Watchdog hard_deadline_epoch ({int(deadline_epoch)}) exceeds fresh ledger budget deadline "
                f"({fresh_env['hard_deadline_epoch']})"
            )

    return {
        "verified": len(errors) == 0,
        "receipt_path": str(receipt_path),
        "pod_id": rec_pod_id,
        "watchdog_pid": pid,
        "pid_alive": alive,
        "lock_held": lock_held,
        "pid_cmdline": cmdline,
        "active_termination_methods": channels["methods"],
        "remaining_seconds": round(remaining_s, 1),
        "hard_deadline_utc": receipt.get("hard_deadline_utc"),
        "errors": errors,
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description="Compute RunPod hard budget deadline, arm independent termination watchdog, and verify it."
    )
    p.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    p.add_argument("--available-balance", type=float, default=None, help="Verified live RunPod console balance (USD)")
    p.add_argument("--rate-per-hr", type=float, default=0.72, help="Verified all-in USD/hr rate (GPU + storage)")
    p.add_argument("--fixed-overhead-usd", type=float, default=0.05)
    p.add_argument("--unposted-usd", type=float, default=None)
    p.add_argument("--projected-shard-seconds", type=float, default=None)
    p.add_argument("--write-watchdog", type=Path, default=None)
    p.add_argument("--arm-watchdog", action="store_true", help="Spawn detached watchdog, write receipt, and verify live PID")
    p.add_argument("--verify-watchdog", type=Path, default=None, help="Verify an armed watchdog receipt JSON (exits non-zero if unverified)")
    p.add_argument("--receipt-path", type=Path, default=DEFAULT_WATCHDOG_RECEIPT)
    p.add_argument("--log-path", type=Path, default=Path("/tmp/runpod_watchdog.log"))
    p.add_argument("--pod-id", type=str, default=None)
    p.add_argument("--min-remaining-seconds", type=int, default=60)
    args = p.parse_args()

    if args.verify_watchdog is not None:
        ver = verify_armed_watchdog(
            args.verify_watchdog,
            expected_pod_id=args.pod_id,
            min_remaining_seconds=args.min_remaining_seconds,
            ledger_path=args.ledger if args.available_balance is not None else None,
            current_available_balance_usd=args.available_balance,
            all_in_usd_per_hr=args.rate_per_hr,
        )
        print(json.dumps(ver, indent=2), flush=True)
        sys.exit(0 if ver["verified"] else 1)

    if args.available_balance is None:
        p.error("--available-balance is required unless --verify-watchdog is used")

    if args.arm_watchdog:
        res = arm_independent_watchdog(
            ledger_path=args.ledger,
            current_available_balance_usd=args.available_balance,
            all_in_usd_per_hr=args.rate_per_hr,
            fixed_overhead_usd=args.fixed_overhead_usd,
            unposted_charges_usd=args.unposted_usd,
            watchdog_script_path=args.write_watchdog or DEFAULT_WATCHDOG_SCRIPT,
            receipt_path=args.receipt_path,
            log_path=args.log_path,
            pod_id=args.pod_id,
        )
        print(json.dumps(res, indent=2), flush=True)
        return

    ledger = json.loads(args.ledger.read_text(encoding="utf-8"))
    env = compute_runpod_budget_envelope(
        ledger,
        current_available_balance_usd=args.available_balance,
        all_in_usd_per_hr=args.rate_per_hr,
        fixed_overhead_usd=args.fixed_overhead_usd,
        unposted_charges_usd=args.unposted_usd,
    )
    out: dict[str, Any] = {"envelope": env}
    if args.projected_shard_seconds is not None:
        out["shard_fit"] = check_shard_fits_deadline(
            envelope=env,
            projected_shard_seconds=args.projected_shard_seconds,
        )
    if args.write_watchdog is not None:
        script = render_independent_watchdog_script(env["max_runtime_seconds"])
        args.write_watchdog.write_text(script, encoding="utf-8")
        out["watchdog_script_written"] = str(args.write_watchdog)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
