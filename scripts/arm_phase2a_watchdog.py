#!/usr/bin/env python3
"""
Arm an independent detached pod-side hard-deadline watchdog for Phase 2A ($0.75 RunPod limit).

Reads live `uptimeInSeconds` from RunPod GraphQL using `$RUNPOD_API_KEY` and `$RUNPOD_POD_ID`
(never printing the API key), computes remaining safe runtime strictly inside the authorized
dollar ceiling, spawns a detached watchdog process holding an OS-kernel exclusive `flock`,
and verifies that the watchdog is alive and holding the lock before writing the receipt JSON.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description="Arm Phase 2A RunPod hard-deadline watchdog.")
    p.add_argument("--authorized-limit-usd", type=float, default=0.75)
    p.add_argument("--rate-per-hr", type=float, default=0.73)
    p.add_argument("--safety-margin-seconds", type=int, default=60)
    p.add_argument("--receipt-path", type=Path, default=Path("/tmp/phase2a_watchdog_receipt.json"))
    args = p.parse_args()

    key = os.environ.get("RUNPOD_API_KEY", "").strip()
    pod_id = os.environ.get("RUNPOD_POD_ID", "").strip()
    if not key or not pod_id:
        raise RuntimeError("RUNPOD_API_KEY and RUNPOD_POD_ID must be set in environment")

    query = {
        "query": (
            f'query {{ pod(input: {{podId: "{pod_id}"}}) {{ '
            "id name costPerHr containerDiskInGb volumeInGb runtime { uptimeInSeconds } } }"
        )
    }
    req = urllib.request.Request(
        f"https://api.runpod.io/graphql?api_key={key}",
        data=json.dumps(query).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "lfm3-phase2a-watchdog/1.0"},
    )
    resp = json.loads(urllib.request.urlopen(req, timeout=15).read().decode("utf-8"))
    pod = resp["data"]["pod"]
    uptime_s = int(pod["runtime"]["uptimeInSeconds"])

    max_total_s = int((args.authorized_limit_usd / args.rate_per_hr) * 3600.0) - int(args.safety_margin_seconds)
    rem_s = max_total_s - uptime_s
    if rem_s < 300:
        raise RuntimeError(f"Insufficient remaining safe runtime inside ${args.authorized_limit_usd:.2f}: {rem_s}s")

    wd_script = Path("/tmp/phase2a_hard_watchdog.sh")
    wd_lock = Path("/tmp/phase2a_hard_watchdog.lock")
    wd_log = Path("/tmp/phase2a_hard_watchdog.log")

    script_body = f"""#!/usr/bin/env bash
set -uo pipefail
source /etc/rp_environment
POD_ID="{pod_id}"
LOCK_FILE="{wd_lock}"
DEADLINE_SECS={rem_s}
echo "[phase2a-watchdog] Armed at $(date -u +%Y-%m-%dT%H:%M:%SZ) rem=${{DEADLINE_SECS}}s pod=${{POD_ID}}"
python3 -c 'import fcntl, sys, time
fh = open(sys.argv[1], "a+")
fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
fh.seek(0); fh.truncate(); fh.write(sys.argv[2] + "\\n"); fh.flush()
time.sleep(float(sys.argv[3]))' "$LOCK_FILE" "$$" "$DEADLINE_SECS"
echo "[phase2a-watchdog] HARD DEADLINE REACHED at $(date -u +%Y-%m-%dT%H:%M:%SZ) - terminating pod $POD_ID"
curl -sS -X POST "https://api.runpod.io/graphql?api_key=${{RUNPOD_API_KEY}}" \\
  -H "Content-Type: application/json" \\
  -d "{{\\"query\\":\\"mutation {{ podTerminate(input: {{podId: \\\\\\"$POD_ID\\\\\\"}}) }}\\"}}" || true
echo "[phase2a-watchdog] Termination dispatched at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
"""
    wd_script.write_text(script_body, encoding="utf-8")
    wd_script.chmod(0o700)
    if wd_lock.exists():
        wd_lock.unlink()

    with wd_log.open("ab") as lf:
        proc = subprocess.Popen(
            ["bash", str(wd_script)],
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )

    locked = False
    for _ in range(40):
        if wd_lock.exists():
            fh = wd_lock.open("a+")
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except BlockingIOError:
                locked = True
            finally:
                fh.close()
        if locked:
            break
        time.sleep(0.05)

    if not locked:
        raise RuntimeError("Watchdog failed to acquire exclusive flock!")

    now_epoch = time.time()
    rec = {
        "schema_version": "phase2a_watchdog_receipt_v1",
        "pod_id": pod["id"],
        "pod_name": pod["name"],
        "cost_per_hr_gpu": float(pod["costPerHr"]),
        "container_disk_gb": int(pod["containerDiskInGb"]),
        "volume_gb": int(pod["volumeInGb"]),
        "rate_per_hr_conservative": float(args.rate_per_hr),
        "authorized_limit_usd": float(args.authorized_limit_usd),
        "uptime_seconds_at_arm": uptime_s,
        "max_total_uptime_seconds": max_total_s,
        "watchdog_rem_seconds": rem_s,
        "watchdog_pid": int(proc.pid),
        "flock_verified": locked,
        "armed_at_utc": datetime.fromtimestamp(now_epoch, tz=timezone.utc).isoformat(),
        "hard_deadline_utc": datetime.fromtimestamp(now_epoch + rem_s, tz=timezone.utc).isoformat(),
    }
    args.receipt_path.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rec, indent=2), flush=True)


if __name__ == "__main__":
    main()
