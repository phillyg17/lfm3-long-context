"""One L4, 13 paired pilot prompts. Run with modal run scripts/modal_ruler_pilot.py.

Local preflight only: python scripts/modal_ruler_pilot.py
Regenerate missing inputs with the project Python:
.venv/bin/python scripts/prepare_ruler_split.py --partition pilot --length 131072 \
    --num-samples 1 --out-dir data/validation_v2/modal_l4_pilot_128k
"""

import json
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/validation_v2/modal_l4_pilot_128k"
REMOTE = Path("/opt/lfm3")
REVISION = "f382538cba9c99c6706a608e91c567c7b530b751"
FINGERPRINT = "877972c76376710f377f06b5"
RULER_REVISION = "db43f92ff634bbce1c33d1fb15858aec4bba509a"
INPUTS = ("dataset_meta.json", "items_manifest.jsonl", "prompts.jsonl.gz")
OUTPUTS = ("run_manifest.json", "summary.json", "raw/responses.jsonl", "raw/graded.jsonl")
ARMS = {"baseline": ["--intervention-mode", "none"],
        "scaled": ["--intervention-mode", "global_logit_scale", "--logit-scale-c", "0.10",
                   "--logit-scale-l0", "8192"]}
# Modal list prices in USD/second for GPU, CPU core and GiB of RAM.
L4_RATE = 0.000206
REQUESTED_RATE = L4_RATE + 2 * 0.0000131 + 16 * 0.00000222

app = modal.App("lfm3-ruler-pilot")
# Fetch the public, pinned weights during image build, before the GPU is assigned.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.15.0", "transformers==5.27.1")
    .run_commands(f"hf download LiquidAI/LFM3-1.7B --revision {REVISION} --local-dir /opt/LFM3-1.7B")
    .env({"HF_HUB_OFFLINE": "1"})
)
for source in ("scripts/run_ruler_screen.py", "src/lfm3_lc/__init__.py",
               "src/lfm3_lc/runner.py", "src/lfm3_lc/provenance.py",
               "src/lfm3_lc/ruler_adapter.py", "src/lfm3_lc/scoring.py"):
    image = image.add_local_file(ROOT / source, str(REMOTE / source))


def check_inputs(path):
    from lfm3_lc.ruler_adapter import OFFICIAL_RULER_TASKS, load_ruler_dataset

    items, _, meta = load_ruler_dataset(path)
    expected = sorted(t["task"] for t in OFFICIAL_RULER_TASKS)
    if (meta["official_ruler_commit"] != RULER_REVISION or meta["partition"] != "pilot"
            or meta["max_seq_length"] != 131072 or meta["num_samples_per_task"] != 1
            or sorted(i["task"] for i in items) != expected
            or any(i["partition"] != "pilot" or i["max_seq_length"] != 131072 for i in items)
            or len({i["item_id"] for i in items}) != 13):
        raise ValueError("Expected one 128K pilot item per task from the pinned RULER revision")
    return {i["item_id"]: i["prompt_sha256"] for i in items}


def command(data, out, arm):
    return [
        sys.executable, "-u", str(REMOTE / "scripts/run_ruler_screen.py"),
        "--dataset-dir", str(data), "--model-dir", "/opt/LFM3-1.7B", "--out-dir", str(out),
        "--device", "cuda", "--dtype", "bfloat16", "--attn-impl", "sdpa",
        "--no-enable-thinking", "--max-new-tokens", "512", "--temperature", "0.6",
        "--top-p", "0.95", "--seed", "42", "--prefill-chunk", "4096", *ARMS[arm],
    ]


@app.function(image=image, gpu="L4", cpu=2, memory=16384, timeout=1800,
              max_containers=1, min_containers=0, scaledown_window=10)
def profile(files: dict):
    sys.path.insert(0, str(REMOTE / "src"))
    from lfm3_lc.provenance import checkpoint_manifest_hashes

    if checkpoint_manifest_hashes("/opt/LFM3-1.7B")["checkpoint_fingerprint"] != FINGERPRINT:
        raise ValueError("Unexpected checkpoint. Aborting before loading model code.")
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "pilot"
        data.mkdir()
        for name in INPUTS:
            (data / name).write_bytes(files[name])
        check_inputs(data)
        for arm in ARMS:
            out = Path(tmp) / arm
            start = time.monotonic()
            subprocess.run(command(data, out, arm), check=True)
            elapsed = time.monotonic() - start
            yield arm, elapsed, {name: (out / name).read_bytes() for name in OUTPUTS}


def verify_arm(out, expected, arm):
    from lfm3_lc.provenance import sha256_file, validate_response_rows

    summary = json.loads((out / "summary.json").read_text())
    for key in ("responses", "graded"):
        if sha256_file(out / "raw" / f"{key}.jsonl") != summary[f"{key}_jsonl_sha256"]:
            raise ValueError(f"Bad {key} hash for {arm}")
    rows = [json.loads(line) for line in (out / "raw/responses.jsonl").read_text().splitlines()]
    check = validate_response_rows(rows, list(expected), summary["binding_sha256"])
    if not check["valid"] or any(r["prompt_sha256"] != expected[r["item_id"]] for r in rows):
        raise ValueError("Failed request or mismatched prompt")
    if summary["binding"]["checkpoint_fingerprint"] != FINGERPRINT:
        raise ValueError("Wrong checkpoint")
    for row in rows:
        active = {int(i) for i, n in (row["hook_call_counts"] or {}).items() if n > 0}
        if active != ({2, 6, 10, 14, 18, 22} if arm == "scaled" else set()):
            raise ValueError("Unexpected active layers")
    return rows


def forecast(rows):
    # A timing scenario only. Includes token generation, excludes startup and I/O.
    seconds = sum(r["total_seconds"] for r in rows) / len(rows)
    return {
        "seconds_per_request": round(seconds, 3),
        "prefill_seconds_per_request": round(sum(r["prefill_seconds"] for r in rows) / len(rows), 3),
        "peak_allocated_mib": max(r["memory_measurements"]["cuda_peak_allocated_mb"] for r in rows),
        "peak_reserved_mib": max(r["memory_measurements"]["cuda_peak_reserved_mb"] for r in rows),
        "cap_hits": sum(r["hit_cap"] for r in rows),
        "estimated_hours_13000_requests": round(seconds * 13000 / 3600, 2),
        "estimated_usd_13000_requests": round(seconds * 13000 * REQUESTED_RATE, 2),
        "estimated_usd_520_requests": round(seconds * 520 * REQUESTED_RATE, 2),
        "assumption": "Same 512-token cap, one seed, serial L4, requested CPU/RAM, no setup or I/O.",
    }


@app.local_entrypoint()
def main():
    sys.path.insert(0, str(ROOT / "src"))
    from lfm3_lc.provenance import write_new_json

    expected = check_inputs(DATA)
    files = {name: (DATA / name).read_bytes() for name in INPUTS}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = ROOT / "results/pilot" / f"modal_l4_128k_{stamp}"
    dest.mkdir(parents=True, exist_ok=False)
    print(f"Timing only. Saving each completed arm to {dest}", flush=True)
    runs, timings = {}, {}
    for arm, elapsed, artifacts in profile.remote_gen(files):
        out = dest / arm
        (out / "raw").mkdir(parents=True)
        for name in OUTPUTS:
            (out / name).write_bytes(artifacts[name])
        runs[arm] = verify_arm(out, expected, arm)
        timings[arm] = round(elapsed, 2)
        print(f"{arm} verified, including startup: {elapsed:.1f} seconds", flush=True)
    pairs = [{(r["item_id"], r["seed_used"], r["input_tokens"]) for r in runs[arm]} for arm in ARMS]
    if pairs[0] != pairs[1]:
        raise ValueError("Arm inputs or sampling seeds differ")
    result = forecast(runs["baseline"] + runs["scaled"])
    result["worker_subprocess_seconds"] = timings
    result["estimated_pilot_subprocess_usd"] = round(sum(timings.values()) * REQUESTED_RATE, 3)
    write_new_json(dest / "timing.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    print(f"Local preflight: {len(check_inputs(DATA))} prompts, {len(ARMS)} arms. No GPU started.")
