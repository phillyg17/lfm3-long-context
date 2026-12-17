"""
Phase 2C-1 Modal A10 Runner (`phase2c_plan.md` — Modal A10 amendment):
  - Single private NVIDIA A10 (`gpu="A10"`, `cpu=2`, `memory=16384`, `max_containers=1`,
    `min_containers=0`, `scaledown_window=10`, `retries=0` — zero idle billing, zero automatic retry).
  - Reuses the cached `torch==2.15.0` / `transformers==5.27.1` / pinned `LiquidAI/LFM3-1.7B`
    (`f382538cba9c99c6706a608e91c567c7b530b751`, fingerprint `877972c76376710f377f06b5`) Modal image.
  - Strict server-side timeouts: `900s` pilot, `900s` Stage-1 (`32` probes), `1500s` per Stage-2 table (`10` cells).
  - Persistent Modal promotional-credit ledger (`results/retrieval_v3/ledger.json`) with live
    `modal billing report` reconciliation BEFORE launch and AFTER EVERY job under the `$2.75`
    Phase-2 ceiling and `$4.00` promo safety reserve.
  - Sharded resume-safe execution + verified local assembly into one immutable run directory
    (`results/retrieval_v3/phase2c1/eval_modal_a10/`).
"""

from __future__ import annotations

import csv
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
MODAL_BIN = Path("/Users/phillyg/.venvs/lfm3-modal/bin/modal")

# Modal A10 ($0.000275/s) + 2 CPU ($0.0000131/s * 2) + 16 GiB RAM ($0.00000222/s * 16) = $1.212192/hr
A10_RATE = 0.000275 + 2 * 0.0000131 + 16 * 0.00000222
A10_RATE_HR = A10_RATE * 3600.0
PILOT_TIMEOUT_S = 900
STAGE1_TIMEOUT_S = 900
STAGE2_TABLE_TIMEOUT_S = 1200
PHASE2_CEILING_USD = 2.75

# Owner-authorized cap from live post-diagnostic baseline ($11.8377 monthly total -> <= $1.50 additional!)
BASELINE_MONTHLY_USD_BEFORE_OPT_A = 11.8377
MAX_ADDITIONAL_USD = 1.50

DEV_TABLES = (
    "phase2b1_dev_64k_t000",
    "phase2b1_dev_64k_t001",
    "phase2b1_dev_64k_t002",
    "phase2b1_dev_64k_t003",
)

app = modal.App("lfm3-retrieval-v3-phase2c1")

# Base image intentionally matches `scripts/modal_retrieval_v3.py` lines 40-45 to reuse Modal's build cache!
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.15.0", "transformers==5.27.1")
    .run_commands(f"hf download LiquidAI/LFM3-1.7B --revision {REVISION} --local-dir /opt/LFM3-1.7B")
    .env({"HF_HUB_OFFLINE": "1"})
)

_LOCAL_FILES = [
    *(str(p.relative_to(ROOT)) for p in sorted((ROOT / "src/lfm3_lc").glob("*.py"))),
    "scripts/prepare_retrieval_v3_phase2b1.py",
    "scripts/run_retrieval_v3_phase2a_eval.py",
    "scripts/run_retrieval_v3_phase2b1_pilot.py",
    "scripts/run_retrieval_v3_phase2c1_pilot.py",
    "scripts/run_retrieval_v3_phase2c1_eval.py",
    "data/retrieval_v3/phase2b1/allocation_audit.json",
    "data/retrieval_v3/phase2b1/timing_64k/dataset_meta.json",
    "data/retrieval_v3/phase2b1/timing_64k/items_manifest.jsonl",
    "data/retrieval_v3/phase2b1/timing_64k/prompts.jsonl.gz",
    "data/retrieval_v3/phase2b1/dev_64k/dataset_meta.json",
    "data/retrieval_v3/phase2b1/dev_64k/items_manifest.jsonl",
    "data/retrieval_v3/phase2b1/dev_64k/prompts.jsonl.gz",
    "reports/retrieval_v3/phase2b1/phase2b1_items.csv",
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
def run_phase2c1_pilot_worker(
    authorized_limit_usd: float = PHASE2_CEILING_USD,
    rate_per_hr: float = A10_RATE_HR,
    unposted_charges_usd: float = 0.0,
) -> dict[str, Any]:
    _check_remote_ckpt()
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        out_file = Path(tmp) / "cuda_pilot_report.json"
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(REMOTE / "scripts/run_retrieval_v3_phase2c1_pilot.py"),
                "--data-root",
                str(REMOTE / "data/retrieval_v3/phase2b1"),
                "--phase2b1-items-csv",
                str(REMOTE / "reports/retrieval_v3/phase2b1/phase2b1_items.csv"),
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
                "--authorized-limit-usd",
                f"{authorized_limit_usd:.4f}",
                "--rate-per-hr",
                f"{rate_per_hr:.6f}",
                "--elapsed-pod-seconds",
                "0.0",
                "--unposted-charges-usd",
                f"{unposted_charges_usd:.4f}",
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
    timeout=STAGE1_TIMEOUT_S,
    max_containers=1,
    min_containers=0,
    scaledown_window=10,
    retries=0,
)
def run_phase2c1_stage1_worker(protocol_bytes: bytes, protocol_name: str) -> dict[str, Any]:
    _check_remote_ckpt()
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        proto_p = Path(tmp) / protocol_name
        proto_p.write_bytes(protocol_bytes)
        out_dir = Path(tmp) / "stage1"
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(REMOTE / "scripts/run_retrieval_v3_phase2c1_eval.py"),
                "--data-root",
                str(REMOTE / "data/retrieval_v3/phase2b1"),
                "--model-dir",
                "/opt/LFM3-1.7B",
                "--protocol",
                str(proto_p),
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
                "--authorized-limit-usd",
                "0",
                "--stage",
                "stage1",
            ],
            check=True,
        )
        elapsed = time.monotonic() - t0
        return {
            "subprocess_seconds": round(elapsed, 2),
            "artifacts": {
                "run_manifest.json": (out_dir / "run_manifest.json").read_bytes(),
                "shard_summary.json": (out_dir / "shard_summary.json").read_bytes(),
                "raw/six_layer_probe.jsonl": (out_dir / "raw/six_layer_probe.jsonl").read_bytes(),
            },
        }


@app.function(
    image=image,
    gpu="A10",
    cpu=2,
    memory=16384,
    timeout=300,
    max_containers=1,
    min_containers=0,
    scaledown_window=10,
    retries=0,
)
def run_phase2c1_same_hw_equiv_worker() -> dict[str, Any]:
    """
    Reproducible real-64K same-hardware (NVIDIA A10) equivalence proof comparing
    `phase2b1_layer14_probe_context` vs `phase2c_six_layer_probe_context` back-to-back
    on unscored `timing_64k` (`mid_1118` & `mid_structured`, `q1`) using pinned LFM3-1.7B.
    """
    _check_remote_ckpt()
    t0 = time.monotonic()
    script = r"""
import gc, json, sys, torch
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, '/opt/lfm3/src')
from lfm3_lc.mechanistic import chunked_prefill_with_cache
from lfm3_lc.phase2b import load_phase2b_dataset
from lfm3_lc.phase2b1 import build_phase2b1_all_record_layout, phase2b1_layer14_probe_context
from lfm3_lc.phase2c import phase2c_six_layer_probe_context
from lfm3_lc.provenance import checkpoint_manifest_hashes, execution_identity
from lfm3_lc.runner import GLOBAL_LAYERS, Lfm3LocalRunner

runner = Lfm3LocalRunner('/opt/LFM3-1.7B', device='cuda', dtype=torch.bfloat16, attn_implementation='sdpa')
items, prompts, _ = load_phase2b_dataset(Path('/opt/lfm3/data/retrieval_v3/phase2b1/timing_64k'))
by_cq = {(it['condition'], it['query_tag']): it for it in items}

per_prompt = {}
max_abs_diff = 0.0
rank_mismatches = 0
comp_mismatches = 0
max_logit_diff = 0.0

for cond in ('mid_1118', 'mid_structured'):
    it = by_cq[(cond, 'q1')]
    rend, _ = runner.render_prompt(prompts[it['item_id']], enable_thinking=False)
    lay = build_phase2b1_all_record_layout(tokenizer=runner.tokenizer, rendered_prompt=rend, item_meta=it)
    ids = torch.tensor([runner.tokenizer.encode(rend, add_special_tokens=False)], device='cuda', dtype=torch.long)
    cap_pos = [int(lay['last_question_pos']), int(lay['last_prompt_pos'])]

    torch.cuda.empty_cache()
    with phase2b1_layer14_probe_context(runner.model, capture_positions=cap_pos, layout=lay) as st_old:
        pkv_old, lg_old = chunked_prefill_with_cache(runner.model, ids, prefill_chunk_size=4096)
    del pkv_old
    torch.cuda.empty_cache()

    with phase2c_six_layer_probe_context(runner.model, capture_positions=cap_pos, layout=lay, target_layers=GLOBAL_LAYERS) as st_new:
        pkv_new, lg_new = chunked_prefill_with_cache(runner.model, ids, prefill_chunk_size=4096)
    del pkv_new
    torch.cuda.empty_cache()

    lg_d = float((lg_old[0].float() - lg_new[0].float()).abs().max().item())
    max_logit_diff = max(max_logit_diff, lg_d)
    p_max_d = 0.0
    p_rk = 0
    p_cp = 0
    for pos in cap_pos:
        for oh, nh in zip(st_old['telemetry'][pos], st_new['telemetry'][14][pos]):
            for f in ('req_val_mass', 'alt_val_mass', 'req_key_mass', 'alt_key_mass', 'comp_val_pool_mass'):
                p_max_d = max(p_max_d, abs(float(oh[f]) - float(nh[f])))
            for rf in ('bos_header_mass', 'final_question_mass', 'query_key_mass'):
                p_max_d = max(p_max_d, abs(float(oh['regions'][rf]) - float(nh['regions'][rf])))
            for mf in ('req_minus_alt_val', 'req_minus_max_comp_val'):
                for c in ('total', 'rot', 'nope'):
                    p_max_d = max(p_max_d, abs(float(oh[mf][c]) - float(nh[mf][c])))
            if int(oh['req_minus_max_comp_val']['target_rank_all_vals']) != int(nh['req_minus_max_comp_val']['target_rank_all_vals']):
                p_rk += 1
            if int(oh['req_minus_max_comp_val']['competitor_record_index']) != int(nh['req_minus_max_comp_val']['competitor_record_index']):
                p_cp += 1
    max_abs_diff = max(max_abs_diff, p_max_d)
    rank_mismatches += p_rk
    comp_mismatches += p_cp
    per_prompt[it['item_id']] = {
        'condition': cond,
        'input_tokens': int(ids.shape[1]),
        'capture_positions': cap_pos,
        'max_layer14_field_diff': p_max_d,
        'max_final_logit_diff': lg_d,
        'rank_mismatches': p_rk,
        'competitor_record_mismatches': p_cp,
    }
    del ids, lg_old, lg_new
    gc.collect()
    torch.cuda.empty_cache()

out = {
    'schema_version': 'phase2c1_same_hardware_probe_equivalence_v1',
    'completed_at_utc': datetime.now(timezone.utc).isoformat(),
    'gpu_name': torch.cuda.get_device_name(0),
    'cuda_capability': list(torch.cuda.get_device_capability(0)),
    'cuda_version': torch.version.cuda,
    'checkpoint_fingerprint': checkpoint_manifest_hashes('/opt/LFM3-1.7B')['checkpoint_fingerprint'],
    'execution_identity': execution_identity(Path('/opt/lfm3'), entrypoint=Path('/opt/lfm3/scripts/run_retrieval_v3_phase2c1_eval.py'), device='cuda'),
    'n_prompts_tested': len(per_prompt),
    'n_head_observations_compared': len(per_prompt) * 2 * 16,
    'max_abs_diff': max_abs_diff,
    'max_final_logit_diff': max_logit_diff,
    'rank_mismatches': rank_mismatches,
    'competitor_record_mismatches': comp_mismatches,
    'per_prompt': per_prompt,
    'passed': bool(max_abs_diff == 0.0 and max_logit_diff == 0.0 and rank_mismatches == 0 and comp_mismatches == 0),
}
Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
print(json.dumps({k: out[k] for k in ('gpu_name', 'cuda_capability', 'max_abs_diff', 'max_final_logit_diff', 'rank_mismatches', 'competitor_record_mismatches', 'passed')}, indent=2), flush=True)
if not out['passed']:
    raise SystemExit(1)
"""
    with tempfile.TemporaryDirectory() as tmp:
        out_p = Path(tmp) / "same_hw_equiv.json"
        subprocess.run([sys.executable, "-u", "-c", script, str(out_p)], check=True)
        return {
            "subprocess_seconds": round(time.monotonic() - t0, 2),
            "report_bytes": out_p.read_bytes(),
        }


@app.function(
    image=image,
    gpu="A10",
    cpu=2,
    memory=16384,
    timeout=STAGE2_TABLE_TIMEOUT_S,
    max_containers=1,
    min_containers=0,
    scaledown_window=10,
    retries=0,
)
def run_phase2c1_stage2_table_worker(
    protocol_bytes: bytes,
    protocol_name: str,
    table_id: str,
    addendum_bytes: bytes | None = None,
    addendum_name: str | None = None,
) -> dict[str, Any]:
    _check_remote_ckpt()
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        proto_p = Path(tmp) / protocol_name
        proto_p.write_bytes(protocol_bytes)
        out_dir = Path(tmp) / table_id
        cmd = [
            sys.executable,
            "-u",
            str(REMOTE / "scripts/run_retrieval_v3_phase2c1_eval.py"),
            "--data-root",
            str(REMOTE / "data/retrieval_v3/phase2b1"),
            "--model-dir",
            "/opt/LFM3-1.7B",
            "--protocol",
            str(proto_p),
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
            "--authorized-limit-usd",
            "0",
            "--stage",
            "stage2",
            "--table-id",
            table_id,
        ]
        if addendum_bytes is not None and addendum_name:
            add_p = Path(tmp) / addendum_name
            add_p.write_bytes(addendum_bytes)
            cmd.extend(["--addendum", str(add_p)])
        subprocess.run(cmd, check=True)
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


def _ledger_path() -> Path:
    return ROOT / "results/retrieval_v3/ledger.json"


def _reconcile_live_billing(stage_label: str) -> dict[str, Any]:
    sys.path.insert(0, str(ROOT / "src"))
    from lfm3_lc.v3_budget import reconcile_v3_billing

    proc = subprocess.run(
        [str(MODAL_BIN), "billing", "report", "--for", "this month", "--json"],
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


def _load_saved_phase2b1_lengths() -> dict[tuple[str, str], list[int]]:
    """Pure-stdlib loader of exact Phase 2B.1 per-item saved output lengths by (table_id, condition)."""
    by_tc: dict[tuple[str, str], list[int]] = {}
    with (ROOT / "reports/retrieval_v3/phase2b1/phase2b1_items.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = (row["table_id"], row["condition"])
            by_tc.setdefault(key, []).append(int(row["output_tokens"]))
    return by_tc


def _estimate_remaining_raw_usd(
    *,
    pilot_speeds: dict[str, float],
    remaining_probe_count: int,
    remaining_table_ids: list[str],
    obs_scale: float = 1.0,
) -> dict[str, Any]:
    """Pure-stdlib full-output forecast matching exact Phase 2B.1 per-item saved lengths (47,410 tok across 40 cells)."""
    by_tc = _load_saved_phase2b1_lengths()
    p_s = float(pilot_speeds.get("mean_six_layer_probe_seconds", 14.0))
    b_pre = float(pilot_speeds.get("baseline_prefill_seconds", 12.0))
    b_dec = float(pilot_speeds.get("baseline_decode_s_per_tok", 1.0 / 28.0))
    b_cand = float(pilot_speeds.get("baseline_cand_seconds", 13.0))
    m_pre = float(pilot_speeds.get("masked_prefill_seconds", 13.0))
    m_dec = float(pilot_speeds.get("masked_decode_s_per_tok", 1.0 / 26.0))
    m_cand = float(pilot_speeds.get("masked_cand_seconds", 14.0))

    rem_s = remaining_probe_count * (p_s + 0.35)
    proj_toks = 0
    for tid in remaining_table_ids:
        # 5 cells per (table, query):
        #   mid_1118: 1 baseline + 2 masked (mask_all_1118, mask_558_keep_560)
        #   mid_structured: 1 baseline + 1 masked (mask_all_1118)
        for cond, n_base, n_mask in (("mid_1118", 1, 2), ("mid_structured", 1, 1)):
            for raw_tok in by_tc[(tid, cond)]:
                toks = min(4096, int(round(raw_tok * max(1.0, obs_scale))))
                proj_toks += (n_base + n_mask) * toks
                rem_s += n_base * (b_pre + toks * b_dec + b_cand)
                rem_s += n_mask * (m_pre + toks * m_dec + m_cand)
    n_jobs = (1 if remaining_probe_count > 0 else 0) + len(remaining_table_ids)
    rem_s += 25.0 * n_jobs
    return {
        "remaining_seconds_raw": round(rem_s, 1),
        "remaining_raw_usd": round(rem_s * A10_RATE, 4),
        "projected_output_tokens": proj_toks,
        "n_remaining_jobs": n_jobs,
    }


def _check_additional_cap(
    *,
    ledger: dict[str, Any],
    timeout_seconds: int,
    projected_remaining_raw_usd: float,
    max_additional_usd: float = MAX_ADDITIONAL_USD,
) -> dict[str, Any]:
    """Enforce owner-authorized maximum additional Modal spend ($1.50 from baseline $11.8377)."""
    recs = ledger.get("billing_reconciliations") or []
    latest_monthly = float(recs[-1]["monthly_total_billed_usd"]) if recs else BASELINE_MONTHLY_USD_BEFORE_OPT_A
    posted_add = max(0.0, latest_monthly - BASELINE_MONTHLY_USD_BEFORE_OPT_A)
    # Also sum local wall-time estimates of all Option-A Phase 2C-1 jobs so billing lag cannot underestimate spend
    est_add = sum(
        float(e.get("est_wall_usd", 0.0))
        for e in (ledger.get("entries") or [])
        if str(e.get("stage", "")) in ("phase2c1_pilot_a10_opt_a", "phase2c1_same_hw_equiv_a10", "phase2c1_eval_a10")
    )
    add_spent = max(posted_add, est_add)
    rem_add = max(0.0, float(max_additional_usd) - add_spent)
    proj_25 = float(projected_remaining_raw_usd) * 1.25
    timeout_cost = float(timeout_seconds) * A10_RATE + 0.02
    reasons: list[str] = []
    if proj_25 > rem_add:
        reasons.append(f"projected_remaining_25pct=${proj_25:.4f} > remaining_additional_cap=${rem_add:.4f}")
    if timeout_cost > rem_add:
        reasons.append(f"full_timeout_cost=${timeout_cost:.4f} > remaining_additional_cap=${rem_add:.4f}")
    return {
        "allowed": len(reasons) == 0,
        "baseline_monthly_usd": BASELINE_MONTHLY_USD_BEFORE_OPT_A,
        "latest_monthly_usd": round(latest_monthly, 4),
        "additional_spent_usd": round(add_spent, 4),
        "max_additional_usd": round(float(max_additional_usd), 4),
        "remaining_additional_usd": round(rem_add, 4),
        "projected_remaining_25pct_usd": round(proj_25, 4),
        "full_timeout_cost_usd": round(timeout_cost, 4),
        "refusal_reasons": reasons,
    }


def _verify_stage1_historical_l14_gate(
    *,
    stage1_dir: Path,
    protocol_path: Path,
    out_report: Path,
) -> dict[str, Any]:
    """
    Mandatory Stage-1 -> Stage-2 gate:
      Verify all 32 Stage-1 probe rows AND compare Layer 14 against historical Phase 2B.1
      `results/retrieval_v3/phase2b1/probe_cuda/raw/layer14_probe.jsonl` at BOTH `last_question`
      and `last_prompt` BEFORE launching any Stage-2 job!
    """
    code = r"""
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
s1_dir = Path(sys.argv[2])
proto_p = Path(sys.argv[3])
out_p = Path(sys.argv[4])
sys.path.insert(0, str(root / 'src'))
sys.path.insert(0, str(root / 'scripts'))
from lfm3_lc.phase2b import load_phase2b_dataset
from lfm3_lc.phase2c import build_phase2c1_schedule, compare_phase2c_with_phase2b1_layer14
from lfm3_lc.provenance import sha256_file
from run_retrieval_v3_phase2c1_eval import verify_phase2c1_probe_rows

items, _, _ = load_phase2b_dataset(root / 'data/retrieval_v3/phase2b1/dev_64k')
items_by_id = {it['item_id']: it for it in items}
s1_sched, _ = build_phase2c1_schedule(items)
s1_ids = [it['item_id'] for _, grp in s1_sched for it in grp]

man = json.loads((s1_dir / 'run_manifest.json').read_text(encoding='utf-8'))
if man['binding']['protocol_sha256'] != sha256_file(proto_p):
    raise ValueError('Stage-1 protocol_sha256 mismatch!')
probe_rows = [json.loads(l) for l in (s1_dir / 'raw/six_layer_probe.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
verify_phase2c1_probe_rows(
    probe_rows=probe_rows,
    items_by_id=items_by_id,
    expected_schedule_ids=s1_ids,
    expected_binding_sha=man['binding_sha256'],
    expected_device='cuda',
)
hist_p = root / 'results/retrieval_v3/phase2b1/probe_cuda/raw/layer14_probe.jsonl'
hist_rows = [json.loads(l) for l in hist_p.read_text(encoding='utf-8').splitlines() if l.strip()]
join = compare_phase2c_with_phase2b1_layer14(phase2c_probe_rows=probe_rows, phase2b1_probe_rows=hist_rows)
out_p.parent.mkdir(parents=True, exist_ok=True)
out_p.write_text(json.dumps(join, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'stage1_probe_rows_verified': len(probe_rows), 'historical_l14_join': join}, indent=2), flush=True)
if not join['passed']:
    raise SystemExit(3)
"""
    subprocess.run(
        [str(ROOT / ".venv/bin/python"), "-c", code, str(ROOT), str(stage1_dir), str(protocol_path), str(out_report)],
        check=True,
    )
    return json.loads(out_report.read_text(encoding="utf-8"))


def _write_artifacts(dest_dir: Path, artifacts: dict[str, bytes]) -> None:
    for rel, raw_b in artifacts.items():
        target = dest_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw_b)


@app.local_entrypoint()
def main(
    mode: str = "dry-run",
    protocol: str = "protocols/retrieval_v3_phase2c1.md",
    addendum: str = "",
    same_hw_equiv_file: str = "results/retrieval_v3/phase2c1/eval_modal_a10/same_hardware_a10_probe_equivalence.json",
    out_dir: str = "results/retrieval_v3/phase2c1/eval_modal_a10",
    pilot_file: str = "results/retrieval_v3/phase2c1/pilot/cuda_pilot_report.json",
    reconcile: bool = True,
):
    sys.path.insert(0, str(ROOT / "src"))
    from lfm3_lc.provenance import sha256_file
    from lfm3_lc.v3_budget import check_v3_modal_job_gate, finalize_v3_job, load_v3_ledger, record_v3_job_start

    if mode not in ("dry-run", "pilot", "same-hw-equiv", "eval"):
        raise ValueError(f"Unsupported mode: {mode!r}")

    pilot_p = Path(pilot_file) if Path(pilot_file).is_absolute() else (ROOT / pilot_file)
    out_p = Path(out_dir) if Path(out_dir).is_absolute() else (ROOT / out_dir)
    proto_p = Path(protocol) if Path(protocol).is_absolute() else (ROOT / protocol)
    add_p = (Path(addendum) if Path(addendum).is_absolute() else (ROOT / addendum)) if addendum else None
    equiv_p = Path(same_hw_equiv_file) if Path(same_hw_equiv_file).is_absolute() else (ROOT / same_hw_equiv_file)

    if reconcile and mode != "dry-run":
        rec0 = _reconcile_live_billing(f"phase2c1_{mode}_precheck")
        print(
            f"[modal_phase2c1] Live billing synced: promo_rem=${rec0['verified_remaining_promo_usd']:.4f} "
            f"phase2_spent=${rec0['spend_by_phase_usd'].get('phase2', 0.0):.4f}",
            flush=True,
        )

    if mode == "same-hw-equiv":
        if equiv_p.exists():
            raise FileExistsError(f"Refusing to overwrite existing same-hw equivalence report: {equiv_p}")
        gate = check_v3_modal_job_gate(
            _ledger_path(), phase="phase2", timeout_seconds=300, projected_remaining_phase_raw_usd=0.03, rate_usd_per_sec=A10_RATE
        )
        add_gate = _check_additional_cap(
            ledger=load_v3_ledger(_ledger_path()), timeout_seconds=300, projected_remaining_raw_usd=0.03
        )
        if not gate["allowed"] or not add_gate["allowed"]:
            raise RuntimeError(f"Same-hw equivalence blocked by budget gate: v3={gate['refusal_reasons']} add={add_gate['refusal_reasons']}")
        jid, _ = record_v3_job_start(
            _ledger_path(),
            phase="phase2",
            stage="phase2c1_same_hw_equiv_a10",
            shard_id="timing_64k_2prompts",
            timeout_seconds=300,
            full_timeout_cost_usd=gate["full_timeout_cost_plus_overhead_usd"],
            n_requests=4,
        )
        t0 = time.monotonic()
        try:
            res = run_phase2c1_same_hw_equiv_worker.remote()
            equiv_p.parent.mkdir(parents=True, exist_ok=True)
            equiv_p.write_bytes(res["report_bytes"])
            wall_s = time.monotonic() - t0
            est_usd = wall_s * A10_RATE
            finalize_v3_job(
                _ledger_path(), job_id=jid, status="completed", wall_seconds=wall_s, est_wall_usd=est_usd, dest_dir=str(equiv_p.parent)
            )
            rec = _reconcile_live_billing("phase2c1_same_hw_equiv_a10")
            print(
                json.dumps(
                    {
                        "same_hw_equiv_completed": True,
                        "report_path": str(equiv_p),
                        "report_sha256": sha256_file(equiv_p),
                        "wall_seconds": round(wall_s, 2),
                        "subprocess_seconds": res["subprocess_seconds"],
                        "est_wall_usd": round(est_usd, 4),
                        "promo_rem_usd": rec["verified_remaining_promo_usd"],
                    },
                    indent=2,
                ),
                flush=True,
            )
        except BaseException as exc:
            wall_s = time.monotonic() - t0
            finalize_v3_job(
                _ledger_path(),
                job_id=jid,
                status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                wall_seconds=wall_s,
                est_wall_usd=wall_s * A10_RATE,
                dest_dir=str(equiv_p.parent),
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        return

    if mode == "dry-run":
        est = _estimate_remaining_raw_usd(
            pilot_speeds={}, remaining_probe_count=32, remaining_table_ids=list(DEV_TABLES)
        )
        gate_pilot = check_v3_modal_job_gate(
            _ledger_path(),
            phase="phase2",
            timeout_seconds=PILOT_TIMEOUT_S,
            projected_remaining_phase_raw_usd=est["remaining_raw_usd"] + 0.15,
            rate_usd_per_sec=A10_RATE,
        )
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "gpu": "A10",
                    "rate_usd_per_sec": round(A10_RATE, 8),
                    "rate_usd_per_hr": round(A10_RATE_HR, 4),
                    "timeouts": {"pilot": PILOT_TIMEOUT_S, "stage1": STAGE1_TIMEOUT_S, "stage2_table": STAGE2_TABLE_TIMEOUT_S},
                    "planning_estimate": est,
                    "gate_pilot": gate_pilot,
                },
                indent=2,
            )
        )
        return

    if mode == "pilot":
        if pilot_p.exists():
            raise FileExistsError(f"Refusing to overwrite existing pilot report: {pilot_p}")
        from lfm3_lc.v3_budget import load_v3_ledger

        est0 = _estimate_remaining_raw_usd(
            pilot_speeds={"mean_six_layer_probe_seconds": 10.0, "baseline_prefill_seconds": 9.5, "baseline_cand_seconds": 10.0, "masked_prefill_seconds": 9.5, "masked_cand_seconds": 10.0, "baseline_decode_s_per_tok": 1.0 / 35.0, "masked_decode_s_per_tok": 1.0 / 35.0},
            remaining_probe_count=32,
            remaining_table_ids=list(DEV_TABLES),
        )
        gate = check_v3_modal_job_gate(
            _ledger_path(),
            phase="phase2",
            timeout_seconds=PILOT_TIMEOUT_S,
            projected_remaining_phase_raw_usd=est0["remaining_raw_usd"] + 0.12,
            rate_usd_per_sec=A10_RATE,
        )
        add_gate = _check_additional_cap(
            ledger=load_v3_ledger(_ledger_path()),
            timeout_seconds=PILOT_TIMEOUT_S,
            projected_remaining_raw_usd=est0["remaining_raw_usd"] + 0.12,
        )
        if not gate["allowed"] or not add_gate["allowed"]:
            raise RuntimeError(f"Pilot blocked by budget gate: v3={gate['refusal_reasons']} add={add_gate['refusal_reasons']}")

        print(
            f"[modal_phase2c1] Launching Option-A A10 pilot (timeout={PILOT_TIMEOUT_S}s, "
            f"max_timeout_cost=${gate['full_timeout_cost_plus_overhead_usd']:.3f}, "
            f"rem_additional=${add_gate['remaining_additional_usd']:.3f}/${MAX_ADDITIONAL_USD:.2f}, "
            f"promo_rem=${gate['verified_remaining_promo_usd']:.2f})...",
            flush=True,
        )
        jid, _ = record_v3_job_start(
            _ledger_path(),
            phase="phase2",
            stage="phase2c1_pilot_a10_opt_a",
            shard_id="timing_64k",
            timeout_seconds=PILOT_TIMEOUT_S,
            full_timeout_cost_usd=gate["full_timeout_cost_plus_overhead_usd"],
            n_requests=9,
        )
        t0 = time.monotonic()
        try:
            res = run_phase2c1_pilot_worker.remote(
                authorized_limit_usd=MAX_ADDITIONAL_USD,
                rate_per_hr=A10_RATE_HR,
                unposted_charges_usd=add_gate["additional_spent_usd"],
            )
            pilot_p.parent.mkdir(parents=True, exist_ok=True)
            pilot_p.write_bytes(res["pilot_report_bytes"])
            wall_s = time.monotonic() - t0
            est_usd = wall_s * A10_RATE
            finalize_v3_job(
                _ledger_path(),
                job_id=jid,
                status="completed",
                wall_seconds=wall_s,
                est_wall_usd=est_usd,
                dest_dir=str(pilot_p.parent),
            )
            rec = _reconcile_live_billing("phase2c1_pilot_a10")
            rep = json.loads(pilot_p.read_text(encoding="utf-8"))
            print(
                json.dumps(
                    {
                        "pilot_completed": True,
                        "pilot_file": str(pilot_p),
                        "pilot_sha256": sha256_file(pilot_p),
                        "wall_seconds": round(wall_s, 2),
                        "subprocess_seconds": res["subprocess_seconds"],
                        "est_wall_usd": round(est_usd, 4),
                        "verified_remaining_promo_usd": rec["verified_remaining_promo_usd"],
                        "measured_speed": rep["measured_speed"],
                        "reforecast_phase2c1": rep["reforecast_phase2c1"],
                    },
                    indent=2,
                ),
                flush=True,
            )
        except BaseException as exc:
            wall_s = time.monotonic() - t0
            finalize_v3_job(
                _ledger_path(),
                job_id=jid,
                status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                wall_seconds=wall_s,
                est_wall_usd=wall_s * A10_RATE,
                dest_dir=str(pilot_p.parent),
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
        return

    # --- MODE == "eval": Requires frozen protocol + passing pilot report ---
    if not proto_p.is_file():
        raise FileNotFoundError(f"Frozen protocol required before scored Modal eval: {proto_p}")
    if "DRAFT" in proto_p.name.upper():
        raise ValueError(f"Refusing to run scored Modal eval against DRAFT protocol: {proto_p}")
    if not pilot_p.is_file():
        raise FileNotFoundError(f"Passing pilot report required before scored Modal eval: {pilot_p}")
    if (out_p / "summary.json").exists():
        raise FileExistsError(f"Refusing to overwrite completed run: {out_p / 'summary.json'}")

    pilot_doc = json.loads(pilot_p.read_text(encoding="utf-8"))
    if not (pilot_doc.get("checks") or {}).get("all_passed"):
        raise RuntimeError("Pilot report did not pass all checks; refusing scored eval")
    pilot_speeds = dict(pilot_doc["measured_speed"])
    proto_bytes = proto_p.read_bytes()
    proto_sha = sha256_file(proto_p)

    shards_root = out_p / "shards"
    s1_dir = shards_root / "stage1_probes"
    cost_receipts: list[dict[str, Any]] = []

    # 1. Stage 1 (32 read-only six-layer prefills)
    from lfm3_lc.v3_budget import load_v3_ledger

    if not (s1_dir / "shard_summary.json").is_file():
        est_s1 = _estimate_remaining_raw_usd(
            pilot_speeds=pilot_speeds, remaining_probe_count=32, remaining_table_ids=list(DEV_TABLES)
        )
        gate = check_v3_modal_job_gate(
            _ledger_path(),
            phase="phase2",
            timeout_seconds=STAGE1_TIMEOUT_S,
            projected_remaining_phase_raw_usd=est_s1["remaining_raw_usd"],
            rate_usd_per_sec=A10_RATE,
        )
        add_gate = _check_additional_cap(
            ledger=load_v3_ledger(_ledger_path()),
            timeout_seconds=STAGE1_TIMEOUT_S,
            projected_remaining_raw_usd=est_s1["remaining_raw_usd"],
        )
        if not gate["allowed"] or not add_gate["allowed"]:
            raise RuntimeError(f"HARD BUDGET STOP before stage1_probes: v3={gate['refusal_reasons']} add={add_gate['refusal_reasons']}")
        print(
            f"[modal_phase2c1] Launching Stage 1 (32 probes, timeout={STAGE1_TIMEOUT_S}s, "
            f"proj_rem_25pct=${add_gate['projected_remaining_25pct_usd']:.3f}, "
            f"rem_additional=${add_gate['remaining_additional_usd']:.3f}/${MAX_ADDITIONAL_USD:.2f})...",
            flush=True,
        )
        jid, _ = record_v3_job_start(
            _ledger_path(),
            phase="phase2",
            stage="phase2c1_eval_a10",
            shard_id="stage1_probes",
            timeout_seconds=STAGE1_TIMEOUT_S,
            full_timeout_cost_usd=gate["full_timeout_cost_plus_overhead_usd"],
            n_requests=32,
        )
        t0 = time.monotonic()
        try:
            res = run_phase2c1_stage1_worker.remote(proto_bytes, proto_p.name)
            _write_artifacts(s1_dir, res["artifacts"])
            wall_s = time.monotonic() - t0
            est_usd = wall_s * A10_RATE
            finalize_v3_job(
                _ledger_path(), job_id=jid, status="completed", wall_seconds=wall_s, est_wall_usd=est_usd, dest_dir=str(s1_dir)
            )
            rec = _reconcile_live_billing("phase2c1_stage1_probes")
            cost_receipts.append(
                {"shard": "stage1_probes", "wall_seconds": round(wall_s, 2), "subprocess_seconds": res["subprocess_seconds"], "est_usd": round(est_usd, 4), "promo_rem_usd": rec["verified_remaining_promo_usd"]}
            )
            print(f"  [stage1_probes] DONE wall={wall_s:.1f}s est=${est_usd:.3f} promo_rem=${rec['verified_remaining_promo_usd']:.4f}", flush=True)
        except BaseException as exc:
            wall_s = time.monotonic() - t0
            finalize_v3_job(
                _ledger_path(),
                job_id=jid,
                status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                wall_seconds=wall_s,
                est_wall_usd=wall_s * A10_RATE,
                dest_dir=str(s1_dir),
                error=f"{type(exc).__name__}: {exc}",
            )
            raise
    else:
        print("[modal_phase2c1] stage1_probes shard already present; reusing verified shard.", flush=True)

    # MANDATORY GATE BEFORE STAGE 2:
    # Preserve original failed gate unchanged when addendum is supplied; verify retrospective cross-GPU
    # reconciliation + same-hardware A10 probe equivalence BEFORE launching Stage 2!
    orig_gate_p = out_p / "stage1_historical_l14_check.json"
    add_bytes = None
    add_name = None
    if add_p is not None:
        if not add_p.is_file():
            raise FileNotFoundError(f"Reconciliation addendum not found: {add_p}")
        if not orig_gate_p.is_file():
            raise FileNotFoundError(f"Preserved original Stage-1 Layer-14 gate receipt missing: {orig_gate_p}")
        if not equiv_p.is_file():
            raise FileNotFoundError(f"Same-hardware A10 probe equivalence receipt missing: {equiv_p}")
        equiv_doc = json.loads(equiv_p.read_text(encoding="utf-8"))
        if not (equiv_doc.get("passed") and equiv_doc.get("max_abs_diff") == 0.0):
            raise RuntimeError(f"Same-hardware A10 probe equivalence failed: {equiv_doc}")
        orig_doc = json.loads(orig_gate_p.read_text(encoding="utf-8"))
        audit_p = out_p / "stage1_l14_cross_gpu_full_audit.json"
        if not audit_p.is_file():
            raise FileNotFoundError(f"Full cross-GPU Layer-14 audit missing: {audit_p}")
        audit_doc = json.loads(audit_p.read_text(encoding="utf-8"))
        corrs = audit_doc["correlations_1024_heads"]
        med_m = audit_doc["per_field_abs_delta_summary"]["req_val_mass"]["median"]
        hex_flips = audit_doc["competitor_record_changes"]["hex_validity_changes_count"]
        if not (
            orig_doc.get("n_matched") == 32
            and not orig_doc.get("missing_ids")
            and not orig_doc.get("meta_mismatches")
            and corrs["req_val_mass"] >= 0.999
            and corrs["req_minus_alt_total"] >= 0.999
            and corrs["req_minus_max_comp_total"] >= 0.999
            and med_m <= 1e-4
            and hex_flips == 0
        ):
            raise RuntimeError("HARD STOP: Retrospective cross-GPU reconciliation criteria failed!")
        add_bytes = add_p.read_bytes()
        add_name = add_p.name
        print(
            f"[modal_phase2c1] Preserved original failed gate ({orig_gate_p.name}: passed={orig_doc['passed']}); "
            f"retrospective cross-GPU addendum ({add_name}, sha={sha256_file(add_p)[:12]}) & same-HW A10 equiv (0.0 diff) VERIFIED. Proceeding to Stage 2.",
            flush=True,
        )
    else:
        print("[modal_phase2c1] Running mandatory Stage-1 historical Layer-14 cross-run verification BEFORE Stage 2...", flush=True)
        hist_l14_res = _verify_stage1_historical_l14_gate(
            stage1_dir=s1_dir,
            protocol_path=proto_p,
            out_report=orig_gate_p,
        )
        if not hist_l14_res.get("passed"):
            raise RuntimeError(f"HARD STOP: Stage-1 historical Layer-14 comparison FAILED: {hist_l14_res}")
        print(
            f"[modal_phase2c1] Stage-1 historical Layer-14 gate PASSED ({hist_l14_res['n_matched']}/32, "
            f"mass_diff={hist_l14_res['max_per_head_mass_diff']}, margin_diff={hist_l14_res['max_per_head_margin_diff']}). Proceeding to Stage 2.",
            flush=True,
        )

    # 2. Stage 2 (4 per-table shards, 10 cells each, pre-table budget gate & live billing sync!)
    s2_dirs: list[Path] = []
    obs_out_tokens = 0
    obs_cells_done = 0
    plan_mean_toks_per_cell = 47410.0 / 40.0

    for idx, tid in enumerate(DEV_TABLES):
        t_dir = shards_root / tid
        s2_dirs.append(t_dir)
        if (t_dir / "shard_summary.json").is_file():
            ss = json.loads((t_dir / "shard_summary.json").read_text(encoding="utf-8"))
            obs_out_tokens += int(ss.get("total_output_tokens", 0))
            obs_cells_done += int(ss.get("n_stage2_cells", 10))
            print(f"[modal_phase2c1] {tid} shard already present; reusing verified shard.", flush=True)
            continue

        rem_tids = list(DEV_TABLES[idx:])
        obs_mean = (obs_out_tokens / obs_cells_done) if obs_cells_done > 0 else 0.0
        scale = (obs_mean / plan_mean_toks_per_cell) if obs_mean > plan_mean_toks_per_cell else 1.0
        est_rem = _estimate_remaining_raw_usd(
            pilot_speeds=pilot_speeds, remaining_probe_count=0, remaining_table_ids=rem_tids, obs_scale=scale
        )
        gate = check_v3_modal_job_gate(
            _ledger_path(),
            phase="phase2",
            timeout_seconds=STAGE2_TABLE_TIMEOUT_S,
            projected_remaining_phase_raw_usd=est_rem["remaining_raw_usd"],
            rate_usd_per_sec=A10_RATE,
        )
        add_gate = _check_additional_cap(
            ledger=load_v3_ledger(_ledger_path()),
            timeout_seconds=STAGE2_TABLE_TIMEOUT_S,
            projected_remaining_raw_usd=est_rem["remaining_raw_usd"],
        )
        if not gate["allowed"] or not add_gate["allowed"]:
            print(f"[modal_phase2c1] HARD BUDGET STOP before {tid}: v3={gate['refusal_reasons']} add={add_gate['refusal_reasons']}", flush=True)
            raise SystemExit(2)

        print(
            f"[modal_phase2c1] Launching Stage 2 {tid} (10 cells, timeout={STAGE2_TABLE_TIMEOUT_S}s, "
            f"rem_toks={est_rem['projected_output_tokens']}, proj_rem_25pct=${add_gate['projected_remaining_25pct_usd']:.3f}, "
            f"rem_additional=${add_gate['remaining_additional_usd']:.3f}/${MAX_ADDITIONAL_USD:.2f})...",
            flush=True,
        )
        jid, _ = record_v3_job_start(
            _ledger_path(),
            phase="phase2",
            stage="phase2c1_eval_a10",
            shard_id=tid,
            timeout_seconds=STAGE2_TABLE_TIMEOUT_S,
            full_timeout_cost_usd=gate["full_timeout_cost_plus_overhead_usd"],
            n_requests=10,
        )
        t0 = time.monotonic()
        try:
            res = run_phase2c1_stage2_table_worker.remote(proto_bytes, proto_p.name, tid, add_bytes, add_name)
            _write_artifacts(t_dir, res["artifacts"])
            wall_s = time.monotonic() - t0
            est_usd = wall_s * A10_RATE
            finalize_v3_job(
                _ledger_path(), job_id=jid, status="completed", wall_seconds=wall_s, est_wall_usd=est_usd, dest_dir=str(t_dir)
            )
            rec = _reconcile_live_billing(f"phase2c1_{tid}")
            ss = json.loads((t_dir / "shard_summary.json").read_text(encoding="utf-8"))
            obs_out_tokens += int(ss.get("total_output_tokens", 0))
            obs_cells_done += int(ss.get("n_stage2_cells", 10))
            cost_receipts.append(
                {
                    "shard": tid,
                    "wall_seconds": round(wall_s, 2),
                    "subprocess_seconds": res["subprocess_seconds"],
                    "est_usd": round(est_usd, 4),
                    "total_output_tokens": ss.get("total_output_tokens"),
                    "promo_rem_usd": rec["verified_remaining_promo_usd"],
                }
            )
            print(
                f"  [{tid}] DONE wall={wall_s:.1f}s est=${est_usd:.3f} out_toks={ss.get('total_output_tokens')} "
                f"promo_rem=${rec['verified_remaining_promo_usd']:.4f}",
                flush=True,
            )
        except BaseException as exc:
            wall_s = time.monotonic() - t0
            finalize_v3_job(
                _ledger_path(),
                job_id=jid,
                status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                wall_seconds=wall_s,
                est_wall_usd=wall_s * A10_RATE,
                dest_dir=str(t_dir),
                error=f"{type(exc).__name__}: {exc}",
            )
            raise

    # 3. Assemble & strictly verify all 32 probes + 40 eval cells via local .venv Python
    receipts_p = out_p / "modal_cost_receipts.json"
    receipts_p.parent.mkdir(parents=True, exist_ok=True)
    receipts_p.write_text(json.dumps(cost_receipts, indent=2) + "\n", encoding="utf-8")
    asm_cmd = [
        str(ROOT / ".venv/bin/python"),
        str(ROOT / "scripts/run_retrieval_v3_phase2c1_eval.py"),
        "--assemble-shards",
        "--shards-root",
        str(shards_root),
        "--protocol",
        str(proto_p),
        "--out-dir",
        str(out_p),
        "--device",
        "cuda",
        "--modal-receipts-json",
        str(receipts_p),
    ]
    if add_p is not None:
        asm_cmd.extend(["--addendum", str(add_p)])
    subprocess.run(asm_cmd, check=True)
