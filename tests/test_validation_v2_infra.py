"""Recovery, shard-merge integrity, QA stratification, and cap-view boundary tests (Mac-2c)."""

from __future__ import annotations

import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from lfm3_lc.cap_views import slice_generated_token_ids_for_cap, verify_cap_view_equivalence  # noqa: E402
from lfm3_lc.modal_budget import (  # noqa: E402
    MODAL_JOB_TIMEOUT_SECONDS,
    append_modal_ledger_entry,
    check_modal_budget_for_next_shard,
    finalize_modal_job_entry,
    record_billing_reconciliation,
    record_modal_job_start,
)
from lfm3_lc.provenance import sha256_file, sha256_text  # noqa: E402
from lfm3_lc.qa_stratification import build_v2_qa_allocation  # noqa: E402
from scripts.runpod_watchdog import (  # noqa: E402
    arm_independent_watchdog,
    check_shard_fits_deadline,
    compute_runpod_budget_envelope,
    render_independent_watchdog_script,
    verify_armed_watchdog,
)
from scripts.validation_manifest import create_balanced_shards, merge_verified_shards  # noqa: E402


class _DummyTokenizer:
    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return " ".join(str(i) for i in ids)


def _make_fake_dataset(ds_dir: Path, n_per_task: int = 2) -> None:
    ds_dir.mkdir(parents=True, exist_ok=True)
    items = []
    prompts = []
    for task in ("niah_single_1", "qa_1"):
        for idx in range(n_per_task):
            iid = f"ruler_v2_test_131072_{task}_{idx:04d}"
            ptxt = f"Prompt for {iid}"
            ph = sha256_text(ptxt)
            items.append(
                {
                    "item_id": iid,
                    "partition": "dev",
                    "study_id": "v2_screen",
                    "role": "primary",
                    "suite": "official_ruler",
                    "task": task,
                    "family": "niah" if task.startswith("niah") else "qa",
                    "metric": "string_match_all" if task.startswith("niah") else "string_match_part",
                    "max_seq_length": 131072,
                    "index": idx,
                    "references": ["42"],
                    "prompt_sha256": ph,
                }
            )
            prompts.append({"item_id": iid, "prompt_sha256": ph, "prompt": ptxt})

    mp = ds_dir / "items_manifest.jsonl"
    pp = ds_dir / "prompts.jsonl.gz"
    mp.write_text("\n".join(json.dumps(x) for x in items) + "\n")
    with gzip.open(pp, "wt", encoding="utf-8") as fh:
        for p in prompts:
            fh.write(json.dumps(p) + "\n")
    meta = {
        "partition": "dev",
        "study_id": "v2_screen",
        "role": "primary",
        "max_seq_length": 131072,
        "num_samples_per_task": n_per_task,
        "total_items": len(items),
        "tasks": ["niah_single_1", "qa_1"],
        "official_ruler_commit": "db43f92ff634bbce1c33d1fb15858aec4bba509a",
        "items_manifest_sha256": sha256_file(mp),
        "prompts_gz_sha256": sha256_file(pp),
    }
    (ds_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def _write_fake_arm(
    arm_dir: Path,
    shard: dict,
    *,
    arm: str,
    seed: int = 42,
    cap: int = 512,
    gpu_name: str = "NVIDIA L4",
    corrupt_prompt: bool = False,
    bad_seed: bool = False,
    duplicate_row: bool = False,
    tamper_hash: bool = False,
) -> None:
    (arm_dir / "raw").mkdir(parents=True, exist_ok=True)
    resp_rows = []
    grad_rows = []
    exp_layers = {"2": 1, "6": 1, "10": 1, "14": 1, "18": 1, "22": 1} if arm == "scaled" else None
    for iid in shard["item_ids"]:
        ph = "deadbeef" if corrupt_prompt else shard["item_prompt_hashes"][iid]
        task = "niah_single_1" if "niah_single_1" in iid else "qa_1"
        row_seed = 999999 if bad_seed else (seed + 17)
        resp_rows.append(
            {
                "item_id": iid,
                "task": task,
                "family": "niah" if task.startswith("niah") else "qa",
                "partition": "dev",
                "prompt_sha256": ph,
                "provenance_binding_sha256": "bind123",
                "infrastructure_error": None,
                "seed_used": row_seed,
                "hook_call_counts": exp_layers,
                "input_tokens": 130000,
                "output_tokens": 5,
                "raw_generation": "42",
                "stop_reason": "eos",
                "hit_cap": False,
                "prefill_seconds": 30.0,
                "decode_tok_per_s": 25.0,
                "total_seconds": 30.2,
                "memory_measurements": {"cuda_peak_allocated_mb": 8500.0, "cuda_peak_reserved_mb": 21800.0, "process_peak_rss_mb": 2000.0},
            }
        )
        grad_rows.append(
            {
                "item_id": iid,
                "task": task,
                "family": "niah" if task.startswith("niah") else "qa",
                "metric": "string_match_all" if task.startswith("niah") else "string_match_part",
                "references": ["42"],
                "scoring_policy_id": "ruler_official_final_text_v1",
                "official_score": 1.0,
                "strict_completion_score": 1.0,
                "opened_think": False,
                "closed_think": True,
                "spurious_think_tag": False,
                "has_repetition": False,
                "think_chars": 0,
                "final_chars": 2,
                "final_text_preview": "42",
            }
        )
    if duplicate_row:
        resp_rows.append(dict(resp_rows[0]))
        grad_rows.append(dict(grad_rows[0]))

    rp = arm_dir / "raw/responses.jsonl"
    gp = arm_dir / "raw/graded.jsonl"
    rp.write_text("\n".join(json.dumps(r) for r in resp_rows) + "\n")
    gp.write_text("\n".join(json.dumps(g) for g in grad_rows) + "\n")
    r_sha = "000000" if tamper_hash else sha256_file(rp)
    g_sha = sha256_file(gp)
    binding = {
        "checkpoint_fingerprint": "877972c76376710f377f06b5",
        "seed": seed,
        "max_new_tokens": cap,
        "intervention_mode": "global_logit_scale" if arm == "scaled" else "none",
        "execution_identity": {"device": "cuda", "cuda_gpu": {"gpu_name": gpu_name}},
    }
    (arm_dir / "run_manifest.json").write_text(json.dumps({"binding": binding}))
    (arm_dir / "summary.json").write_text(
        json.dumps(
            {
                "binding": binding,
                "binding_sha256": "bind123",
                "responses_jsonl_sha256": r_sha,
                "graded_jsonl_sha256": g_sha,
                "macro_official_score_pct": 100.0,
                "macro_strict_completion_pct": 100.0,
            }
        )
    )


class ValidationV2InfraTests(unittest.TestCase):
    def test_shard_merge_recovery_and_failure_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            ds = t / "ds"
            _make_fake_dataset(ds, n_per_task=2)
            sh_dir = t / "shards"
            sh_manifest = create_balanced_shards(
                dataset_dir=ds,
                out_dir=sh_dir,
                stage="test_stage",
                pairs_per_task_per_shard=1,
                seed=42,
                cap=512,
            )
            self.assertEqual(sh_manifest["n_shards"], 2)
            # Alternating arm order verified
            self.assertEqual(sh_manifest["shards"][0]["arm_order"], ["baseline", "scaled"])
            self.assertEqual(sh_manifest["shards"][1]["arm_order"], ["scaled", "baseline"])
            sm_path = sh_dir / "shards_manifest.json"

            # 1. Dropped shard rejected
            res_dir = t / "res_dropped"
            _write_fake_arm(res_dir / "shard_000/baseline", sh_manifest["shards"][0], arm="baseline")
            _write_fake_arm(res_dir / "shard_000/scaled", sh_manifest["shards"][0], arm="scaled")
            with self.assertRaises(FileNotFoundError):
                merge_verified_shards(shards_manifest_path=sm_path, results_stage_dir=res_dir, merged_out_dir=t / "m1")

            # 2. Corrupt prompt rejected
            res_cp = t / "res_cp"
            for sh in sh_manifest["shards"]:
                _write_fake_arm(res_cp / sh["shard_id"] / "baseline", sh, arm="baseline", corrupt_prompt=(sh["shard_id"] == "shard_001"))
                _write_fake_arm(res_cp / sh["shard_id"] / "scaled", sh, arm="scaled")
            with self.assertRaises(ValueError):
                merge_verified_shards(shards_manifest_path=sm_path, results_stage_dir=res_cp, merged_out_dir=t / "m2")

            # 3. Mismatched seed across arms rejected
            res_seed = t / "res_seed"
            for sh in sh_manifest["shards"]:
                _write_fake_arm(res_seed / sh["shard_id"] / "baseline", sh, arm="baseline")
                _write_fake_arm(res_seed / sh["shard_id"] / "scaled", sh, arm="scaled", bad_seed=(sh["shard_id"] == "shard_000"))
            with self.assertRaises(ValueError):
                merge_verified_shards(shards_manifest_path=sm_path, results_stage_dir=res_seed, merged_out_dir=t / "m3")

            # 4. Duplicate row rejected
            res_dup = t / "res_dup"
            for sh in sh_manifest["shards"]:
                _write_fake_arm(res_dup / sh["shard_id"] / "baseline", sh, arm="baseline", duplicate_row=(sh["shard_id"] == "shard_000"))
                _write_fake_arm(res_dup / sh["shard_id"] / "scaled", sh, arm="scaled")
            with self.assertRaises(ValueError):
                merge_verified_shards(shards_manifest_path=sm_path, results_stage_dir=res_dup, merged_out_dir=t / "m4")

            # 5. Interrupted/tampered upload hash rejected
            res_tamper = t / "res_tamper"
            for sh in sh_manifest["shards"]:
                _write_fake_arm(res_tamper / sh["shard_id"] / "baseline", sh, arm="baseline", tamper_hash=(sh["shard_id"] == "shard_001"))
                _write_fake_arm(res_tamper / sh["shard_id"] / "scaled", sh, arm="scaled")
            with self.assertRaises(ValueError):
                merge_verified_shards(shards_manifest_path=sm_path, results_stage_dir=res_tamper, merged_out_dir=t / "m5")

            # 6. Attempt recovery: failed attempt_01 preserved, verified attempt_02 selected cleanly!
            res_ok = t / "res_ok"
            _write_fake_arm(res_ok / "shard_000/attempt_01/baseline", sh_manifest["shards"][0], arm="baseline", tamper_hash=True)
            _write_fake_arm(res_ok / "shard_000/attempt_02/baseline", sh_manifest["shards"][0], arm="baseline")
            _write_fake_arm(res_ok / "shard_000/attempt_02/scaled", sh_manifest["shards"][0], arm="scaled")
            _write_fake_arm(res_ok / "shard_001/baseline", sh_manifest["shards"][1], arm="baseline")
            _write_fake_arm(res_ok / "shard_001/scaled", sh_manifest["shards"][1], arm="scaled")
            merged = merge_verified_shards(shards_manifest_path=sm_path, results_stage_dir=res_ok, merged_out_dir=t / "merged_ok")
            self.assertEqual(merged["n_pairs"], 4)
            self.assertTrue((res_ok / "shard_000/attempt_01/baseline/summary.json").exists())
            self.assertIn("attempt_02", merged["selected_attempts"]["shard_000"])

    def test_cap_view_boundary_semantics(self) -> None:
        tok = _DummyTokenizer()
        # Prefix of EXACTLY cap length counts as capped (matching runner.py)
        s_exact = slice_generated_token_ids_for_cap(
            generated_token_ids=list(range(512)),
            source_stop_reason="eos",
            target_cap=512,
            tokenizer=tok,
        )
        self.assertTrue(s_exact["hit_cap"])
        self.assertEqual(s_exact["stop_reason"], "length")
        self.assertEqual(s_exact["output_tokens"], 512)

        # Strictly shorter than cap preserves early EOS
        s_short = slice_generated_token_ids_for_cap(
            generated_token_ids=list(range(511)),
            source_stop_reason="eos",
            target_cap=512,
            tokenizer=tok,
        )
        self.assertFalse(s_short["hit_cap"])
        self.assertEqual(s_short["stop_reason"], "eos")
        self.assertEqual(s_short["output_tokens"], 511)

    def test_v2_qa_allocation_reproducibility_and_disjointness(self) -> None:
        if not (ROOT / "third_party/RULER/scripts/data/synthetic/json/squad.json").exists():
            self.skipTest("Local RULER QA JSONs not present")
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "a1.json"
            p2 = Path(tmp) / "a2.json"
            a1 = build_v2_qa_allocation(repo_root=ROOT, out_path=p1, seed=20261214)
            a2 = build_v2_qa_allocation(repo_root=ROOT, out_path=p2, seed=20261214)
            self.assertEqual(a1["qa_1_squad"]["splits"], a2["qa_1_squad"]["splits"])
            self.assertEqual(a1["qa_2_hotpotqa"]["splits"], a2["qa_2_hotpotqa"]["splits"])
            self.assertEqual(a1["qa_1_squad"]["overlap_checks"]["v1_source_group_overlap"], 0)
            self.assertEqual(a1["qa_1_squad"]["overlap_checks"]["cross_split_source_group_overlap"], 0)
            self.assertGreaterEqual(a1["qa_1_squad"]["summaries"]["v2_confirm"]["n_distinct_source_groups"], 20)
            self.assertGreaterEqual(a1["qa_1_squad"]["summaries"]["v2_cap_dev"]["n_distinct_source_groups"], 5)

    def test_modal_persistent_cumulative_budget_and_next_shard_refusal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "modal_ledger.json"
            # Simulate prior completed shards persisting across script restarts
            append_modal_ledger_entry(lp, {"shard_id": "s0", "cap": 4096, "n_pairs": 7, "wall_seconds": 900.0, "est_wall_usd": 1.60})
            # Restart check: cumulative $1.60 + projected next shard (~$0.35) vs $2.00 stage ceiling -> allowed
            g1 = check_modal_budget_for_next_shard(lp, n_pairs=7, cap=4096, stage_cumulative_limit_usd=2.0, verified_remaining_promo_usd=25.0)
            self.assertEqual(g1["cumulative_spent_usd"], 1.60)
            self.assertTrue(g1["allowed"])
            # Now add another $0.25 -> cumulative $1.85 + projected ~$0.32 = $2.17 > $2.00 -> REFUSED!
            append_modal_ledger_entry(lp, {"shard_id": "s1", "cap": 4096, "n_pairs": 7, "wall_seconds": 900.0, "est_wall_usd": 0.25})
            g2 = check_modal_budget_for_next_shard(lp, n_pairs=7, cap=4096, stage_cumulative_limit_usd=2.0, verified_remaining_promo_usd=25.0)
            self.assertFalse(g2["allowed"])
            # Promo safety reserve check: remaining promo $5.00 - $4.00 reserve = $1.00 global ceiling < $1.85 spent -> REFUSED!
            g3 = check_modal_budget_for_next_shard(lp, n_pairs=1, cap=512, stage_cumulative_limit_usd=20.0, verified_remaining_promo_usd=5.0)
            self.assertEqual(g3["global_additional_ceiling_usd"], 1.0)
            self.assertFalse(g3["allowed"])

    def test_modal_latest_verified_balance_failed_jobs_and_timeout_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            lp = Path(tmp) / "modal_ledger.json"
            # 1. Fail closed when no verified promo balance exists (no hardcoded 29.69 default!)
            with self.assertRaises(ValueError):
                check_modal_budget_for_next_shard(lp, n_pairs=1, cap=512, stage_cumulative_limit_usd=10.0)

            # 2. Record initial completed spend + billing reconciliation
            append_modal_ledger_entry(lp, {"shard_id": "s0", "cap": 512, "n_pairs": 6, "wall_seconds": 540.0, "est_wall_usd": 0.15})
            record_billing_reconciliation(
                lp,
                stage="after_s0",
                monthly_total_billed_usd=0.45,
                v2_billed_usd=0.15,
                verified_remaining_promo_usd=5.20,
            )
            # Latest verified balance = $5.20 -> spendable above $4 reserve = $1.20
            g_ok = check_modal_budget_for_next_shard(lp, n_pairs=6, cap=512, stage_cumulative_limit_usd=10.0)
            self.assertEqual(g_ok["verified_remaining_promo_usd"], 5.20)
            self.assertIn("billing_reconciliations", g_ok["balance_source"])
            self.assertTrue(g_ok["allowed"])

            # 3. Orphaned in_progress job reserves projected spend across crashes
            jid_orphan, _ = record_modal_job_start(
                lp,
                stage="screen",
                shard_id="s1",
                cap=512,
                seed=42,
                n_pairs=6,
                arm_order=["baseline", "scaled"],
                projected_est_usd=0.60,
            )
            # 4. Failed and interrupted GPU jobs record actual elapsed burn
            jid_fail, _ = record_modal_job_start(
                lp,
                stage="screen",
                shard_id="s2",
                cap=512,
                seed=42,
                n_pairs=6,
                arm_order=["baseline", "scaled"],
                projected_est_usd=0.30,
            )
            finalize_modal_job_entry(
                lp,
                job_id=jid_fail,
                status="failed",
                wall_seconds=900.0,
                est_wall_usd=0.25,
                error="RuntimeError: CUDA OOM",
            )
            jid_int, _ = record_modal_job_start(
                lp,
                stage="screen",
                shard_id="s3",
                cap=512,
                seed=42,
                n_pairs=6,
                arm_order=["baseline", "scaled"],
                projected_est_usd=0.30,
            )
            finalize_modal_job_entry(
                lp,
                job_id=jid_int,
                status="interrupted",
                wall_seconds=700.0,
                est_wall_usd=0.20,
                error="KeyboardInterrupt",
            )
            # Total cumulative = 0.15 (completed) + 0.60 (orphaned in_progress) + 0.25 (failed) + 0.20 (interrupted) = 1.20
            # Unreconciled since sync = 1.20 - 0.15 = 1.05 -> remaining promo spendable = 5.20 - 4.00 - 1.05 = 0.15
            # Next 6-pair shard (~$0.20 projected) MUST BE REFUSED!
            g_refuse = check_modal_budget_for_next_shard(lp, n_pairs=6, cap=512, stage_cumulative_limit_usd=10.0)
            self.assertAlmostEqual(g_refuse["cumulative_spent_usd"], 1.20, places=3)
            self.assertAlmostEqual(g_refuse["unreconciled_since_sync_usd"], 1.05, places=3)
            self.assertAlmostEqual(g_refuse["remaining_promo_spendable_usd"], 0.15, places=3)
            self.assertFalse(g_refuse["allowed"])
            self.assertEqual(g_refuse["spend_breakdown_usd"]["counts"]["in_progress"], 1)
            self.assertEqual(g_refuse["spend_breakdown_usd"]["counts"]["failed"], 1)
            self.assertEqual(g_refuse["spend_breakdown_usd"]["counts"]["interrupted"], 1)

            # 5. Reconciled Modal container timeout = 1800s rejects oversized shards when enforce_timeout_fit=True
            self.assertEqual(MODAL_JOB_TIMEOUT_SECONDS, 1800)
            mv_src = (ROOT / "scripts/modal_validation.py").read_text(encoding="utf-8")
            self.assertIn("MODAL_JOB_TIMEOUT_SECONDS = 1800", mv_src)
            self.assertIn("timeout=MODAL_JOB_TIMEOUT_SECONDS", mv_src)
            self.assertNotIn("29.69", mv_src)
            g_timeout = check_modal_budget_for_next_shard(
                lp,
                n_pairs=25,
                cap=4096,
                stage_cumulative_limit_usd=20.0,
                verified_remaining_promo_usd=29.0,
                enforce_timeout_fit=True,
            )
            self.assertFalse(g_timeout["timeout_fits"])
            self.assertFalse(g_timeout["allowed"])

    def test_runpod_launcher_refuses_without_armed_and_verified_watchdog(self) -> None:
        import os
        import signal
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            ledger_p = t / "runpod_ledger.json"
            ledger_p.write_text(
                json.dumps(
                    {
                        "policy": {
                            "funded_prepaid_usd": 8.0,
                            "owner_confirmed_top_up_usd": 0.0,
                            "absolute_ceiling_usd": 18.0,
                            "reserve_usd": 2.0,
                        },
                        "cumulative_study_cost_usd": 0.0,
                        "unposted_charges_usd": 0.0,
                    }
                )
            )
            receipt_p = t / "watchdog_receipt.json"
            script_p = t / "watchdog.sh"
            log_p = t / "watchdog.log"
            base_env = {
                **os.environ,
                "RUNPOD_LEDGER": str(ledger_p),
                "RUNPOD_WATCHDOG_RECEIPT": str(receipt_p),
                "RUNPOD_WATCHDOG_SCRIPT": str(script_p),
                "RUNPOD_WATCHDOG_LOG": str(log_p),
                "RUNPOD_POD_ID": "pod_unit_test_01",
                "RUNPOD_API_KEY": "fake_test_key_never_called",
            }

            # 1. Without armed watchdog, `smoke`, `setup`, and `shard` ALL refuse immediately (exit 2)
            for subcmd in (["smoke"], ["setup"], ["shard", "m.json", "shard_000", "512", "42"]):
                proc = subprocess.run(
                    ["bash", str(ROOT / "scripts/runpod_validation.sh"), *subcmd],
                    env=base_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 2, f"{subcmd} should refuse without watchdog: {proc.stderr}")
                self.assertIn("REFUSED", proc.stderr)

            # 2. Arm a live independent watchdog and verify live PID, pod mismatch, and dead PID rejection
            wd_pid = None
            old_pod = os.environ.get("RUNPOD_POD_ID")
            old_key = os.environ.get("RUNPOD_API_KEY")
            try:
                os.environ["RUNPOD_POD_ID"] = "pod_unit_test_01"
                os.environ["RUNPOD_API_KEY"] = "fake_test_key_never_called"
                armed = arm_independent_watchdog(
                    ledger_path=ledger_p,
                    current_available_balance_usd=8.0,
                    all_in_usd_per_hr=0.72,
                    watchdog_script_path=script_p,
                    receipt_path=receipt_p,
                    log_path=log_p,
                )
                wd_pid = armed["receipt"]["watchdog_pid"]
                self.assertTrue(armed["verification"]["verified"])

                # verify-watchdog CLI succeeds while alive
                p_ver = subprocess.run(
                    ["bash", str(ROOT / "scripts/runpod_validation.sh"), "verify-watchdog", "60"],
                    env=base_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(p_ver.returncode, 0, p_ver.stdout + p_ver.stderr)

                # Wrong RUNPOD_POD_ID fails verification
                v_wrong_pod = verify_armed_watchdog(receipt_p, expected_pod_id="pod_different_99")
                self.assertFalse(v_wrong_pod["verified"])

                # Kill the watchdog process -> verification and launcher MUST now refuse!
                os.killpg(os.getpgid(wd_pid), signal.SIGTERM)
                import time

                time.sleep(0.2)
                p_after_kill = subprocess.run(
                    ["bash", str(ROOT / "scripts/runpod_validation.sh"), "smoke"],
                    env=base_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(p_after_kill.returncode, 2)
                self.assertIn("REFUSED", p_after_kill.stderr)
                wd_pid = None
            finally:
                if wd_pid is not None:
                    try:
                        os.killpg(os.getpgid(wd_pid), signal.SIGTERM)
                    except OSError:
                        pass
                if old_pod is None:
                    os.environ.pop("RUNPOD_POD_ID", None)
                else:
                    os.environ["RUNPOD_POD_ID"] = old_pod
                if old_key is None:
                    os.environ.pop("RUNPOD_API_KEY", None)
                else:
                    os.environ["RUNPOD_API_KEY"] = old_key

    def test_runpod_watchdog_hard_deadline_and_reserve(self) -> None:
        ledger = {
            "policy": {"funded_prepaid_usd": 8.0, "owner_confirmed_top_up_usd": 0.0, "absolute_ceiling_usd": 18.0, "reserve_usd": 2.0},
            "cumulative_study_cost_usd": 1.5,
            "unposted_charges_usd": 0.5,
        }
        # min(8.0 - 1.5, 6.5) - 0.5 - 2.0 = 4.00 working USD
        env = compute_runpod_budget_envelope(ledger, current_available_balance_usd=6.5, all_in_usd_per_hr=0.72, fixed_overhead_usd=0.05)
        self.assertAlmostEqual(env["remaining_working_usd"], 4.0, places=3)
        self.assertTrue(env["can_provision"])
        # Shard exceeding deadline rejected
        fit_bad = check_shard_fits_deadline(envelope=env, projected_shard_seconds=env["max_runtime_seconds"] + 100)
        self.assertFalse(fit_bad["fits_hard_deadline"])
        fit_ok = check_shard_fits_deadline(envelope=env, projected_shard_seconds=1200)
        self.assertTrue(fit_ok["fits_hard_deadline"])
        # Watchdog script contains hard deadline sleep and runpodctl remove pod
        wd = render_independent_watchdog_script(env["max_runtime_seconds"])
        self.assertIn("runpodctl remove pod", wd)
        self.assertIn(f"DEADLINE_SECS={env['max_runtime_seconds']}", wd)

    def test_cap_view_equivalence_requires_both_early_eos_and_truncation(self) -> None:
        tok = _DummyTokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            # Case A: ONLY early-EOS items (no truncation at 512) -> MUST FAIL coverage check!
            ldir = t / "long_a"
            sdir = t / "short_a"
            for d in (ldir, sdir):
                (d / "raw").mkdir(parents=True)
                (d / "raw/responses.jsonl").write_text(
                    json.dumps({"item_id": "i1", "generated_token_ids": [1, 2, 3], "raw_generation": "1 2 3", "stop_reason": "eos", "hit_cap": False}) + "\n"
                )
                (d / "raw/graded.jsonl").write_text(
                    json.dumps({"item_id": "i1", "task": "niah_single_1", "references": ["1"]}) + "\n"
                )
            res_no_trunc = verify_cap_view_equivalence(long_run_dir=ldir, direct_short_run_dir=sdir, target_cap=512, tokenizer=tok)
            self.assertFalse(res_no_trunc["coverage_satisfied"])
            self.assertFalse(res_no_trunc["exact_equivalence_verified"])
            self.assertIn("no_truncated_items_at_cap_512", res_no_trunc["missing_coverage"])

            # Case B: BOTH early-EOS AND actual truncation at 512 with exact prefix/text/stop/scores -> PASSES!
            long_ids = list(range(600))
            short_ids = list(range(512))
            (ldir / "raw/responses.jsonl").write_text(
                json.dumps({"item_id": "i1", "generated_token_ids": [42], "raw_generation": "42", "stop_reason": "eos", "hit_cap": False}) + "\n"
                + json.dumps({"item_id": "i2", "generated_token_ids": long_ids, "raw_generation": tok.decode(long_ids), "stop_reason": "eos", "hit_cap": False}) + "\n"
            )
            (sdir / "raw/responses.jsonl").write_text(
                json.dumps({"item_id": "i1", "generated_token_ids": [42], "raw_generation": "42", "stop_reason": "eos", "hit_cap": False}) + "\n"
                + json.dumps({"item_id": "i2", "generated_token_ids": short_ids, "raw_generation": tok.decode(short_ids), "stop_reason": "length", "hit_cap": True}) + "\n"
            )
            for d in (ldir, sdir):
                (d / "raw/graded.jsonl").write_text(
                    json.dumps({"item_id": "i1", "task": "niah_single_1", "references": ["42"]}) + "\n"
                    + json.dumps({"item_id": "i2", "task": "niah_single_1", "references": ["42"]}) + "\n"
                )
            res_both = verify_cap_view_equivalence(long_run_dir=ldir, direct_short_run_dir=sdir, target_cap=512, tokenizer=tok)
            self.assertTrue(res_both["coverage_satisfied"])
            self.assertTrue(res_both["exact_equivalence_verified"])
            self.assertEqual(res_both["n_early_eos"], 1)
            self.assertEqual(res_both["n_truncated"], 1)


if __name__ == "__main__":
    unittest.main()
