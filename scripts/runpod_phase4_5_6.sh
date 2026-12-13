#!/usr/bin/env bash
# Turnkey, peak-throughput RunPod CUDA BF16 runner for Phases 4, 5, and 6.
#
# Usage (on a bootstrapped RunPod RTX PRO 4500 / A100 / H100 pod):
#   bash scripts/runpod_phase4_5_6.sh phase4
#   bash scripts/runpod_phase4_5_6.sh phase5
#   bash scripts/runpod_phase4_5_6.sh phase6_prepare_confirm
#   bash scripts/runpod_phase4_5_6.sh phase6_run_confirm <WINNING_C>   # e.g. 0.10
#
# All runs use `--prefill-chunk 4096` (verified peak throughput & lowest VRAM on RTX PRO 4500)
# and immutable versioned output directories.

set -euo pipefail

STAGE="${1:-help}"
WINNING_C="${2:-0.10}"
REPO_DIR="${REPO_DIR:-/workspace/lfm3_long_context}"
MODEL_DIR="${MODEL_DIR:-$REPO_DIR/models/LFM3-1.7B}"
PY="${PY:-python3}"

cd "$REPO_DIR"

case "$STAGE" in
  phase4)
    echo "=== [Stage 1/2] Phase 3/4 Behavioral Gate C on Dense UUID Probe (16K & 64K, 80 items) ==="
    if [ ! -f data/probes/dev_dense_kv_uuid_16k_64k/dataset_meta.json ]; then
      $PY scripts/prepare_custom_probes.py \
        --family dense_kv_interference --key-style uuid --partition dev --role primary \
        --num-groups 10 --lengths 16384 65536 --density-levels 0 25 100 \
        --out-dir data/probes/dev_dense_kv_uuid_16k_64k --model-dir "$MODEL_DIR"
    fi
    $PY scripts/run_custom_probe_eval.py \
      --dataset-dir data/probes/dev_dense_kv_uuid_16k_64k \
      --out-dir results/dev/dense_kv_uuid_behav_think_off_cuda_v1 \
      --model-dir "$MODEL_DIR" --device cuda --dtype bfloat16 \
      --no-enable-thinking --max-new-tokens 128 --temperature 0.6 --top-p 0.95 --seed 42 \
      --prefill-chunk 4096

    echo "=== [Stage 2/2] Phase 4 Six-Global-Layer Telemetry & Leakage-Free Frozen-Head Patching (16K & 64K) ==="
    $PY scripts/run_mechanistic_probe.py \
      --dataset-dir data/probes/dev_dense_kv_uuid_16k_64k \
      --out-dir results/dev/dense_kv_uuid_mech_64k_cuda_v1 \
      --model-dir "$MODEL_DIR" --device cuda --dtype bfloat16 \
      --no-enable-thinking --prefill-chunk 4096 \
      --variant-type factorial --lengths 16384 65536 --max-items 60 \
      --selection-mode frozen_from_search_groups --num-search-groups 5 --top-k-heads 8 --run-patching
    ;;

  phase5)
    echo "=== Phase 5 Dev Sweep: Global-Layer Causal Attention-Logit Scaling (L0=8192, c in {0, 0.05, 0.10, 0.20}) ==="
    if [ ! -f data/ruler/dev_64k/dataset_meta.json ]; then
      $PY scripts/prepare_ruler_split.py \
        --partition dev --role primary --length 65536 --num-samples 10 \
        --tasks niah_multikey_2 niah_multikey_3 cwe qa_1 qa_2 \
        --out-dir data/ruler/dev_64k_p5
      DS64="data/ruler/dev_64k_p5"
    else
      DS64="data/ruler/dev_64k"
    fi

    # Baseline (c=0 / no_change) at matched max_new=512 on the 5 failing tasks (50 items)
    $PY scripts/run_ruler_screen.py \
      --dataset-dir "$DS64" --out-dir results/dev/p5_64k_c0_baseline_v1 \
      --model-dir "$MODEL_DIR" --device cuda --dtype bfloat16 \
      --tasks niah_multikey_2 niah_multikey_3 cwe qa_1 qa_2 --limit-per-task 10 \
      --no-enable-thinking --max-new-tokens 512 --temperature 0.6 --top-p 0.95 --seed 42 \
      --prefill-chunk 4096 --intervention-mode none

    for CVAL in 0.05 0.10 0.20; do
      TAG="${CVAL/./p}"
      $PY scripts/run_ruler_screen.py \
        --dataset-dir "$DS64" --out-dir "results/dev/p5_64k_c${TAG}_v1" \
        --model-dir "$MODEL_DIR" --device cuda --dtype bfloat16 \
        --tasks niah_multikey_2 niah_multikey_3 cwe qa_1 qa_2 --limit-per-task 10 \
        --no-enable-thinking --max-new-tokens 512 --temperature 0.6 --top-p 0.95 --seed 42 \
        --prefill-chunk 4096 --intervention-mode global_logit_scale --logit-scale-c "$CVAL" --logit-scale-l0 8192
    done

    $PY scripts/analyze_paired_comparison.py \
      --baseline-dir results/dev/p5_64k_c0_baseline_v1 \
      --candidate-dirs results/dev/p5_64k_c0p05_v1 results/dev/p5_64k_c0p10_v1 results/dev/p5_64k_c0p20_v1 \
      --out-json results/dev/p5_64k_paired_sweep_v1.json

    echo "=== Also sweep c={0.05, 0.10, 0.20} on 128K failing 5 tasks (n=10/task = 50 items) ==="
    if [ ! -f data/ruler/dev_128k/dataset_meta.json ]; then
      $PY scripts/prepare_ruler_split.py \
        --partition dev --role primary --length 131072 --num-samples 10 \
        --tasks niah_multikey_2 niah_multikey_3 cwe qa_1 qa_2 \
        --out-dir data/ruler/dev_128k_p5
      DS128="data/ruler/dev_128k_p5"
    else
      DS128="data/ruler/dev_128k"
    fi
    $PY scripts/run_ruler_screen.py \
      --dataset-dir "$DS128" --out-dir results/dev/p5_128k_c0_baseline_v1 \
      --model-dir "$MODEL_DIR" --device cuda --dtype bfloat16 \
      --tasks niah_multikey_2 niah_multikey_3 cwe qa_1 qa_2 --limit-per-task 10 \
      --no-enable-thinking --max-new-tokens 512 --temperature 0.6 --top-p 0.95 --seed 42 \
      --prefill-chunk 4096 --intervention-mode none
    for CVAL in 0.05 0.10 0.20; do
      TAG="${CVAL/./p}"
      $PY scripts/run_ruler_screen.py \
        --dataset-dir "$DS128" --out-dir "results/dev/p5_128k_c${TAG}_v1" \
        --model-dir "$MODEL_DIR" --device cuda --dtype bfloat16 \
        --tasks niah_multikey_2 niah_multikey_3 cwe qa_1 qa_2 --limit-per-task 10 \
        --no-enable-thinking --max-new-tokens 512 --temperature 0.6 --top-p 0.95 --seed 42 \
        --prefill-chunk 4096 --intervention-mode global_logit_scale --logit-scale-c "$CVAL" --logit-scale-l0 8192
    done
    $PY scripts/analyze_paired_comparison.py \
      --baseline-dir results/dev/p5_128k_c0_baseline_v1 \
      --candidate-dirs results/dev/p5_128k_c0p05_v1 results/dev/p5_128k_c0p10_v1 results/dev/p5_128k_c0p20_v1 \
      --out-json results/dev/p5_128k_paired_sweep_v1.json
    ;;

  phase6_prepare_confirm)
    echo "=== Generating Untouched Confirm Splits (DO NOT INSPECT OUTPUTS BEFORE LOCKING protocols/confirmation_v1.md) ==="
    $PY scripts/prepare_ruler_split.py \
      --partition confirm --role primary --length 65536 --num-samples 20 \
      --tasks niah_multikey_2 niah_multikey_3 cwe qa_1 qa_2 \
      --out-dir data/ruler/confirm_64k_primary
    $PY scripts/prepare_ruler_split.py \
      --partition confirm --role primary --length 131072 --num-samples 20 \
      --tasks niah_multikey_2 niah_multikey_3 cwe qa_1 qa_2 \
      --out-dir data/ruler/confirm_128k_primary
    if [ ! -f data/probes/confirm_transfer_record_16k_64k/dataset_meta.json ]; then
      $PY scripts/prepare_custom_probes.py \
        --family dense_kv_interference --key-style transfer_record --partition confirm --role transfer \
        --num-groups 10 --lengths 16384 65536 --density-levels 0 100 \
        --out-dir data/probes/confirm_transfer_record_16k_64k --model-dir "$MODEL_DIR"
    fi
    ;;

  phase6_run_confirm)
    if [ ! -f protocols/confirmation_v1.md ]; then
      echo "ERROR: protocols/confirmation_v1.md must be locked before running confirm!" >&2
      exit 1
    fi
    TAG="${WINNING_C/./p}"
    echo "=== Running Locked Phase 6 Confirmation: baseline vs global_logit_scale c=${WINNING_C} ==="
    # 1. Primary 64K confirm (5 tasks x 20 = 100 items)
    $PY scripts/run_ruler_screen.py \
      --dataset-dir data/ruler/confirm_64k_primary --out-dir results/confirm/ruler_64k_baseline_v1 \
      --model-dir "$MODEL_DIR" --device cuda --dtype bfloat16 \
      --no-enable-thinking --max-new-tokens 512 --temperature 0.6 --top-p 0.95 --seed 42 \
      --prefill-chunk 4096 --intervention-mode none
    $PY scripts/run_ruler_screen.py \
      --dataset-dir data/ruler/confirm_64k_primary --out-dir "results/confirm/ruler_64k_c${TAG}_v1" \
      --model-dir "$MODEL_DIR" --device cuda --dtype bfloat16 \
      --no-enable-thinking --max-new-tokens 512 --temperature 0.6 --top-p 0.95 --seed 42 \
      --prefill-chunk 4096 --intervention-mode global_logit_scale --logit-scale-c "$WINNING_C" --logit-scale-l0 8192
    $PY scripts/analyze_paired_comparison.py \
      --baseline-dir results/confirm/ruler_64k_baseline_v1 \
      --candidate-dirs "results/confirm/ruler_64k_c${TAG}_v1" \
      --out-json results/confirm/paired_confirm_64k_v1.json

    # 2. Primary 128K confirm (5 tasks x 20 = 100 items)
    $PY scripts/run_ruler_screen.py \
      --dataset-dir data/ruler/confirm_128k_primary --out-dir results/confirm/ruler_128k_baseline_v1 \
      --model-dir "$MODEL_DIR" --device cuda --dtype bfloat16 \
      --no-enable-thinking --max-new-tokens 512 --temperature 0.6 --top-p 0.95 --seed 42 \
      --prefill-chunk 4096 --intervention-mode none
    $PY scripts/run_ruler_screen.py \
      --dataset-dir data/ruler/confirm_128k_primary --out-dir "results/confirm/ruler_128k_c${TAG}_v1" \
      --model-dir "$MODEL_DIR" --device cuda --dtype bfloat16 \
      --no-enable-thinking --max-new-tokens 512 --temperature 0.6 --top-p 0.95 --seed 42 \
      --prefill-chunk 4096 --intervention-mode global_logit_scale --logit-scale-c "$WINNING_C" --logit-scale-l0 8192
    $PY scripts/analyze_paired_comparison.py \
      --baseline-dir results/confirm/ruler_128k_baseline_v1 \
      --candidate-dirs "results/confirm/ruler_128k_c${TAG}_v1" \
      --out-json results/confirm/paired_confirm_128k_v1.json

    # 3. Transfer A: Unseen-template dense-KV record lookup (64K)
    $PY scripts/run_custom_probe_eval.py \
      --dataset-dir data/probes/confirm_transfer_record_16k_64k \
      --out-dir results/confirm/transfer_record_baseline_v1 \
      --model-dir "$MODEL_DIR" --device cuda --dtype bfloat16 \
      --no-enable-thinking --max-new-tokens 128 --temperature 0.6 --top-p 0.95 --seed 42 \
      --prefill-chunk 4096 --intervention-mode none
    $PY scripts/run_custom_probe_eval.py \
      --dataset-dir data/probes/confirm_transfer_record_16k_64k \
      --out-dir "results/confirm/transfer_record_c${TAG}_v1" \
      --model-dir "$MODEL_DIR" --device cuda --dtype bfloat16 \
      --no-enable-thinking --max-new-tokens 128 --temperature 0.6 --top-p 0.95 --seed 42 \
      --prefill-chunk 4096 --intervention-mode global_logit_scale --logit-scale-c "$WINNING_C" --logit-scale-l0 8192
    $PY scripts/analyze_paired_comparison.py \
      --baseline-dir results/confirm/transfer_record_baseline_v1 \
      --candidate-dirs "results/confirm/transfer_record_c${TAG}_v1" \
      --cluster-by-group --out-json results/confirm/paired_transfer_record_v1.json

    # 4. Transfer B / Long-context Tool-Call Preservation (>L0=8192, ~16.9K tokens)
    $PY scripts/run_tool_preservation.py \
      --suite long_agent_tool_history --partition confirm --num-items 30 --num-history-turns 90 \
      --out-dir results/confirm/agent_history_baseline_v1 \
      --model-dir "$MODEL_DIR" --device cuda --dtype bfloat16 \
      --no-enable-thinking --max-new-tokens 256 --temperature 0.0 --seed 42 \
      --prefill-chunk 4096 --intervention-mode none
    $PY scripts/run_tool_preservation.py \
      --suite long_agent_tool_history --partition confirm --num-items 30 --num-history-turns 90 \
      --out-dir "results/confirm/agent_history_c${TAG}_v1" \
      --model-dir "$MODEL_DIR" --device cuda --dtype bfloat16 \
      --no-enable-thinking --max-new-tokens 256 --temperature 0.0 --seed 42 \
      --prefill-chunk 4096 --intervention-mode global_logit_scale --logit-scale-c "$WINNING_C" --logit-scale-l0 8192
    $PY scripts/analyze_paired_comparison.py \
      --baseline-dir results/confirm/agent_history_baseline_v1 \
      --candidate-dirs "results/confirm/agent_history_c${TAG}_v1" \
      --ni-margin 0.02 --out-json results/confirm/paired_agent_history_v1.json
    ;;

  *)
    echo "Usage: $0 {phase4|phase5|phase6_prepare_confirm|phase6_run_confirm <winning_c>}"
    exit 1
    ;;
esac
