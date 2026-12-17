# Phase 2C-2 follow-up | 16 December 2026

**CONTROLS_INCONCLUSIVE.** The original stopped attempt remains invalid. This [separately frozen follow-up](../../../protocols/retrieval_v3_phase2c2_followup.md) combined all 16 ungraded records with exactly 16 new generations. All 32 records verified. The model and graders stayed fixed. 129 tests passed.

## Dense retrieval

The unmodified baseline scored **0/8** and prefill selection **7/8**. Seven wins, zero losses and one tie give +87.5 percentage points (descriptive whole-table bootstrap 95% interval +62.5 to +100, 10,000 draws, seed 42). Table gains were +2, +2, +2 and +1. Only t003 q1 missed under selection. Dense caps fell from two to zero. The selector retained both target records in all eight prompts. It reduced average input from 63,964 to 4,521 tokens, changing length, distance and competition together. This four-table screen cannot establish a mechanism or generalization.

## Why the controls are inconclusive

Both arms scored 0/8 under the strict whole-response rule, below the required six baseline successes. Eight ties, no wins or losses, 0 pp difference (stratified bootstrap interval 0 to 0, exact McNemar p=1). This floor prevents assessment of regressions.

A [post hoc check](../../../results/retrieval_v3/phase2c2_followup/posthoc_controls.json) found that both arms ended with the exact correct answer after `</think>` on all four account lookups and both frequency tasks. The configured thinking flag was off, but the responses still included preceding text. Both tracking examples hit the 4,096-token cap in both arms. The suffix check gives 6/8 per arm and does not change the decision. Validate the answer boundaries on separate controls before any confirmation.

## Resources

| All 16 inputs per arm | Baseline | Selection |
| --- | ---: | ---: |
| Mean end-to-end s | 43.97 | 19.27 |
| Mean prefill s | 5.16 | 0.60 |
| Selector s | 0 | 0.021 |
| Decode ms/token | 24.25 | 24.11 |
| Peak CUDA allocated / reserved MiB | 5423 / 7828 | 3863 / 4104 |

Mean latency fell 56% and peak allocation 29%. Shorter responses contributed to the latency gain. Lookup took 356.48 s and long controls 306.63 s. Modal confirmed shutdown and zero containers. The follow-up posted $0.22728622, bringing both attempts to $0.38573105 promotional and $0 cash. Including the $0.0734 workspace holdback gives $0.4592 rounded up against $0.75.

[Pairs](pairs.csv) · [Summary](../../../results/retrieval_v3/phase2c2_followup/analysis_summary.json) · [Billing](../../../results/retrieval_v3/phase2c2_followup/billing_reconciliation.json)

Stopped for owner review. No confirmation, deployment or training.
