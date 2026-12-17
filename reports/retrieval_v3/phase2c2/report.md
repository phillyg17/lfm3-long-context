# Phase 2C-2 | Context selection before prefill

**16 December 2026 · INVALID_OR_INCOMPLETE · Stopped before shard 1**

The timing pilot passed and the first shard exported 16 of 32 planned evaluation generations. The next shard needed a projected **1,029.59 seconds** against the frozen **820-second** limit. Modal never received a request for that shard. The [protocol](../../../protocols/retrieval_v3_phase2c2.md) requires both shards before grading, so there is no accuracy comparison, winner, confirmation decision or evidence for training. The missing observations are not scored as errors.

[Operational summary](../../../results/retrieval_v3/phase2c2/analysis_summary.json) · [Per-cell timings](operations.csv) · [Stop record](../../../results/retrieval_v3/phase2c2/halt.json) · [Billing](../../../results/retrieval_v3/phase2c2/billing_reconciliation.json)

## What the screen tested

A fixed selector looks for distinctive sequences of six question tokens in blocks of body text. On a unique strong match, it retains the winning block, adjacent blocks and the beginning and end. Otherwise it passes the prompt through unchanged. It uses no UUID parser, model hooks or answer labels. Both arms use the same unmodified LFM3-1.7B BF16 SDPA model and paired seeds. This changes effective length, competing content and distance together.

Four fresh 1,120-row tables used seeds 323100–323103 with two queries per table. The input audit confirmed both queried and alternate records survived selection on all eight prompts. The numeric and first-row controls exercised selection. Tracking and word frequency tested bypass. The first unscored data preparation used 16-digit account keys, which never triggered selection. They were lengthened to 33 digits before the freeze. No model answers informed that change.

## Why execution stopped

The pilot measured speed on separate dense and tracking examples, with a 128-token cap. It verified that the selector triggered on dense text and reproduced identical bypass tokens for tracking. It could not measure long output tails. I set the initial control forecast at 192 tokens per response, which materially underestimated these tasks.

| Shard 0 condition | Baseline output tokens | Window output tokens |
| --- | ---: | ---: |
| Four dense queries, mean | 468.5 | 21.5 |
| Numeric lookup | 129 | 103 |
| First-row lookup | 73 | 131 |
| Register tracking | 4,096 | 4,096 |
| Frequent word | 1,713 | 1,713 |
| Four controls, mean | 1,502.75 | 1,510.75 |

Both tracking outputs hit the cap. On tracking and frequency the two arms generated identical token sequences. The dense responses were shorter than the planning estimate, but the locked calculation retained its 1,250-token floor for each dense arm. Controls rose to their observed arm means. The first shard took 397.20 seconds on the launcher clock. The second-shard forecast is deliberately conservative and does not claim that a timeout actually occurred.

| Remaining work | Seconds |
| --- | ---: |
| Dense baseline | 199.000 |
| Dense window | 167.000 |
| Control baseline | 198.341 |
| Control window | 199.333 |
| Startup, export and teardown | 60.000 |
| Total before contingency | 823.674 |
| Total including 25% contingency | **1,029.5925** |

The stop occurred at the time check. Even the estimate before contingency exceeds 820 seconds. At the verified rate the forecast including $0.02 overhead would have cost approximately $0.367. Funding alone would have fit. No timeout, token cap, forecast or schedule was changed.

## Partial runtime measurements

Times cover selection where applicable, tokenization, generation and return inside the worker. Decode time is pooled across generated tokens. These measurements describe shard 0 only. Differences in output length affect end-to-end time.

| Inputs and arm | n | Mean input | Prefill s | Decode ms/token | End-to-end s | Peak allocated / reserved MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense baseline | 4 | 63,923 | 9.21 | 24.60 | 21.03 | 5,404 / 7,828 |
| Dense window | 4 | 4,705 | 0.37 | 24.47 | 1.08 | 3,650 / 3,766 |
| Control baseline | 4 | 11,399 | 1.01 | 23.74 | 36.86 | 3,863 / 4,052 |
| Control window | 4 | 6,868 | 0.59 | 23.67 | 36.51 | 3,863 / 4,052 |
| All baseline | 8 | 37,661 | 5.11 | 23.95 | 28.94 | 5,404 / 7,828 |
| All window | 8 | 5,786 | 0.48 | 23.68 | 18.79 | 3,863 / 4,052 |

## Audit

All 125 local tests passed, including a synthetic full pipeline. The independent partial audit checked 21 pins, both worker and export receipts, all 20 input and output token records, seeds, order, caps and selection hashes. All four pilot and 16 evaluation records matched. Raw records remain in the [run directory](../../../results/retrieval_v3/phase2c2/). The other two tables and second control replicates never ran. No confirmation or training data was used.

- Protocol SHA256 `20f5cc325cb1b7cad7b93cf6b5cd1c26f33388c1bbd5c12ac374f7f44371e6c7`
- Preflight SHA256 `603971d31f26167b0d09e4f4ce58b4ae5be80675ce205e4899855f04f1e37bf1`
- [Pilot receipt](../../../results/retrieval_v3/phase2c2/pilot_receipt.json) and [shard 0 receipt](../../../results/retrieval_v3/phase2c2/shard_0_receipt.json) contain the artifact hashes.

## Cost and shutdown

The [Modal app](https://modal.com/apps/pgoeckel11/main/ap-NhUP6KxRK717Nky1TgB7Tu) stopped at 18:43:13 UTC. The [final account check](../../../results/retrieval_v3/phase2c2/account_final_sync_20261216T184940Z.json) at 18:49:40 UTC showed zero tasks and zero containers. No automatic retry, paid overage or additional shard ran.

- Modal posted $0.15844483 to the app. The monthly report increased by that exact amount. Pilot and first shard wall estimates were $0.0129 and $0.1338 before additional overhead.
- Aggregate compute increased $0.17865502. The $0.02021019 excess over the app report remains unattributed. Including the original workspace holdback, we reserved the full $0.0531 aggregate gap above itemized compute. Conservative exposure rounds up to **$0.2116 of $0.75**. Cash billed was $0.
- Including that exposure, Phase 2 and v3 remain within $1.5544 of $2.75 and $2.0788 of $8.25, respectively. The [ledger](../../../results/retrieval_v3/ledger.json) preserves the original job estimates and an appended reconciliation.

## Owner decision

Keep this attempt closed. A future screen should measure long control outputs on separate unscored prompts and split tracking and frequency work from dense retrieval when setting shard sizes. Freeze its full design before scoring. This run cannot justify LoRA.
