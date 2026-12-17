# LFM3-1.7B at 64K | Matched prose control

**16 December 2026 · Valid and complete · PROSE_RETRIEVAL_PRESERVED**

Restricting global attention from the question onward left **7 of 8** prose answers correct. The fresh unhooked baseline scored **8 of 8**. The masked arm lost one answer on t001 and tied on the other three tables. Both arms reached the prespecified 7/8 threshold, with one paired loss.

The result makes the earlier body context worth investigating. The [earlier dense full mask](../phase2c1/report.md) yielded 0/8 in a study with a protocol deviation. That result serves only as context. These four reused development tables cannot establish equivalence or distinguish contributions from cache representations, convolution and sliding attention. No additional experiment is authorized.

[Item CSV](phase2c1_control_items.csv) · [Table CSV](phase2c1_control_tables.csv) · [Analysis JSON](../../../results/retrieval_v3/phase2c1_control/analysis_summary.json) · [Frozen protocol](../../../protocols/retrieval_v3_phase2c1_control.md)

![Free answer accuracy, candidate separation and output length](figures/phase2c1_control_summary.png)

## Paired answers

Each row uses the original `phase2b1_dev_64k_{table}_mid_0_{query}` prompt. A score of 1 means the frozen scorer accepted the answer. Differences are masked minus baseline. All 16 generations stayed in the denominator.

| Table | Query | Baseline | Masked | Difference | Baseline tokens | Masked tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| t000 | q1 | 1 | 1 | 0 | 23 | 74 |
| t000 | q2 | 1 | 1 | 0 | 23 | 105 |
| t001 | q1 | 1 | 0 | −1 | 22 | 181 |
| t001 | q2 | 1 | 1 | 0 | 22 | 57 |
| t002 | q1 | 1 | 1 | 0 | 24 | 92 |
| t002 | q2 | 1 | 1 | 0 | 24 | 105 |
| t003 | q1 | 1 | 1 | 0 | 24 | 75 |
| t003 | q2 | 1 | 1 | 0 | 24 | 36 |

| Table | Seed | Visible at final position under mask | Baseline | Masked | Difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| t000 | 322100 | 190 | 2/2 | 2/2 | 0 |
| t001 | 322101 | 183 | 2/2 | 1/2 | −1 |
| t002 | 322102 | 202 | 2/2 | 2/2 | 0 |
| t003 | 322103 | 192 | 2/2 | 2/2 | 0 |

There were **0 wins, 1 loss and 7 ties** for the masked arm. Both answers were correct in every tie. The net difference was **−1 answer** or −12.5 percentage points. The descriptive 95% whole-table bootstrap interval was −3 to 0 answers (−37.5 to 0 percentage points, 10,000 draws, seed 42).

**Manual reading of the single loss** (`phase2b1_dev_64k_t001_mid_0_q1__mask_prose_keep_two`). The response gave the requested value at the beginning and end. In between, it claimed sameness with a different record and quoted that record’s value. The frozen scorer classified the response as an unresolved conflict. The zero stands. A correct value appearing somewhere in a response was insufficient for credit. No manual missing-text labels were assigned.

## Candidate scores and generation behavior

A table counted as a successful switch if the model gave the requested value higher cumulative log probability on both queries. The signed gap is target minus alternate in nats. Table separation is the median across tables of the v1-minus-v2 gap on q1 minus that on q2.

| Candidate length | Switches baseline | Switches masked | Mean signed gap baseline | Mean signed gap masked | Separation baseline | Separation masked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4/4 | 3/4 | 17.058 | 6.774 | 34.949 | 13.535 |
| 2 | 4/4 | 3/4 | 17.175 | 6.800 | 35.020 | 13.560 |
| 5 | 4/4 | 3/4 | 17.182 | 6.834 | 35.046 | 13.564 |
| All | 4/4 | 3/4 | 17.183 | 6.835 | 35.047 | 13.565 |

The masked arm preferred the alternate on **t003 q1** at all four lengths, yet generated a correct free answer there. It preferred the target on **t001 q1**, the only free-answer loss. Candidate preference and free generation thus failed on different items. No candidate ties occurred.

| Mean conditional log probability | Baseline target | Baseline alternate | Masked target | Masked alternate |
| --- | ---: | ---: | ---: | ---: |
| First token | −0.000764 | −17.058382 | −5.477894 | −12.252308 |
| After first token | −0.000026 | −0.125576 | −0.000095 | −0.060186 |
| After two tokens | −0.000025 | −0.008582 | −0.000094 | −0.034641 |
| All tokens | −0.000791 | −17.183958 | −5.477989 | −12.312494 |

The suffix sums condition on the preceding candidate tokens. Most separation occurred at the first token. Each candidate used a separate copy of a fresh matched-arm cache. Free generation received no answer prefix.

| Measure | Baseline | Masked |
| --- | ---: | ---: |
| Explicit answers / unresolved conflicts | 8 / 0 | 7 / 1 |
| Exact queried-key mentions / scorer key errors | 0 / 0 | 7 / 0 |
| Target / alternate mentions | 8 / 0 | 8 / 1 |
| Output tokens, mean / median / total | 23.25 / 23.5 / 186 | 90.625 / 83.5 / 725 |
| Cap hits at 4,096 | 0 | 0 |
| Mean generation / candidate time, seconds | 9.79 / 9.01 | 11.18 / 9.08 |
| Peak generation CUDA allocated / reserved, MiB | 5,415.7 / 7,828 | 5,573.9 / 7,828 |

## Reproducibility

Both arms ran the same BF16 SDPA checkpoint on Modal A10 with 4,096-token prefill chunks, thinking off, temperature 0.6 and top-p 0.95. The order alternated by table and reversed on the second query. Paired seeds matched. Only prose went to the model. The masked arm preserved the body prefill and restricted layers 2, 6, 10, 14, 18 and 22 from question start. The original caches and absolute positions remained intact.

- All 23 draft pins verified. Rebuilding the [alignment audit](../../../results/retrieval_v3/phase2c1_control/alignment_audit.json) reproduced 10/10 pairs, all five full mask hashes and zero retained-ID mismatches. The [schedule](../../../results/retrieval_v3/phase2c1_control/schedule_16_cells.json) covered 16 unique cells.
- The [unscored pilot](../../../results/retrieval_v3/phase2c1_control/pilot/cuda_pilot_report.json) used seed 322000. Top-1 matched at prefill and all 128 decode steps. Maximum vocabulary-logit, candidate and order-reversal differences were zero. The active path fired and hooks were restored. Real-mask differences were zero across 13 convolution states, five sliding layers, six global layers and 2,305 mixed-chunk body rows. The model library logged documentation and deprecation messages for `past_key_values`. All workers exited successfully. All 23 source hashes in each worker identity matched local files. Decoding the stored token IDs reproduced all 16 responses after trimming surrounding whitespace.
- Both [original shards](../../../results/retrieval_v3/phase2c1_control/eval_modal_a10/shards/) matched the assembled files and the three receipts matched the journal. The offline analyzer and a separate direct scorer and token-sum check agreed on **16/16 grades and 64/64 gaps**. See the [verification and SHA256 inventory](../../../results/retrieval_v3/phase2c1_control/verification_20261216T180942Z.json).
- Pilot SHA256 `fe8b994d78da948ee86851a2c69c9f59dad8975152357326fe06d54aad7332bb`
- Frozen protocol SHA256 `1ca0e1738caf3f87fa12b28a3528756acdb54b1c4f4253256d47cb60af222534`
- Shared evaluation binding SHA256 `89c9ebfe55a7768376c6246b751090a9e55d7907689c98572de295a8d1af5927`

## Promotional credit and shutdown

The [final reconciliation](../../../results/retrieval_v3/phase2c1_control/billing_reconciliation.json) shows **$0.19015129 posted to promotional credits, $0 cash**, against the $0.75 ceiling. No retry, failed job or budget stop occurred. The [receipts](../../../results/retrieval_v3/phase2c1_control/eval_modal_a10/per_job_billing_receipts.json) preserve separate wall-time estimates. Modal reported the two shards together under one app.

| Job | Timeout (s) | Forecast with contingency (s) | Wall (s) | Estimated USD | Posted USD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pilot | 450 | 293.75 | 161.06 | 0.0543 | 0.05407063 |
| t000–t001 | 720 | 519.25 | 213.41 | 0.0719 | Combined below |
| t002–t003 | 720 | 519.25 | 196.79 | 0.0663 | 0.13608066 for both |
| Total | 1,890 | | 571.26 | 0.1925 | 0.19015129 |

The live A10, two CPU cores and 16 GiB rate was $1.21260/hour, rounded up to $0.0003368334/s. The three timeouts plus $0.06 overhead and the existing $0.0329 workspace holdback fit within $0.72952. The measured pilot rates gave a two-shard forecast of $0.3898 including 25% contingency and overhead. Observed first-shard lengths were below both planning means. The second gate kept those means unchanged.

The [journal](../../../results/retrieval_v3/phase2c1_control/budget_journal.json) captured a provisional $0.1814 increase at export. From [before launch](../../../results/retrieval_v3/phase2c1_control/account_prepilot_20261216T174659Z.json) to the [final sync](../../../results/retrieval_v3/phase2c1_control/account_final_sync_20261216T181341Z.json), the itemized monthly report rose from $12.95174725 to $13.14189854. Aggregate compute rose from $12.98363889 to $13.17379018. Both increases match the sum of app charges. Covered network egress was unchanged. The aggregate gap above itemized compute was $0.03288457 both times. We reserved $0.0329 throughout. No additional study charge remains pending.

The conservative journal total was $0.2254 including that holdback. The cumulative ledger estimates were $1.3428 for Phase 2 and $1.8672 for v3, including prior failed attempts. With the holdback they reach $1.3757 of $2.75 and $1.9001 of $8.25. The December Starter balance displayed $16.86, leaving $16.8271 after the holdback, above the $4 reserve.

Modal recorded the [pilot](https://modal.com/apps/pgoeckel11/main/ap-cdHMkbqdPcgxlnqHJokeGq) stopped at 17:52:33 UTC and the [evaluation](https://modal.com/apps/pgoeckel11/main/ap-vH9WvBXBAwfBrRry7cl0iR) stopped at 18:09:23 UTC. The final check at 18:13:41 UTC found zero tasks and no containers. Confirmation and training splits stayed sealed. **Stopped for owner review.**
