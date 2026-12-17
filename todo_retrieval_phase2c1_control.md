# Neon handoff | Phase 2C-1 matched prose control

**Current assignment is local preparation only.** Implement and test the paired prose control below. Return the readiness checklist in §4 and stop. No Modal deployment, GPU rental, paid job, fine-tuning, dataset search or Phase 2C-2 work is authorized by this file. The earlier $1.50 Modal authorization applied to the preceding study. Do not reuse it.

Work from `lfm3_long_context/`. Read the [corrected Phase 2C-1 report](reports/retrieval_v3/phase2c1/report.md), [reviewed summary](results/retrieval_v3/phase2c1/analysis_summary.json), [frozen parent protocol](protocols/retrieval_v3_phase2c1.md), [addendum](protocols/retrieval_v3_phase2c1_addendum_20261216_cross_gpu_l14.md) and [status §17](STATUS.md). The parent has a protocol deviation. Its completed comparisons are descriptive. Preserve the original and reviewed files, including the historical analyzer and launcher. Use new files with the stem `phase2c1_control` and separate report and result directories under `retrieval_v3/phase2c1_control/`. Keep all confirmation and training splits sealed.

## 1. One question and one comparison

**Does the same extreme restriction on global attention break retrieval even when the two targets were embedded in ordinary prose?** The dense full mask produced 0/8 correct. Historical unmasked prose scored 8/8 on another GPU. Measure both prose arms anew on the same backend. The earlier dense result is context only.

Use the original Phase 2B.1 `dev_64k` middle prose prompts, seeds 322100–322103. Each of four tables has two queries. Run two arms per prompt, for **16 free generations plus 16 two-candidate evaluations**. No new dense generations or six-layer replay.

| Arm | Body prefill | Global attention from `question_start` onward |
| --- | --- | --- |
| `baseline_unhooked` | Original `mid_0` prose | Normal inference with zero hooks |
| `mask_prose_keep_two` | Identical `mid_0` prose | Keep the exact visible token positions of the matching `mid_1118` full mask |

Keep model `LiquidAI/LFM3-1.7B`, revision `f382538cba9c99c6706a608e91c567c7b530b751`, checkpoint fingerprint `877972c76376710f377f06b5`, BF16 SDPA, 4,096-token prefill chunks, thinking disabled, no assistant prefix, temperature 0.6, top-p 0.95, 4,096 new tokens. Follow each original query order and candidate order. Use the saved group seed in both arms and verify it against `derive_group_seed(base_group_id, 42)`. Alternate the first arm by table parity and reverse on the second query. Reset cache and RNG on every request. Score the two candidates from independent copies of a fresh matched-arm cache. Do not prime free generation with an answer token.

## 2. Construct and prove the mask locally

1. Read `data/retrieval_v3/phase2b1/{timing_64k,dev_64k}/{items_manifest.jsonl,prompts.jsonl.gz}`. Verify the parent §4 input hashes. Use only the unscored timing table (seed 322000) for a future pilot. Pair `mid_0` with `mid_1118` by split, table and query. Render with the pinned tokenizer and original chat settings. Verify hashes, token counts, both key and value spans, target identities, header, question start and final prompt position.
2. Call [build_phase2c_line_mask_spec](src/lfm3_lc/phase2c.py#L123) on the **dense reference** with `arm="mask_all_1118"`. Reuse its sorted blocked token indices on the matching prose prompt. Never send the dense reference to the model for this control. Do not pass prose to the 1,120-line parser or relabel the prose metadata as dense.
3. Independently map the two complete target lines in prose with tokenizer offsets, including terminating newlines. Confirm the blocked set is exactly the prose body minus those lines. Compare the token ID at **every retained absolute position** between dense and prose, not just the span lengths. Verify zero masked tokens in either target, BOS/header, question, template or generated continuation. For both queries require identical mask hashes within a table and exact matches to the full 64-character dense hashes in parent §5. Preserve query differences between q1 and q2.
4. Save a local alignment audit with hashes and counts for all 10 pairs. On any mismatch stop and diagnose locally. The following values were independently verified before this handoff. The count is at the final prompt token and grows during decode.

| Split | Table | Visible prompt tokens | Mask SHA256 prefix |
| --- | --- | ---: | --- |
| Timing | t000 | 190 | `af024ddf1d` |
| Development | t000 | 190 | `bffd67b161` |
| Development | t001 | 183 | `1fdd7cc9c7` |
| Development | t002 | 202 | `2008917a2d` |
| Development | t003 | 192 | `9145799f58` |

5. Reuse the pinned [Option A implementation](src/lfm3_lc/phase2c.py) unchanged for layers 2, 6, 10, 14, 18 and 22. Preserve absolute positions and full stored KV. Keep the original body outputs in mixed chunks, compose the causal mask for eligible multi-token rows and use temporary selected K/V for eligible unpadded single-token decode. Preserve convolution and sliding paths. Do not materialize a full prompt-by-prompt matrix.

## 3. Freeze the interpretation before seeing answers

The primary outcome is **masked minus baseline correct count** using frozen `final_answer_correct_v1` with the original prose prompt and references. Count every cap hit, malformed output and clarification in the denominator. Record all eight pairs and all four table-level differences. Give paired wins, losses, ties and a descriptive whole-table bootstrap interval (10,000 draws, seed 42). These are development observations on four tables. The following decision thresholds are proposed specifically for this new diagnostic.

1. **Invalid or incomplete** on failed provenance, mask, cache, parity or coverage checks, any budget stop, or an incomplete schedule. Stop and retain partial records. A restart requires a separate dated decision and a new run ID.
2. **Baseline inconclusive** if the fresh baseline scores below 7/8. Report both arms without attribution.
3. **Substantial masking harm** if the baseline clears that check, the masked arm loses at least four net answers and at least three tables decline. This supports sensitivity to the restriction even in prose. Retire the extreme mask as a general remedy.
4. **Prose retrieval preserved** if both arms reach at least 7/8 with at most one paired loss. This motivates investigating how the earlier body context influences retrieval. It cannot separate cache representations, convolution and sliding-window effects.
5. **Mixed** for every other complete outcome. Do not retune thresholds, select another seed or launch another experiment.

Secondary outcomes are two-way switching at 1, 2, 5 and all candidate tokens, signed candidate gaps, conditional suffix log probabilities, output lengths, cap hits, exact key mentions, scorer key labels, latency and memory. Separate key mentions from answers. Label any manual missing-text judgments and include the item IDs. No secondary metric can override the primary interpretation. Every outcome stops for owner review.

## 4. Deliver now at $0 cloud spend

- Create the local dry-run runner, analyzer, tests, separate Modal entry point and draft protocol. Generate the complete 16-cell schedule and alignment audit. Do not import remote services in unit tests or launch a cloud dry run.
- Test corrupt or shifted indices, mismatched retained IDs, inclusion of either target, future-token leakage, rolling cache boundaries, non-bypass empty restriction, temporary decode selection, candidate-order reversal, paired seed/order, missing or duplicate cells, stale hashes and teardown on exceptions. Exercise all five outcomes and budget stops with synthetic inputs. Verify that a resumed process cannot clear a stop flag, change the forecast or lose earlier cost records.
- Run `.venv/bin/python -m unittest discover -s tests -q`, a fully offline `--dry-run` and a synthetic end-to-end analysis in a temporary directory. Verify all previously pinned sources are unchanged. Use the reviewed Phase 2C-1 summary only as historical context.
- Return file paths, test totals, 10/10 alignment checks, five full mask hashes, 16 unique scheduled cells, expected timing, an itemized spend ceiling and proposed protocol SHA256. **Stop for review.** Estimate 30–60 minutes for local preparation, with no cloud charge.

## 5. Conditional execution only after fresh approval

**Planning estimate.** At the previous Modal A10 rate of $0.00033672/s, the prior unmasked prose mean of 23.25 tokens and dense full-mask mean of 2,089.5 tokens give about 803 seconds of evaluation (about 13.4 minutes, $0.27). The masked prose length is unknown. Budget approximately 20–30 minutes including pilot, startup, export and contingency ($0.40–$0.61). The proposed new all-in ceiling is **$0.75 in promotional credits only**, subject to owner approval, current prices and the existing v3 limits. No RunPod, top-ups or paid overages.

- Before launching anything verify posted and pending charges, the live rate, remaining promo balance, the $4 reserve, $2.75 cumulative Phase 2 ceiling and $8.25 cumulative v3 ceiling. Include failed attempts and pending charges. Preserve a dated billing baseline and a cumulative journal independent of launcher restarts.
- Propose one pilot (≤450 s) and two sequential shards (≤720 s each, two complete tables per shard), one container at a time, retries zero, immediate teardown and no idle rental. At the historical rate, 1,890 seconds plus $0.02 per job is about $0.70. Bound additional overhead within the approved ceiling. Check each shard against planned work and timeout before launch. Decline to start if pricing, pending costs or time bounds cannot be verified.
- Pilot only on `timing_64k`. Require identical top-1 and maximum absolute vocabulary-logit difference ≤1e−4 for empty restriction versus unhooked at prefill and 128 identical-prefix decode steps, candidate log-probability differences ≤1e−4, exact reversed-order scores, and zero pre-question cache differences under the real mask. Verify active-path coverage and actual costs. Freeze the new protocol after passing the pilot and before scoring.
- Predeclare a forecast using separate per-arm prefill, candidate and decode rates. Use the larger of each arm’s planning length and observed mean within that arm once available. Include 25% contingency on remaining work, startup, export and shutdown. Budget using elapsed charges plus the greater of the forecast and next job’s full timeout exposure. Never change the formula or timeout to bypass a halt. Log the stop, export and terminate.
- Keep operational logs score-blind. Write exclusive raw generations and per-token scores, manifests binding code and data, and per-job billing receipts. After export independently regrade all 16 answers, recompute 64 prefix gaps, verify masks and hashes, reconcile all costs, and produce the report, item/table CSVs, summary and status update. Verify shutdown and stop for owner review.

## 6. Reviewed execution instructions for Neon

**This section takes effect only after fresh explicit owner approval.** The local preparation and corrections passed 118 tests, both local dry runs, all 23 draft pins, the five masks across 10 prompt pairs and a simulated two-shard run. The simulation used temporary files, synthetic worker outputs and simulated billing. It supplies no model evidence or live billing verification.

1. Work from the project root. Verify the SHA256 of [the reviewed draft](protocols/retrieval_v3_phase2c1_control_DRAFT.md) is `ce1ffc82dbcd598f85aa4952ec1094b19109e0bfe4e25c9223abb08c3db47186`. Preserve the draft, parent files, existing raw records, code and test files. Check all 23 pins with the launcher interpreter before using any remote command.

   ```sh
   PYTHONPATH=src ~/.venvs/lfm3-modal/bin/python -B -c 'from pathlib import Path; from lfm3_lc.phase2c1_control import verify_control_draft; print(verify_control_draft(Path.cwd()))'
   ```

2. Before each live invocation, check the correct Modal workspace, active promotional credit and expiry, current all-in rate, pending costs, posted costs, previous v3 costs, and no concurrent jobs. Save dated local evidence in the control results folder without credentials. Deriving the remaining credit from a historical $30 grant is insufficient. Include all overhead and failed attempts within the $0.75 promotional ceiling. Respect §5 and the owner's authorized scope. If any check is uncertain, stop.
3. Use only `~/.venvs/lfm3-modal/bin/modal run scripts/modal_phase2c1_control.py` with `--mode pilot` first. Supply `--pricing-verified --verified-rate-usd-per-sec RATE --pending-verified --pending-charges-usd PENDING --verified-remaining-promo-usd BALANCE` using the actual verified figures. Keep the default journal, paths, run ID and cap. One unscored timing pilot only. Stop on any error or budget halt. Check the exported pilot, all §5.2 gates, actual charges, and updated forecast with contingency before freezing. If the owner approved only the pilot, stop here for review.
4. If scoring is authorized and every gate passes, **create** `protocols/retrieval_v3_phase2c1_control.md` once. Use a frozen title, UTC timestamp, standalone `Pilot SHA256 <digest>` line with the actual exported pilot hash without angle brackets and a blank line. Then copy the reviewed draft from `## 1. Question` through EOF verbatim. Save the frozen file hash. Recheck billing and run the same launcher once with `--mode eval` and refreshed verified figures. It runs both shards sequentially. Keep console logs score-blind. Never change a timeout, budget, gate, forecast, input, code pin or run ID to continue. No retries or alternative hardware.
5. Retain the original shards. Verify shutdown, receipt hashes and cumulative costs. Independently regrade and verify the 64 gaps with the mandatory evidence paths below. Report any discrepancy or halt as `INVALID_OR_INCOMPLETE` and preserve all partial results.

   ```sh
   control=results/retrieval_v3/phase2c1_control
   .venv/bin/python scripts/analyze_retrieval_v3_phase2c1_control.py \
     --run-dir "$control/eval_modal_a10" \
     --protocol protocols/retrieval_v3_phase2c1_control.md \
     --pilot-report "$control/pilot/cuda_pilot_report.json" \
     --journal-path "$control/budget_journal.json"
   ```

6. Complete the §5 report, CSVs, figure, summary, billing reconciliation and status entry. Separate observed charges from provisional estimates. Report all eight pairs and four table differences, limitations, verification totals, hashes and shutdown evidence. Stop for owner review. No fine-tuning, Phase 2C-2, RunPod, paid overages or further experiments.
