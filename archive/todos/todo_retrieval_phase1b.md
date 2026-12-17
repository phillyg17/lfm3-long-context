# Fresh-session handoff • LFM3 retrieval Phase 1B

**Assignment.** Correct the Phase 1 interpretation and run a focused, local diagnostic. Determine whether LFM3 uses the requested key to select the right value and whether its preference survives generation. Execute the work, verify it, write the report and stop for owner review. This file is the current assignment. Earlier plans describe history and possible future work.

## Start here

Work in the independent repository on the M1 Max. Preserve all existing tracked and untracked work.

```sh
cd '/Users/phillyg/Desktop/Gemma 4/lfm3_long_context'
git status --short
.venv/bin/python -m unittest discover -s tests -q
.venv/bin/python -c 'import torch; print("MPS available", torch.backends.mps.is_available())'
```

Read [the Phase 1 report](../../reports/retrieval_v3/phase1.md) §§1, 4–6 and 9, [locked protocol](../../protocols/retrieval_v3_phase1_20261215.md), [probe correction](../../protocols/retrieval_v3_phase1_probe_v2.md), [shared controls](../../todo_retrieval_followup.md) and [status](../../STATUS.md) §11. The status header predates §11. The completed experiment already has the corrected six-group and expanded 16-group MPS measurements. Prior test count was 72.

**Budget.** M1 Max only, $0 additional cloud charges. Do not start Modal or RunPod, change budget code, transfer credits, launch Phase 2, adjust attention or RoPE, train adapters or run a full benchmark. The earlier suggested $0.50 budget transfer remains a proposal. Leave the six missing Modal groups untouched. Local elapsed time is provisionally 5–9 hours including development and analysis. Time the pilots, then update the forecast. Use restartable batches of at most two hours. If MPS is unavailable, finish the audit, implement and test the new scripts, run the local dry run and report exactly what remains. Keep CPU smoke tests separate from experimental evidence.

## A. Verify and correct the record first

- [ ] Verify the 14 artifact hashes listed in §8 and the 11 frozen Phase 1 pins. Save the original report and its SHA256 under a new `reports/retrieval_v3/phase1b/` before editing it. Use the original scripts and results read-only. Do not run `prepare_retrieval_v3_phase1.py` or any `--overwrite` command. Keep the protocol, generated datasets, raw logs, blinded labels, scorers, prior CSV/JSON and weights untouched. Use a new script for derived analysis.
- [ ] Load both completed local batches and Modal shards 000 and 001. Join by item ID and arm. Verify saved seeds, hashes, token IDs and pairing with `data/retrieval_v3/{phase1_local_16k,phase1_l4_128k}`. Pass the **original prompt text** to the frozen scorer. Reproduce all 204 grades and tabulate exact key and value mentions separately from final-answer correctness. Reuse the verified loaders in `scripts/analyze_retrieval_v3_phase1.py`. Keep corrected probe results in `results/retrieval_v3/phase1_probe_v2_g16/local/` as the single 16-group source. The first six groups overlap the scheduled run.
- [ ] Correct `reports/retrieval_v3/phase1.md` and `STATUS.md` with a dated review note, keeping historical data identifiable. Check each point below against the artifacts. If a check disagrees, preserve the discrepancy and investigate it.

| Verified observation | Required interpretation |
| --- | --- |
| 192/192 local generations and 12/48 planned CUDA generations. Only 2/8 independent CUDA groups ran. | Describe 128K as partial. The prompt-remedy criterion over all eight groups remains unresolved. Four baseline A/B clarification requests came from two groups. |
| Scaled `phase1_l4_128k_g001_A` quotes the exact requested key `d13be69e-47cd-4f32-9008-e258c7e24b12`. | Correct the “0/12” assertion throughout. The target is on row 1,141. The proposed value begins with the UUID from row 1,929 and adds extra characters. This response quotes the key and fails the lookup. |
| At 16K, 39/108 correct generations omit the full requested key (11/51 baseline, 28/57 scaled). | Key repetition is neither necessary nor sufficient for correctness. Treat query recognition, value association, copying and response formatting as competing explanations. |
| No A/B pair followed the changed first value in both layouts at 16K. Baseline A scored 14/16 and B scored 7/16. The seven losses include three capped B outputs. | Check the cap breakdown. Distinguish sensitivity to an irrelevant swap from consistently copying row one. Account for the measured token shifts. The same 14/16 to 7/16 drop for the extra instruction F does not prove why it hurt. |
| Original and UUID-only Layer 14 margins differ in sign on 41/64 passes. | Preserve the original trigger and report the supplemental result alongside it. Separate explicit wrong **values from other rows** from key echoes, other keys, fabricated strings, ambiguous responses and cap hits. Report groups and passes separately. The combined key/value peak can hide a weak value margin. |

Also fix the inaccurate “exact” Modal commands in §8. Direct Python execution of `scripts/modal_retrieval_v3.py` is an offline check. Recover the actual invocation from saved evidence if available, otherwise mark it unavailable. Do not reconstruct a command as executed or launch a job. Separate $0.5244 estimated wall cost from the last recorded billing snapshot in [the ledger](../../results/retrieval_v3/ledger.json). No live balance claim.

## B. Use existing traces to narrow the question

- [ ] For all 16 A/B groups, compare baseline and scaled separately. Include the seven baseline correct-to-incorrect transitions and the unchanged groups. For each arm and variant, join the answer source row with the per-head strongest competitor row. Count how often the top competitor was the actual wrong value returned. Mark missing per-row measurements as unavailable. Do not infer a missing score from a different competitor.
- [ ] At the last question token and the first answer prediction, report Layer 14 frozen-head medians for key-only, value-only and combined UUID margins. Check whether the value margin changes sign in the seven baseline losses and whether first-row mass also increases on correct answers. The latter position is the last rendered prompt token. It need not predict the first UUID digit.
- [ ] Test repeatability on MPS. Reuse the existing baseline A/B generations at seed 42 and add seeds 43 and 44 for all 16 groups (64 new generations). Preserve exact prompt bytes, template, settings and group-shared RNG across A/B. Derive seeds with `derive_group_seed` in separate in-memory metadata or a fresh manifest. Check the actual saved seeds, since the existing runner reads the manifest seed. Report losses and rescues per seed. Cluster by base group across seeds.

## C. Run a matched query-switch experiment

**Before inference**, freeze a separate `protocols/retrieval_v3_phase1b.md` with the design, hashes, planned groups, analysis, settings, resource limits and exclusions. This is an exploratory study. Keep it separate from the incomplete CUDA comparison.

1. Use the baseline `LiquidAI/LFM3-1.7B` fingerprint `877972c76376710f377f06b5`, MPS BF16, SDPA, prefill chunks 4096, thinking off, temperature 0.6, top-p 0.95, generation cap 4096 and group-shared seed 42. Use fresh synthetic pilot seeds 311000–311009 and evaluation seeds 311100–311103. Verify isolation against prior manifests. Preserve reserved confirmation and transfer splits.
2. Create four independent UUID tables nested across 16K, 32K, 64K and 128K. Add equal blocks before and after the same core. Keep two distinct, token-length-matched key/value pairs close to the middle, separated by several rows. Counterbalance order across groups. Use the original header, row syntax and question. For each table create two prompts differing **only in the key in the final question**. Verify tokenized lengths, question offsets, identical body bytes and gold bindings after chat rendering. Record actual lengths. Longer tables also increase distractor count, so this sweep cannot isolate distance alone.
3. Pilot MPS timing, memory, cache integrity and parity on separate examples before freezing the feasible lengths. Prior prefill times were about 16, 38 and 97 seconds at 16K, 32K and 64K. Local 128K remains unverified. If unsafe or infeasible, omit that length with the reason and finish the others. Run all groups at each frozen length. Maximum 32 new free generations. Never pool these with prior CUDA results.
4. For every prompt, collect an unrestricted response and a separate two-candidate likelihood comparison. Keep candidate values out of the question. Score **both** full UUID continuations under the unchanged prompt, from independent cache copies. Reuse `src/lfm3_lc/mechanistic.py` carefully. Its candidate helper mutates the cache on the final sequence. Validate against independent prefills on a short pilot and reverse candidate order to detect contamination. Confirm tokenization at the response boundary. Save token log probabilities, sequence sums and length-normalized scores. This tests preference for direct UUID continuations, not general comprehension.
5. Primary diagnostic per table is whether the preferred candidate correctly switches **in both directions** when the key changes. Let `D(q) = log P(value1 | q) − log P(value2 | q)` using full sequence sums. Success requires `D(q1) > 0` and `D(q2) < 0`. Count ties separately. Report both gaps, their difference and whether each free answer was correct. Use the frozen scorer with prompt text. Keep malformed UUIDs, caps, clarifications and unrelated answers in the denominator.
6. Extend the [corrected probe](../../scripts/run_retrieval_v3_probe_v2.py) in a **new script**. Stream selected rows across all six global layers. Track the final question token, the last prompt token and the steps predicting the first and first distinguishing UUID tokens. Separate natural generation from teacher-forced prefixes. Track the header, final question, requested key and value, alternate key and value, first row and actual wrong row where traceable. Keep full causal softmax normalization. Capture actual wrong-row mass by replaying saved tokens only when needed. Verify instrumentation parity before interpreting it. Preserve the frozen Layer 14 heads (15, 12, 9, 2, 5, 14). Avoid full attention matrices.

## D. Deliver and stop

Save new raw and derived files in `results/retrieval_v3/phase1b/`. Write `reports/retrieval_v3/phase1b/report.md`, item-level CSVs, a length comparison plot, exact run commands, test output, checksums and a list of omissions. Include new tests for prompt isolation, paired seeds, cache order, labels, span mapping and hook cleanup. Re-run the full suite. Update `STATUS.md`. Report elapsed time and cloud spend.

Use paired counts and show all four query-switch groups. Do not treat repeated seeds, heads or token positions as independent observations. If preference switches correctly while free answers fail, prioritize response generation and copying. If the preferred value stays fixed, investigate query use and key discrimination. If the swap effect varies across seeds, report instability. Keep causal claims tentative. End with one evidence-based recommendation and stop before any intervention, training or cloud work.
