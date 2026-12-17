# Phase 2B.1 | Replicate the background comparison and test competing-record density

## Assignment for Neon

Run **Phase 2B.1 only**. Read the [corrected Phase 2B report](../../reports/retrieval_v3/phase2b/report.md), [frozen historical protocol](../../protocols/retrieval_v3_phase2b.md) and [status §14](../../STATUS.md). The original data show 0/8 on dense tables and 8/8 with prose at both matched positions. The prose generator reused source passages. Treat those numbers as historical evidence. Use fresh paired baselines in every comparison.

The decision is whether performance falls as more similar records compete at matched length and distance. If it does, identify one testable attention hypothesis for review. Leave weights, decoding, RoPE, caches and attention behavior unchanged. Do not launch Phase 2C, training, 128K transfer, full RULER or a second rental.

**Budget and authorization.** Work locally on preparation, analysis and tests. The proposed all-in RunPod ceiling for this assignment is **$1.25**. This file does not authorize spending. Only rent if the owner explicitly includes approval for Phase 2B.1 in the assignment. Honor any lower limit. No new funds, Modal usage or auto top-ups. Without compute approval, deliver the tested scripts, complete dry run and freeze-ready protocol for review. Do not silently substitute MPS for the scored CUDA comparison.

## 1. Inputs already prepared on the Mac

Work in `/Users/phillyg/Desktop/Gemma 4/lfm3_long_context`. Check `git status --short` and keep existing tracked and untracked work. Do not overwrite any older study file. The [new input generator](../../scripts/prepare_retrieval_v3_phase2b1.py) and [regression tests](../../tests/test_retrieval_v3_phase2b1.py) are ready. The new inputs are in `data/retrieval_v3/phase2b1/` (ignored by Git, so include them explicitly in the pod transfer). They have never been scored.

- Run `.venv/bin/python -m unittest discover -s tests -q`. Check all five new tests ran without skips. If the input directory is absent, run `.venv/bin/python scripts/prepare_retrieval_v3_phase2b1.py` first, then repeat the tests. For reproduction use `--out` pointing at a new directory. Do not rerun historical preparation or audit scripts in place.
- Verify `allocation_audit.json`, its generator and source hashes, all split file hashes and model fingerprint before inference and after transfer. The reader `load_phase2b_dataset` in `src/lfm3_lc/phase2b.py` can load each split. Use a new runner and analyzer because the original schedule, condition names, error analysis and denominators are specific to Phase 2B.
- `timing_64k` uses seed 322000. It contains 16 possible timing items. Use a subset for unscored pilots only. `dev_64k` uses seeds 322100–322103, four independent tables, two queries each, eight conditions, 64 generations total. Do not inspect or use reserved confirmation or transfer sets.
- Check that both questions share body bytes, have different keys, and have the same rendered length and question offsets. Recalculate both requested and alternate distances as last question token minus first value token. Require each condition to match its same-depth dense reference within one token for both questions. Recheck rendered prompt hashes, binding identity and candidate boundary tokenization. There should be 63,874–64,023 input tokens across the development set.
- Each table and depth has a separate half-open prose source range. Verify no reuse within a body or across tables, timing and development, or depths in this new run. Within a table at the same depth, reuse of the background across conditions and q1/q2 is intentional. Retain the same essay corpus as Phase 2B and disclose that historical prose may recur. Audit repeated passages in the actual saved text too. Strip the header, question and target lines and search consecutive 128-word windows on the zero-distractor backgrounds, counting each body once. On unexpected duplication or failed checks, stop and investigate before rental.

### Reference hashes from the local build

Verify these before scoring and again after transfer. Recheck the saved prompt contents against the manifests.

| Path | SHA256 |
| --- | --- |
| `scripts/prepare_retrieval_v3_phase2b1.py` | `7c455cbb34bf212e42ea2fdc3ca21e7be1c55068d60aaff708ef8b1db8b90020` |
| `tests/test_retrieval_v3_phase2b1.py` | `f1f625212b382b287537a6a2d7013800fd56fab0c207755c3a0fc0b0eb229834` |
| `data/retrieval_v3/phase2b1/allocation_audit.json` | `062ef9eee00be568b9bc56911a0c9178db540a6b6933a05da5e77f73d6e3b1b9` |
| `data/retrieval_v3/phase2b1/timing_64k/items_manifest.jsonl` | `3a8c440424b735276191a3c035f739265465b09d677bdc7af17e04de3d259c6d` |
| `data/retrieval_v3/phase2b1/timing_64k/prompts.jsonl.gz` | `fb035984ed80852b1c4b79a168383202676232c87859d21d071f74284815b8a1` |
| `data/retrieval_v3/phase2b1/timing_64k/dataset_meta.json` | `c31d5bd05ea697db10bf0132898a1c1fa49870bb3331864d74d5240d39262ffd` |
| `data/retrieval_v3/phase2b1/dev_64k/items_manifest.jsonl` | `58d5cfb8cd31b078d4a90da512e7c88c460db69bba8f6ffc98b30d04ec5d2f72` |
| `data/retrieval_v3/phase2b1/dev_64k/prompts.jsonl.gz` | `9b4e72ca7fda591cf6bb5b0099d57d9760e32cb006df85fbbd9892f63455a8d1` |
| `data/retrieval_v3/phase2b1/dev_64k/dataset_meta.json` | `d2392882aa0acb22a172ec1c44e19565fa50d3a6ea97f73561865929f5e72af1` |

## 2. Proposed design to freeze

| Condition | Approximate distance | Additional UUID rows | Background |
| --- | ---: | ---: | --- |
| `mid_0` | 32K | 0 | Prose with two target bindings |
| `mid_140` | 32K | 140 | Prose and UUID rows |
| `mid_280` | 32K | 280 | Prose and UUID rows |
| `mid_560` | 32K | 560 | Prose and UUID rows |
| `mid_1118` | 32K | 1,118 | Dense UUID rows |
| `mid_structured` | 32K | 0 | 1,118 rows with UUID-shaped non-hex identifiers |
| `far_0` | 57.5K | 0 | Prose with two target bindings |
| `far_1118` | 57.5K | 1,118 | Dense UUID rows |

Each density adds a nested subset of records. Prose fills the vacated spans. The structured control keeps the repeated sentence and token count of each dense row, changing one letter in each distractor key and value to a non-hex letter. It tests sensitivity to that specific change. It cannot isolate all formatting or semantic effects. The control contains 1,120 record lines but only two valid UUID pairs.

**Critical scoring detail.** `target_slot_1based` is the original dense position. `requested_row_1based` counts valid UUID records only. In some arms the first valid UUID is a target, so a correct target must take priority over first-row labels. Detect non-hex copies separately by exact lookup in the saved structured records. Validate that four UUID strings remain in the structured body. Never modify the frozen scorer. Test key echoes, cap hits, malformed IDs, alternate values and the case of a correct first valid row.

## 3. Implementation and resources

1. Create new Phase 2B.1 pilot, runner, analysis and tests. Save new results and reports under `results/retrieval_v3/phase2b1/` and `reports/retrieval_v3/phase2b1/`. Record exact commands, dependency versions, device, hashes, wall times, outputs, generated token IDs, per-token candidate scores and operational metrics. Use exclusive writes and verified resumes. Keep logs score-blind until every scheduled item is complete.
2. Keep the Phase 2B baseline (`LiquidAI/LFM3-1.7B`, revision `f382538cba9c99c6706a608e91c567c7b530b751`, fingerprint `877972c76376710f377f06b5`). One CUDA device, BF16, SDPA, 4,096-token prefill chunks, thinking off, sample at 0.6 and top-p 0.95, 4,096 new tokens, no assistant prefix. Use the manifest order and shared `derive_group_seed(base_group_id, 42)`. Check the four combinations of physical pair order and first query each occur once. Reset cache and RNG per generation. Do not regroup by condition.
3. Use separate cache copies to score both complete candidates in manifest order. Validate against independent prefills and reversed order on unscored examples. Recompute likelihood gaps at the first 1, 2, 5 and all value tokens. Count exact ties separately. Perform no forced decoding in the free-answer run.
4. **Optional Layer 14 measurement if budget permits.** Pilot capture on a timing item. Predeclare inclusion or omission before any development inference. Prefer a separate replay on all 48 middle prompts using the unchanged inputs. Capture only selected attention rows at the last question token and final prompt token, with full causal normalization. Check full-vocabulary logit parity against an uninstrumented prefill (max absolute difference ≤ 1e−4 and identical top-1) and hook cleanup. Use frozen heads 15, 12, 9, 2, 5, 14. Report requested-minus-alternate margins, requested mass and maximum competitor margins over **all record values**, including the non-hex fields. If the latter cannot be mapped reliably, omit that comparison and explain why. Changing the number of competitors changes the expected maximum even without a model change. Do not infer causality from attention.
5. Freeze `protocols/retrieval_v3_phase2b1.md` before scored inference. Include all settings, input and code hashes, analysis and decision rules, pilot results, measured forecast, probe scope and exclusions. Embed its SHA256 in the run manifest. Do not rewrite it later. Test missing cells, duplicate IDs, stale bindings, seed/order mismatches, candidate cache mutation, operational-only logs, teardown and budget cutoff.

### Cost and time estimates

- Allow **60–120 minutes locally** for implementation, tests and analysis at $0 additional cloud cost. Do all development before renting. Use one pod and verify live GPU and storage rates. The previous RTX 6000 Ada run used a $1.10/hour all-in estimate. At that rate $1.25 covers about 68 minutes including startup and shutdown.
- Phase 2B measured ~8 seconds per prose prompt, ~21 seconds per dense far prompt and ~56 seconds per dense middle prompt including both likelihoods. The 32 matching endpoint prompts project to ~12 minutes. The 32 other prompts at 20–56 seconds each add ~11–30 minutes. Allow 12–18 minutes for setup, pilot, export and termination. **Base estimate 35–60 minutes, about $0.64–$1.10** at the historical rate. An extra 48 prefills at ~3.6 seconds each would add at least ~3 minutes plus instrumentation. This is a forecast, not a guarantee.
- Before launch check actual funded balance and any unposted charges. Use an independent shutdown watchdog and a hard deadline including storage costs. Retain an export buffer of at least 180 seconds. Before scoring and every table, add 25% contingency to remaining runtime and include accrued cost, export and shutdown. Omit optional probes **before freezing** if needed. If the complete primary screen cannot fit, stop before scoring, export the pilot and terminate. Do not reduce the cap or cherry-pick conditions. If interrupted, label the run incomplete. Verify both raw file hashes and all expected IDs locally before normal termination. Verify shutdown and report actual charges or estimated spend with invoice pending.

## 4. Analysis, deliverables and decision

- Grade all 64 continuations offline with `final_answer_correct_v1` and original user prompt, extracting before reading references. Keep caps, malformed answers, refusals and clarifications in the denominator. Report free correct out of eight and both queries correct out of four per condition. Show all four source tables. Distinguish a gold mention followed by an explicit wrong answer from a cap or absent final answer.
- **Primary comparison** is `mid_0 − mid_1118` in free accuracy. Secondary comparisons are `far_0 − far_1118`, the adjacent middle density changes, `mid_structured − mid_1118` and `mid_0 − mid_structured`. Report paired wins, losses and ties, percentage-point differences and intervals from 10,000 paired whole-table bootstrap draws (seed 42). Four tables limit generalization. Report ties and full two-way switches when D(q1) > 0 and D(q2) < 0. Include signed D(q1)−D(q2) at every prefix, with D defined as log P(value1) minus log P(value2).
- **Proposed decision rule to freeze.** Call the original contrast replicated only if the zero-distractor condition gains at least four correct answers out of eight and improves at least three of four tables at **each** matched depth. A middle density trend is supportive if at least three of the four adjacent changes in correct count are decreases and no increase exceeds one answer. Report all reversals. These rules prioritize follow-up work and do not establish a universal threshold.
- If replication fails, keep the baseline and inspect counterexamples. If it succeeds, identify where the largest loss occurs and whether the structured control behaves more like prose or dense UUIDs. If neither pattern is clear, report uncertainty. Recommend a focused Phase 2C test only if there is a reproducible failure and a specific measurable prediction. Do not infer a particular layer from answer accuracy alone.
- Deliver `report.md`, item and table CSVs, summary JSON, density plot, error examples, proof of checksum verification, test output, spend and omissions. Independently regrade from raw text and recompute every candidate gap. Generate report tables directly from data. Update `STATUS.md` and stop for owner review.
