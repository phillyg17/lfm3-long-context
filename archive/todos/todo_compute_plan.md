# LFM3 long-context validation | M1 Max, Modal and RunPod

**Start here.** Work in `/Users/phillyg/Desktop/Gemma 4/lfm3_long_context`. Determine whether scaling the six global attention layers improves completed, correct answers at 128K and whether the remaining failures warrant training. This assignment covers evaluation only.

Use [the validation handoff](todo_benchmark_validation.md) for the scorer, sampling, intervention, cap selection and statistics. This plan sets the execution order, device assignments and spending targets. Keep [the locked v1 protocol](../../protocols/confirmation_v1.md), original data, grades and reports intact. Append decisions, commands, hashes, actual costs and next actions to [STATUS.md](../../STATUS.md). Check off tasks only after verifying their outputs.

## Spending limits take priority over earlier plans

**RunPod has $8 prepaid. Plan to finish on that balance. The owner may add up to $10 personally. The absolute ceiling is $18 total across all RunPod work, including failed attempts, disks, startup and shutdown.** No automatic top-ups, purchases or payment changes. The additional $10 is optional and unavailable until the owner explicitly funds it for this study. Never require a top-up to deliver the report.

| Resource | Working budget | Stop rule |
| --- | --- | --- |
| M1 Max | Local processing | Use batches of at most two hours. Continue here if either cloud budget runs out. |
| Modal L4 | Promotional credits only | Use at most the smaller of $20 additional credits and the verified remaining promotional balance less $4, floored at zero. No paid overage. |
| RunPod RTX PRO 4500 | Up to $6 planned from the current $8 | Leave $2 for shutdown and unposted costs. Even if the owner adds $10, plan at most $16. Never exceed the actual funded balance or $18 cumulative. |

- Keep separate ledgers under `results/validation_v2/` for Modal credits and RunPod dollars. At each start and before each shard, reconcile actual usage, pending charges, remaining balance and prior attempts. Never reset the budget on restart. Do not transfer unused limits across providers.
- For RunPod, let `funded = min(18, 8 + owner_confirmed_top_up)`. Remaining working dollars are `max(0, min(funded - cumulative_study_cost, current_available_balance) - unposted_charges - 2)`. Count charges once. Use actual all-in runtime rates and subtract any fixed costs first. Set a hard runtime deadline from those remaining dollars before launching. Use one pod, bounded jobs, an independent termination safeguard, and a final cleanup step. Verify termination and storage charges in the console. A script exiting or an SSH disconnect does not end billing.
- On Modal, check promotional coverage, pending usage and expiry before each batch. Bound concurrency, runtime and retries. If either provider cannot be kept within its limit, skip that provider and continue locally. No public endpoint is required.
- The [completed L4 pilot](../../results/pilot/modal_l4_128k_20261214T214948Z/timing.json) measured 39.453 s/request at cap 512, including 32.235 s prefill. Reuse these timings. The estimated $0.294 for the pilot excludes other charges. Use the dashboard balance.
- Illustrative rates are [Modal](https://modal.com/pricing) $0.963792/hour for an L4 with two CPU cores and 16 GiB requested RAM, and [RunPod](https://www.runpod.io/gpu-models/rtx-pro-4500) $0.72/GPU-hour before storage. Verify both. At $0.72/hour, $6 covers at most 8 h 20 min before other costs. Do not rent an H100.

## Work queue

| Order | Owner | Work | Completion evidence |
| --- | --- | --- | --- |
| Mac-1 | M1 Max | Rescore 400 previous confirmation outputs and 26 pilot outputs | Offline scoring audit |
| Mac-2 | M1 Max | Prepare isolated data, local dry runs and budget checks | Verified manifests and restart tests |
| Modal-1 and Modal-2 | Modal L4 | Check longer generation costs and compare 512, 2048 and 4096 tokens | Cap selection or documented uncertainty |
| Mac-3 | M1 Max | Freeze one affordable 13-task screen before looking at results | Fixed sample count, input hashes and cost ledger |
| Pod-1 and Pod-2 | RunPod, or remaining free Modal credits | Time and execute the same two conditions on one provider | One paired 128K screen, once |
| Mac-4 and Mac-5 | M1 Max | Test tool preservation, merge, verify and report | Decision and budget reconciliation |

Use the Mac while cloud jobs run. Skip duplicate runs, the full 500-per-task suite, extra seeds and paid transfer runs. Treat the screen as exploratory. Never pool items from different devices or splits into a single comparison.

Run both arms of each item on the same GPU model, software build and input with the same per-item seed. Alternate arm order by shard. Keep the pinned checkpoint, tokenizer, templates, BF16, SDPA, 4096-token prefill chunks, thinking off, temperature 0.6, top-p 0.95 and seed 42 for RULER. Compare `none` against `global_logit_scale` with `c=0.10` and `L0=8192`. Keep weights and all other model settings fixed.

## Mac-1 and Mac-2 — Local preparation

Run these existing commands from the project root. The last one is an offline preflight.

```bash
git status --short
shasum -a 256 protocols/confirmation_v1.md
.venv/bin/python -m unittest discover -s tests -v
~/.venvs/lfm3-modal/bin/python scripts/modal_ruler_pilot.py
```

- [x] **Mac-1.** Implement the independent binary `final_answer_correct` scorer from validation §1A. Read full responses. Extract before matching references. Keep the two legacy metrics unchanged. Check file hashes and pair IDs, prompt hashes, seeds and references. Rescore `results/confirm/ruler_{64k,128k}_{baseline,c0p10}_v1/` and separately `results/pilot/modal_l4_128k_20261214T214948Z/{baseline,scaled}/`. Audit disagreements blind to condition. Test the UUID counterexample, the capped Modal QA response containing both “No” and “Yes”, and variable tracking with incomplete assignments. Reproduce the 6.5-point contribution of capped responses to the prior 12.4-point gain. Save `reports/validation_v2/scoring_audit.md` and derived item scores.
- [x] **Mac-2a.** Extend `scripts/prepare_ruler_split.py` and `src/lfm3_lc/ruler_adapter.py` per validation §2. Existing partition names reuse seeds and QA offsets. Allocate distinct sets for timing, cap selection, the balanced screen and transfer under `data/validation_v2/`. Sample across SQuAD articles and paragraphs, group HotpotQA by supporting titles and leave unused sources untouched. Report source concentration, group counts and leakage checks against prior inputs. If earlier prompts are absent, use recorded hashes and reconstruct source identities where possible. Disclose any unverifiable overlap.
- [x] **Mac-2b.** Build the execution tools below. These are new deliverables. The current Modal pilot enforces one item per task at cap 512, and `scripts/runpod_phase4_5_6.sh` targets the closed v1 study. Preserve both.

| Build | Required behavior |
| --- | --- |
| `scripts/modal_validation.py` | Adapt [the working pilot](../../scripts/modal_ruler_pilot.py). Accept a shard manifest, stage, cap and output path. Run the existing RULER CLI in one private L4 worker. Save each arm locally as it completes. |
| `scripts/runpod_validation.sh` | Implement setup, smoke, paired shard and export operations for v2. Fetch pinned weights, verify the fingerprint, test CUDA BF16, Triton convolution and the six hooks, then use the same RULER CLI and manifests. |
| `scripts/validation_manifest.py` | Produce deterministic balanced shards, a local dry run, cost forecast and verified merge. Reject changed prompts, missing or duplicate IDs, unpaired rows, altered hashes and mixed settings. Emit exact runnable commands for each stage. |

- [x] **Mac-2c.** Test a dropped shard, duplicate, corrupt prompt, mismatched seed and interrupted upload locally. Use dataset files and SHA256 manifests for handoff. Include the exact launcher and source snapshot, even for untracked files. Keep credentials and local environments out of bundles. Each shard needs a unique path under `results/validation_v2/<stage>/<device>/<seed>/<cap>/<shard>/<arm>/` containing the run manifest, raw responses, grades and summary. Verify both JSONL hashes on the Mac before marking complete. Resume only an incomplete run with identical bindings. On a new host, retry the unfinished pair in a new attempt directory and select exactly one verified pair. Preserve failed attempts.

## Modal-1 and Modal-2 — Use free credits first

- [x] **Modal-1.** Allocate up to $2 of promotional credit for timing and target $8 for cap selection. Preserve remaining credits for the screen. Start with one L4, one container, serial requests and a 30-minute timeout per job. Use separate timing prompts covering easy retrieval, dense UUIDs, aggregation and QA. Run both arms. Check actual input lengths, hook calls, cap hits, memory, timing and billed cost. Use wall time including setup for scheduling. Size subsequent shards to finish in about 15–20 minutes including both arms. If a worker fails, inspect the failure before resubmitting. Avoid increasing batch size on the L4 given its 22.1 GiB capacity and 21.4 GiB observed reservation.
- [x] **Modal-2.** Write and hash `protocols/output_budget_v2.md` before cap comparisons. Freeze the scorer, prompt IDs and selection rule. Use 10 new prompts each from `niah_multikey_2`, `niah_multikey_3`, `cwe`, `qa_1`, `qa_2`, `niah_single_1` and `niah_multivalue`. Keep the first five tasks separate from the two controls. Compare both arms at all three caps. Preserve identical inputs. Start with a timed subset to forecast the 420 direct generations.
- [x] **Modal-2 cost option.** Prefill took 82% of pilot time. To avoid repeating it, optionally add generated token-ID capture and derive 512/2048 views from 140 direct 4096 runs. First compare against direct shorter runs on separate timing items in both arms, including early EOS and actual truncation at each boundary. Require exact token prefixes, decoded text, stop flags and all three scores. A prefix of exactly the cap length counts as capped under the existing runner. If equivalence is unverified, use direct runs. Label derived scores, measure latency only on direct runs and never count views as independent samples. If the complete matrix cannot fit, report the shortfall. Retain 512 for a historical comparison only and flag unresolved truncation. Never select a cap from an incomplete matrix.
- [x] **Modal-2 decision.** On the 50 difficult prompts, choose the smallest common cap with at most two cap hits per arm and with each arm's macro strict score and final-answer accuracy both within two points of its own 4096 results. Otherwise use 4096 and flag residual truncation. Show how many 512-token failures turn into correct answers, wrong conclusions or continued loops. Save `reports/validation_v2/cap_selection.md`.
## Mac-3, Pod-1 and Pod-2 — One affordable screen

- [x] **Mac-3.** Target 20 fresh pairs per task across all 13 tasks (260 pairs, 520 generations). Use the selected common cap. If remaining promotional credits cover that screen with overhead and a 25% contingency, run it on Modal and skip RunPod entirely. At 512, the L4 model-only estimate for 520 requests is $5.49. Recalculate at the actual cap. Otherwise prepare a RunPod dry run with every input, dependency, export path and stop condition ready before rental.
- [x] **Pod-1.** *(Skipped per Mac-3: verified remaining Modal promotional credits `$26.755` / `$17.02` remaining inside `$20` ceiling cover the full `13×20` cap-4096 screen `$9.43–$10.64` with 25% contingency; `$0.00` RunPod spent.)* Only if needed, deploy one RTX PRO 4500 within the working budget. Include startup in the ledger. Time both arms on separate pilot examples spanning simple retrieval, UUIDs, counting and QA at the chosen cap. Check CUDA BF16, the six hooks and memory. Limit this step to 30 minutes or the remaining safe runtime, whichever is shorter. Use timing data only to finalize sample size. If anything breaks, terminate the pod before debugging locally.
- [x] **Lock before screen inference.** Forecast `hours = 13 × items_per_task × (mean baseline seconds + mean scaled seconds) / 3600`. Add setup, I/O, storage and shutdown, then a 25% contingency. At 21.5 seconds/request and $0.72 per GPU-hour, the 20/task screen would cost about $2.24 for inference alone. The longer caps may cost much more. Choose 20, 10 or 5 pairs/task in descending order of affordability (520, 260 or 130 requests). Only consider 50/task (1,300 requests) if the owner separately funds the optional extension before the lock and the whole run fits. Never enlarge the screen based on its scores.
- [x] Save and hash `protocols/benchmark_validation_v2.md` with the chosen size, provider, prompt manifest, code, scoring rules, cap, seed and budget deadline. If no complete screen fits, end cloud work and report the existing evidence. Never ask for more money to finish the assignment.
- [x] **Pod-2 or Modal fallback.** *(Completed on Modal L4 free promo credits across 40 balanced sub-shards = 260 pairs / 520 generations at `cap=4096`; `$8.0186` actual Modal promo billing; `$0.00` RunPod spent.)* Run the screen once. Use balanced shards of one pair per task, or smaller paired batches if needed. Check affordability before every shard, including worst-case remaining runtime and export. Monitor operational metrics only. Export each finished shard to the Mac and verify hashes. Terminate the pod promptly on completion, error or deadline. Report any partial coverage honestly. If using Modal, keep all screen pairs on Modal.

## Mac-4 and Mac-5 — Local transfer and final decision


- [x] **Mac-4.** After locking settings, use `scripts/run_tool_preservation.py` with a new generator seed and 200 fresh independent 90-turn histories above 8192 input tokens. Use MPS BF16, greedy decoding, thinking off, cap 256, both arms and executable call correctness. Time a pilot first, then split into batches under two hours with disjoint IDs. Report the paired one-sided 95% Tango lower bound against −2 points. Describe this as MPS-specific evidence. Keep the earlier short-context checks as historical controls.
- [x] **Mac-5.** Follow validation §§5–6 for descriptive analysis. Use 10,000 paired bootstrap draws, seed 42, equal task weights and whole source groups where sample sizes support them. Report all three scores, paired wins and losses, latency, memory, sources of uncertainty, omissions and actual cost. Include a per-task CSV, paired JSON, figures and `reports/validation_v2/report.md`. Separate historical, pilot and new development results. Do not claim full RULER confirmation. Finish even if no new cloud work fits.

End with one evidence-based recommendation. Distinguish wrong-key retrieval, correct mentions followed by wrong answers, truncation, and aggregation failures. Explain whether the data support scaling, a decoding change, targeted training or keeping the baseline. Leave training for a separate study.
