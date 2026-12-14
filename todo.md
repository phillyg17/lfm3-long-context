# LFM3 long-context study: focused execution plan

**Revised:** December 12, 2026. Supersedes the December 11 handoff.  
**Target:** `LiquidAI/LFM3-1.7B`. **Owner:** Philly G.  
**Goal:** produce a reviewable research result in roughly 3–5 days, subject to measured runtime. A useful negative result or a reproduced runtime bug is a valid result. An improvement is not promised.

**Placement:** the existing project was found at `/Users/phillyg/Desktop/Gemma 4/lfm3_long_context`. This replacement was prepared inside the writable Qwen workspace because this session cannot edit that sibling directory. Copy this file into the existing project before execution. Do not initialize a new repository here or commit this folder to the Qwen study. No experiments were run to prepare this revision.

## 1. Decisions on the pushback

| Point | Assessment | Change |
| --- | --- | --- |
| Reduce scaffolding | Reasonable. More documents do not create stronger evidence. Merging discovery and candidate selection increases selection freedom, so dev results remain exploratory. | Three partitions, two living documents, one locked confirmation specification, one final report. Build only what the current experiment needs. |
| Run all-task RULER screening first | Reasonable. Single-needle performance must be measured, not assumed to be the bottleneck. A tiny screen cannot identify the exact contributors to Liquid's published aggregate. | Screen all 13 official task definitions before a custom sweep, at an affordable length and then a gated longer length. Label it a small diagnostic subset. |
| Add LFM3-specific mechanisms and logit scaling | Reasonable hypotheses; causal attribution and zero-overhead claims are premature. | Explicit thinking/cap, partial-RoPE/content-channel, entropy and gate tests. Add a small, causal-position-based logit-scaling candidate family. |
| Allow a capped cloud option | Reasonable. Local hooks and native BF16 support must also be verified. Neither fast 128K inference nor a $5–$12 total cost is guaranteed. | Gate B chooses a priced cloud tranche with owner authorization or an explicitly shorter local study. |
| Recalibrate preservation tests | Reasonable precision concern; the proposed statistical explanation is incorrect. Paired uncertainty depends on discordance, not each model's standalone accuracy. | Use dev discordance to plan sample size. Choose the acceptable-loss margin on substantive grounds before confirmation; do not widen it simply to pass. |

The scientific essentials remain: isolated confirmation data, raw versus derived scoring, immutable runs, validated graders and interventions, paired uncertainty, and claims bounded by the experiments actually completed. Reduced seed/task/device coverage also reduces the scope of supported claims; documentation changes cannot recover that coverage.

## 2. Sources and facts to verify once, then pin

- [Model card](https://huggingface.co/LiquidAI/LFM3-1.7B): thinking is enabled by default; disabling it can behave inconsistently. Log the requested mode and observed output separately.
- [Checkpoint configuration](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/main/config.json) and actual model implementation: verify layer indices, tensor layout, dtype, attention backend, rotary buffers and cache behavior.
- [Technical report, architecture and evaluation](https://arxiv.org/html/2612.00514v1): 24 layers comprise 13 convolutions, five sliding-window layers and six global layers. Attention has 16 query heads, four KV heads, head dimension 128, QK normalization and sigmoid head-output gates. Global attention rotates half its channels with base 1,000,000; other channels remain unrotated. Sliding-window attention differs.
- The report lists RULER 128K at 67.47 after distillation and 65.56 after agentic RL. This motivates investigation, not a causal or significance claim. Its response-length analysis attributes the main increase to distillation and says subsequent change is small; it does not establish agentic-RL-induced RULER verbosity.
- Liquid's reported evaluation uses vLLM/BF16. Recover benchmark-specific generation settings before claiming reproduction. Matching backend and precision alone is insufficient.
- [Official RULER](https://github.com/NVIDIA/RULER), [task configuration](https://github.com/NVIDIA/RULER/blob/main/scripts/config_tasks.sh), [generation configuration](https://github.com/NVIDIA/RULER/blob/main/scripts/config_models.sh): pin code, task generators, scoring and actual decoding defaults. Full configured coverage is 13 tasks × 500 examples, or 6,500 requests per length/condition/seed.
- [RunPod pricing](https://www.runpod.io/pricing): obtain a current instance/storage quote at Gate B, rather than relying on an estimated total cost in this document.
- [Paired-proportion confidence intervals](https://pubmed.ncbi.nlm.nih.gov/33263202/) and [paired score intervals](https://cran.r-project.org/web/packages/ratesci/vignettes/paired_contrasts.html): use a validated paired method for binary preservation endpoints, especially with few discordant pairs.

Do not call partial RoPE or six global layers defects. Supported context length does not guarantee accurate retrieval. An aggregate benchmark score does not isolate architecture, parameter count or post-training.

## 3. Minimum structure and operating rules

Create incrementally in the existing independent project:

```text
todo.md
STATUS.md                    # progress, commands, budget, decisions, deviations
README.md                    # brief purpose, current result, reproducible commands
configs/study.yaml           # pilot/dev settings; resolved config copied into each run
protocols/confirmation_v1.md # concise, immutable specification locked before holdout
src/                        # runner, data adapter, grader, analysis, intervention code
tests/                      # focused correctness fixtures
manifests/                  # split identities, source hashes, exact item identities
results/{pilot,dev,confirm}/ # immutable run directories
reports/final_report.md      # one final account; tables/figures generated from artifacts
reports/figures/
```

- [x] Use one environment and one working inference backend first. Pin dependencies and source revisions; keep analysis runnable without loading weights.
- [x] Put all interim reports, resource decisions and failed candidates into `STATUS.md`; separate budget/decision/mechanism report files are unnecessary.
- [x] Ignore credentials, environments, weights, downloaded data and large raw artifacts in Git. Keep portable manifests, small fixtures, code and permitted derived results.
- [x] Store exact prompts/token IDs once, compressed if useful, and reference them by ID/hash. Preserve raw responses and grader outputs.
- [x] Never overwrite completed runs. A correction gets a new version, an affected-run list, and regenerated summaries with the old evidence retained.
- [x] No paid compute, paid APIs, publishing or outreach is authorized by this plan. A proposed cloud budget is not an approved purchase. Continue useful local work while a resource decision is pending.
- [x] Leave the Qwen project untouched. Respect filesystem limits. Do not bypass them with another tool.

### Intended 3–5 day sequence

| Day | Deliverable and stopping point |
| --- | --- |
| 1 | Inventory, pinned runtime, tested grader, short smoke runs, timed cost estimate; start broad RULER screen if feasible. |
| 2 | Complete affordable screen, choose one failing family, run targeted controls; make Gate B resource decision before long runs. |
| 3 | Test one mechanism and at most three modified candidates plus no-change; select a candidate or stop with diagnosis/negative result. |
| 4 | Freeze protocol and run a budgeted, untouched paired confirmation plus preservation/transfer checks. |
| 5 | Audit artifacts, generate figures and concise report; prepare material for owner review. |

This is a target for a bounded study, not a promise of powered 128K confirmation. At a deadline or budget limit, reduce scope transparently or ship an exploratory diagnosis. Do not turn an incomplete run into a confirmed improvement claim. Training, exhaustive head search, full five-length RULER, and multi-device replication are follow-ups.

## 4. Three partitions, with explicit roles

1. **pilot:** tiny harness, parser, output-budget and runtime checks. Excluded from final metrics.
2. **dev:** broad task screen, failure analysis, mechanistic probes, candidate selection and variance estimation. Reuse is allowed here; every such finding is exploratory.
3. **confirm:** untouched items with fixed `primary`, `transfer` and `preservation` roles. Freeze all roles and analysis before outputs are inspected. Transfer uses a new template, distractor style or task distribution; it is not pooled into the primary endpoint after seeing results.

- [x] Split semantic example groups and source documents before rendering position/length variants. Keep related variants in one partition; use independent seed namespaces and overlap checks.
- [x] New random values in a familiar template establish new-item generalization, not template transfer. Record the difference.
- [x] Keep confirmation source IDs/keys out of generation, candidate tuning and manual examples. Existing public preservation benchmarks may be previously known; claim no project tuning on the held-out items, not absence from model pretraining.
- [x] If training is later authorized, create separately isolated training data; three partitions are a simplification for this inference-only study, not permission to train on dev/confirm.
- [x] Any outcome-guided change after opening confirmation makes the affected holdout development data. A new confirmation requires new data and a new lock.

## 5. Phase 0–1: inventory, harness and feasibility

- [x] Inspect M1 Max unified memory, free disk, OS, Python, local caches and available backends before downloading or choosing precision.
- [x] Verify LFM3 implementation support and inspect custom code. Pin weights, tokenizer/template, configuration, runtime and intervention code hashes.
- [x] Start with a supported local representation. Never label FP16 or quantized inference BF16. Do not assume PyTorch/MPS hooks or MLX conversion work correctly merely because model loading succeeds.
- [x] Run short, matched reference fixtures; verify cached/chunked computation, positional offsets, sliding-window versus global retention, and resetting convolution/attention state between requests.
- [x] Start at batch size/concurrency 1. Before switching to throughput batching, compare a small matched sample and retain item-level differences.
- [x] Disable hidden context truncation, summarization, retrieval, cache eviction and speculative decoding in the reference. Preserve correct native sliding-window behavior.
- [x] Count actual post-template input tokens. Reserve output room within total context capacity. For custom probes, save evidence/query offsets and distance; for official RULER, preserve its sequence-length convention and document it.
- [x] Validate evidence survival, occurrence counts, answer leakage and prompt serialization. Include counterfactual values and missing-evidence controls for custom tasks.
- [x] Time a smoke batch for at most 30 minutes; use resumable local batches capped at two hours. Reassess after eight cumulative local device-hours in the initial tranche.
- [x] Measure prefill and decode separately. Estimate matrix costs using measured long-prompt probes, not linear extrapolation from 4K/8K.

### Grading contract and required fixtures

- [x] Keep official task-specific RULER scoring, including partial credit, unchanged. Report exactly which text is passed to that grader. Official scoring and strict final-answer/completion sensitivity are separate outputs.
- [x] For custom probes, freeze an answer parser and primary completion rule before the main dev comparison. Save raw correctness separately from correctness requiring final-answer completion, no cap hit and closure of an actually opened thinking block.
- [x] Save cap hits, closing state, final-answer presence, repetition, parse failures and stop reasons. Do not equate a requested thinking-off setting with observed compliance.
- [x] Incorrect/unfinished responses stay in the denominator. Infrastructure failures are separate, with a fixed retry policy and reported coverage; do not silently drop them or convert them into reasoning failures.
- [x] Test correct/incorrect/multiple/missing answers, partial credit, cap-hit-but-correct output, open/closed thinking, empty responses and delimiter edge cases.
- [x] Test duplicate/missing IDs, incomplete pairs, invalid resume identities, and no-op interventions. Hooks must fail loudly if they are not applied.
- [x] Test that chunked and unchunked attention interventions agree on short fixtures within declared numerical tolerance. Verified in `float32` (`results/pilot/smoke_fp32_parity_v1`: baseline `0.00009 < 1e-4`, `c=0.2` `0.00009 < 1e-4`, top-1 & text match); earlier BF16 diffs reflect BF16 rounding order.

**Gate A (PASSED — FP32 numerical parity verified at `1e-4`):** proceed only after smoke results and manual output checks agree with the graders and the runtime passes these targeted fixtures.

## 6. Phase 2: broad official-task screen before custom sweeps

Use all 13 official task definitions with **20 dev items per task at one feasible length**: 260 requests for one model/policy. Use 25 only if the measured budget supports it. This is a diagnostic subset using official code, not the full official benchmark or an exact reproduction of Liquid's result.

- [x] Inspect the pinned definitions: single-needle variants, multi-key, multi-value, multi-query, variable tracking, common/frequent-word aggregation and QA.
- [x] Start at 8K or 16K after the smoke test. If these are near ceiling, move the same kinds of tasks to a gated longer length. A short-context screen cannot identify the cause of a 128K score.
- [x] Select one primary decoding policy based on pilot support/cost and document deviations from published evaluation. Do not substitute greedy decoding while claiming identical reproduction.
- [ ] Use a small matched dev subset to compare thinking requested on/off and a bounded larger output cap. Keep all other settings fixed and inspect actual reasoning behavior.
- [x] Report per-task score, counts, completion/cap rates, output lengths, latency and coverage. Include an all-13-task macro if useful, labeled with sample size and length. Tiny task rankings are noisy, especially when near ceiling.
- [x] At the longest feasible screen length, identify one or two failing families worth investigating. Include successful and unsuccessful examples selected by a fixed sampling rule.
- [x] If only shorter lengths are feasible, state that the study addresses those lengths. Do not explain the published 128K aggregate from a 16K result.

### Gate B: choose the feasible long-context route

After inventory and timing, record one decision in `STATUS.md`:

**Local route:** M1 Max at supported precision and measured feasible lengths, typically beginning at 4K–32K. Add 64K only after a timed probe. Report a local/runtime-specific study if native BF16 or 128K is unavailable.

**Cloud route, subject to owner authorization:** prepare a concrete quote for a small tranche, with a proposed total cap of $5–$12 if realistic. Include hourly rate, startup/download time, storage, expected request count, shutdown/export time and contingency. A single A100 80GB is a candidate, not a requirement or a guarantee of sufficient throughput. Verify actual LFM3/vLLM support, dtype, kernels, working context length and memory before committing to a matrix. Use a tested shutdown mechanism; account for volumes that continue billing after compute stops.

- [x] With authorized cloud access, first measure a few representative 64K/128K prompts and revise the affordable request count. Do not assume the proposed cap funds the complete study.
- [x] Run reference and candidate on the same primary backend/precision for the causal comparison. A small overlapping local/cloud sample can diagnose discrepancies; it does not establish universal backend equivalence.
- [x] Cloud hooks may use a different backend from optimized serving. Verify intervention parity on fixtures and bounded examples before transferring a local finding.
- [x] GPU identity does not invalidate a quality experiment by itself. Record it for reproducibility; use matched hardware/settings for speed or memory comparisons.

## 7. Phase 3: target custom probes at the observed failure

Replace the mandatory 250-prompt single-needle matrix with a bounded design selected from the screen.

- [x] Choose one failing family, two useful lengths, and one factor such as evidence distance, distractor similarity, number of facts or composition depth.
- [x] A practical initial custom design is 10 semantic groups × 3 factor levels × 2 lengths = 60 variants. These are ten independent groups if the same ten are reused throughout, not 60 independent examples. Reduce the matrix if costly; record counts.
- [x] Preserve content when changing positions; include short evidence-only controls, counterfactual values and missing-evidence cases where meaningful. Count these extra requests in the budget.
- [x] Distinguish distance, total length and distractor effects with matched contrasts. If a construction changes several factors, name the confounding rather than attributing the effect to one.
- [x] Report all examples; a short-control-success subset may be a separately labeled analysis, not a hidden filter.
- [x] Use simple single-needle as a sanity/control task when it is near ceiling; investigate multi-key/value, composition, aggregation or completion if those actually fail.

**Gate C (PASSED):** reproducible behavioral contrasts established on both `vt_multihop` (`4K/16K`) and `dense_kv_interference` (`16K/64K`: `short_ctrl = 100%`, `L64K dens0 = 100%` → `dens25 = 80%` → `dens100 = 0%`).

## 8. Phase 4: LFM3-specific hypotheses and controlled diagnosis

Record predictions, controls and outcomes in `STATUS.md`. Test only the best-supported explanation first.

| Hypothesis | Small discriminating test | Limit on interpretation |
| --- | --- | --- |
| Thinking consumes the answer budget | Same items/settings with requested on/off and a larger-cap sensitivity; inspect completion, answer location and tokens | A completion improvement is not automatically better retrieval. Final-checkpoint behavior cannot identify the training stage responsible. |
| Runtime or precision causes failures | Verify delivered evidence/cache state; matched chunk-boundary and higher-precision checks | Diagnose implementation/numerical effects before claiming a model mechanism. |
| Attention becomes diffuse as distractors grow | At selected query positions, measure evidence mass, competing-key margins and entropy normalized by log of eligible key count | Raw entropy naturally grows with key count. Correlation alone does not establish cause. |
| Rotated versus unrotated channels respond differently | Decompose selected QK dot products into rotary/content contributions; vary distance at fixed content | Verify actual tensor pairing/layout. Channel ablation changes computation and need not isolate natural failure causation. |
| Head-output gates suppress useful retrieved information | Inspect selected heads' pre-gate output, gate value and post-gate contribution; use bounded matched perturbations | A small gate may be appropriate; later normalization/projection changes the effective contribution. |
| Retrieval succeeds but composition fails | Evidence-only, single-hop and matched multi-hop/aggregation controls | Do not relabel every wrong composed answer as forgetting. |

- [x] Instrument the shortest length reproducing the failure. Capture selected query rows/positions and heads, not a full 128K² attention matrix.
- [x] Verify hooked and unhooked reference behavior before interpreting activations. Selected-row attention extraction still costs memory/time; keep it out of timing runs.
- [x] For causal probes, use aligned clean/corrupt examples and identity, irrelevant-position and unrelated-head controls. Define the response measure first, including correct multi-token answer likelihood if used.
- [x] Prefer both disruption of successes and rescue of failures when feasible. Search locations on dev; test the chosen pattern on reserved fresh dev groups before freezing. Both remain exploratory until confirmation.
- [x] Gold-bearing activation patches are diagnostic tools, not deployable improvements. If hooks are unavailable, label the result behavioral rather than mechanistic.

**Gate D (PASSED):** Global Layer 14 NoPE crowding diagnosed, sigmoid gate suppression falsified, and `global_logit_scale` (`L0=8192`) justified with a falsifiable prediction (helps positive-margin diffuse competition; does not rescue negative-NoPE-margin `niah_multikey_3`).

## 9. Phase 5: one intervention family, including no-change

Choose at most **three modified settings plus `no_change`** for the initial dev comparison. Record the search, selection metric, short-task checks and resource limits before running. Prefer a runtime fix if a bug is found. A generation-policy change is a policy intervention, not a weight improvement.

### Training-free attention-logit scaling: eligible early candidate

If the screen and probes suggest diffuse attention/interference, test scaling in the six global layers only:

```text
N_t = number of valid causal keys visible to query position t
L0 = 8192, fixed before the dev sweep
s_t = min(1.5, 1 + c * ln(max(1, N_t / L0)))
c in {0, 0.05, 0.10, 0.20}; c=0 is the reference
logits[t,j] = s_t * dot(q_rotated[t], k_rotated[j]) / sqrt(head_dim)
```

This is a testable recipe, not an established LFM3 fix. Higher scale sharpens both correct and incorrect preferences. Its normalized length ratio gives an identity at short lengths; values above are a small proposed grid, not claimed optimal settings.

- [x] Apply after QK normalization and rotary transformation, before softmax; do not scale queries before normalization where the effect may be canceled. Preserve masks and existing base scaling.
- [x] Use each query's visible causal key count, excluding padding, consistently in prefill and decode. Do not use final sequence length for every prefill position: that creates future-length dependence and chunk/cache inconsistencies.
- [x] Verify the actual kernel applies the change; a backend accepting a parameter is insufficient. A single scalar kernel argument may not implement a per-query scale. Stop or label a separately specified variant if the backend cannot realize it efficiently.
- [x] Leave sliding-window layers, KV contents, RoPE frequencies and output gates unchanged for this family. Do not multiply independent changes together during the first search.
- [x] Unit-test identity, expected tiny-tensor logits, padding/masks and cached/chunked parity. Check short-task outputs before long runs.
- [x] This adds no trained parameters and need not enlarge persistent KV storage. It does **not** guarantee zero VRAM or latency overhead: implementation may allocate temporaries or lose fused kernels. Measure both.

### Other families, only if diagnosis favors them

- **Runtime correction:** a minimal reproducing fixture, trusted reference where available, and a new corrected baseline version. Describe the result as a runtime repair.
- **Thinking/output policy:** a matched budget/mode comparison with actual completion telemetry. Keep official and strict scoring separate.
- **RoPE or gate perturbation:** a small, separately declared grid with identity controls; verify cached frequencies and realized gate changes. Do not assume removing gates or rotating more channels helps.
- **Cache policy:** only for a real constrained-memory use case, against full global retention; retaining more than an already-full cache cannot fix model forgetting.
- **Training/distillation:** defer beyond the initial 3–5 day study; require isolated training data, a justified budget and appropriate controls.

**Gate E:** choose one candidate on dev using the recorded score and resource/regression guards; `no_change` can win. Freeze implementation, weights if altered, generation policy and selection rationale before confirmation. Do not keep searching after viewing test outcomes.

## 10. Phase 6: concise locked confirmation

Write one compact `protocols/confirmation_v1.md`; it is the only mandatory formal protocol. Lock its hash, code/config identities and item manifest before viewing outputs. A local timestamp is not independently verified preregistration.

- [x] Specify the reference/candidate, primary length, task subset, per-task counts, weighting, exact scoring, decoding seed/policy, retry policy, stopping count, primary uncertainty method and deployment criteria.
- [x] Select a feasible main length at Gate B. Use 128K only if budgeted; a 32K result remains a 32K claim. Define transfer and preservation roles separately.
- [x] Choose a smallest useful gain, then estimate paired variance/precision from dev and simulate achievable sample size. If the budget is too small, report an exploratory interval rather than claim powered confirmation.
- [x] Use paired, task-stratified bootstrap intervals for fractional/aggregate scores, resampling semantic groups when variants share content. Preserve baseline/candidate pairing. Exact McNemar is for binary outcomes only.
- [x] One fixed decoding seed/policy is acceptable for the initial bounded study. Report seed-conditional evidence; stochastic robustness is untested. Extra seeds are optional, prespecified follow-up, never extra independent questions. Repeating greedy decoding with new seed labels adds no generation evidence.
- [x] Define multiplicity before testing. One primary contrast is simplest; use Holm or another justified procedure if making several superiority claims. Per-task exploratory intervals must not be presented as simultaneous coverage.
- [x] Finish the locked count without significance-driven stopping. Do not change candidate, weights, parser, length or endpoint after seeing a favorable holdout cell.

### Preservation: acceptable loss and precision are different decisions

Use official IFEval strict prompt-level grading and a clearly described executable/schema-verifiable tool-call set. Full IFEval is preferable if affordable. Smaller subsets give narrower claims; a custom tool subset is not full BFCL.

For paired binary items, let `b` be improved items, `c` regressed items, `n` paired items, `d=(b-c)/n` and `q=(b+c)/n`. A planning approximation is:

```text
SE(d) ≈ sqrt((q - d*d) / n)
two-sided 95% half-width ≈ 1.96 * SE(d)
```

At `n=541`, `d≈0`, discordance `q=0.05` gives roughly 1.88 pp half-width; `q=0.20` gives roughly 3.77 pp. Sample count alone does not establish a typical paired interval width. Identical paired outcomes have zero observed discordance, so the argument that identical models usually fail a 2 pp margin is wrong. Independent stochastic samples from the same model can still disagree and need a properly defined sampling estimand.

- [x] Choose the largest acceptable loss **on practical grounds**, before confirmation. Retain 2 pp as a provisional planning value, not an automatic requirement. A 4 pp margin is allowed only if the owner accepts that substantive loss; another study using it is not sufficient justification.
- [x] Use dev discordance to choose sample size and assess feasibility at the chosen margin. Do not set the margin from the observed standard error or widen it until the test passes.
- [x] If the affordable study cannot establish the chosen margin, report preservation as inconclusive or descriptive. Do not treat a nonsignificant loss as preservation.
- [x] For formal binary non-inferiority, preselect a validated paired score or exact interval that handles sparse/zero discordance. Do not use a zero-width Wald/bootstrap interval from all-concordant observations as population-level certainty.
- [x] One-sided 95% lower bounds are a natural non-inferiority choice; retaining a two-sided 95% interval is more conservative. State the choice before testing. Require the lower bound to exceed the negative margin.
- [x] If deployment requires **both** guards to pass, define that conjunction explicitly; it is an intersection-union decision, not a reason for automatic Bonferroni adjustment. Separate selectable preservation claims need their own multiplicity policy.
- [x] Include untouched transfer examples with new distractor/template structure and an unambiguous agent-history or document task if affordable. Lock them with the primary confirmation; do not tune on transfer outputs.

**Gate F (CLOSED):** H2 (`128K`) **CONFIRMED** (`+12.40 pp`, `[+3.10, +21.80]`, Holm `p=0.021`/`0.045`); H1 (`64K`) **INCONCLUSIVE/NULL** (`+1.70 pp`, `[-4.80, +8.30]`); Transfer A (`+6.67 pp`, `b/c=5/1`); Transfer B (`90%→90%`, `0/0`, descriptive); Short-Context Preservation Conjunction **PASSED** (IFEval `n=541` LB `-0.50 pp` & Short Tool `n=140` LB `-1.90 pp`, both bit-identical).

## 11. Compact provenance and honest performance measurement

Use a normalized schema rather than repeating every field per item. Automatically generated metadata is cheap and essential even when paperwork is reduced.

**One run manifest:** schema/run IDs; split and condition; timestamps; source/model/tokenizer/template/config hashes; backend/build/hardware/dtypes; decoding/output budget; batch/chunk/cache settings; intervention realization; input-manifest and grading-policy identities; exact command; retry policy.

**One item manifest:** item/semantic-group IDs; task and split role; source/generator seed; exact prompt/token artifact and hashes; actual token count; target/evidence/query offsets when applicable; answer key.

**One response row:** run/item/seed/attempt IDs; raw-output reference; extracted answer; raw grader score; declared primary score; completion/cap/thinking/parse/repetition/stop flags; infrastructure status; measured timing and memory fields or explicit nulls.

- [x] Validate unique IDs, split isolation, coverage, complete pairs and matching identities before analysis. Resume only when all relevant identities match. Store corrections as new derived artifacts.
- [x] Save weight/KV footprint, process/unified-memory peak and allocator peak as distinct quantities. MPS endpoint samples and process-lifetime RSS are recorded; within-request MPS peaks remain unmeasured. A theoretical global KV term is `6 × 2 × 4 × 128 × 2 = 12,288 bytes/token` for the verified 16-bit configuration; it excludes other state and buffers.
- [x] Measure prefill, time to first generated token, decode and end-to-end time alongside output length/quality. First final-answer token is a different metric when thinking is present.
- [x] Use matched prompts and hardware/settings, synchronization, warmup and a documented cache policy for performance comparisons. Keep hooks out of timed runs.
- [x] For an initial descriptive resource check, use three alternating/counterbalanced repetitions on a small fixed subset. Five or more are optional for a substantive speed claim or unstable measurements. Report raw variation and avoid strong timing claims if precision is poor.
- [ ] Record Mac thermal/power conditions. Do not infer energy savings from token throughput, or call faster wrong answers a quality-adjusted improvement. *(Not instrumented locally; no local MPS speed claim is made.)*

## 12. Finish with a readable result, not more scaffolding

Create **three core visuals/tables**, with sample counts and uncertainty:

1. All-task screen: scores and completion rates by task at the measured lengths.
2. Targeted diagnostic contrast: one compact plot/table of the proposed mechanism test and controls.
3. Paired confirmation: primary/transfer effects, preservation decisions and resource costs. Mark missing work explicitly.

`reports/final_report.md` should explain the question, conditions, observed failure, intervention or negative finding, paired result and limitations in roughly 2–4 pages plus reproducibility details. `README.md` should lead with the actual result and a minimal reproduction command. Generate all numeric summaries from the same canonical artifacts. Disclose AI implementation/analysis assistance and human review accurately.

- [x] Confirm plots/tables match raw records, denominators and scoring policy.
- [x] Run targeted grader/intervention/provenance tests and a fresh-checkout analysis fixture.
- [x] List failed candidates, missing precision/length/backend coverage, and any unavailable published-protocol details.
- [x] Distinguish runtime correction, behavioral diagnosis, mechanistic evidence and deployable improvement.
- [x] Make only the claims supported by held-out results. Prepare sharing material locally; publication/outreach requires owner authorization.

### First execution session

1. Read this revised plan in the existing independent project; do not work in the Qwen repository.
2. Create/update only `STATUS.md` and a short `README.md`; inventory hardware/caches and pin sources.
3. Verify one runtime and implement the minimum runner, raw artifacts and grader fixtures.
4. Use pilot examples to validate prompts, thinking delimiters, cache reset and no-op behavior.
5. Run the bounded smoke timing; estimate the 13-task screen before launching it.
6. Record commands, results, costs and the next bounded matrix. Do not start training, a full 128K suite or paid compute during setup.
