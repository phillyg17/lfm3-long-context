# LFM3 retrieval Phase 2 | Neon handoff

## Current assignment — Phase 2A only

Test whether changing how LFM3 starts or decodes its answer improves **free-answer accuracy at 32K**. Implement the experiment, run it under the available authorization, check the outputs, and stop after the development report. This replaces the earlier attention-first Phase 2 proposal in [the follow-up plan](../../todo_retrieval_followup.md). Its general controls still apply. Do not start a new rental, reuse an old pod, or spend credits without explicit Phase 2 authorization from the owner. The prior RunPod authorization covered Phase 1B.

Work in `/Users/phillyg/Desktop/Gemma 4/lfm3_long_context`. Read [Phase 1B §§3–5](../../reports/retrieval_v3/phase1b/report.md), [its protocol](../../protocols/retrieval_v3_phase1b.md) and [STATUS §12](../../STATUS.md). Preserve all existing work, including untracked files. Use new scripts, tests and dedicated `phase2a/` folders under `data/retrieval_v3/`, `results/retrieval_v3/` and `reports/retrieval_v3/`. Keep previous protocols, raw evidence, reserved splits, runners, weights and scorers unchanged.

**Why this test.** On four RunPod tables the correct UUID outranked one alternative on 7/8 prompts at 32K, but only 1/8 free answers was correct. One response quoted the correct binding before returning the first value. A correct pairwise preference does not prove successful retrieval across 560 rows. We have no causal evidence that header attention produces the errors. Do not use historical accuracy as the control for this test.

## 1. Prepare locally before any GPU rental

1. Record `git status --short`. Run `.venv/bin/python -m unittest discover -s tests -q` and retain output. The review baseline was 78 passing tests. Inspect `src/lfm3_lc/phase1b.py`, `runner.py`, `retrieval_v3.py`, `final_answer_scorer.py` and the Phase 1B preparation and evaluation scripts. Reuse the generator and frozen scorer through a new entry point. Skip candidate scoring and attention probes here.
2. Generate one timing table (seed 320000) and four **fresh** development tables (320100–320103) at 32K only. Use the same 560-row layout, UUID syntax, two middle bindings and final question as Phase 1B. Counterbalance their order across tables. Each table supplies q1 and q2, differing only in the requested key. Assert identical body bytes, question offsets and rendered token lengths within each pair and condition. Verify each binding and response boundary after tokenization. Save prompts, group and item IDs, spans, token lengths and SHA256 hashes. Reject cross-split prompt or UUID collisions, explicitly including Phase 1B pilot and evaluation and prior isolation manifests. Keep reserved sets sealed. Reserve seeds 320200–320299 for later confirmation.
3. Pin `LiquidAI/LFM3-1.7B` revision `f382538cba9c99c6706a608e91c567c7b530b751`, fingerprint `877972c76376710f377f06b5`, BF16, SDPA, 4,096-token prefill chunks, thinking off and 4,096 **newly generated** tokens in every scored condition. Keep EOS handling and all other sampling settings fixed. No attention hooks, RoPE changes, forced UUID digits, constrained choices, early truncation, reranking, tools or training.
4. Before scoring, freeze `protocols/retrieval_v3_phase2a.md` with exact template and prefix bytes, token IDs, dataset, scorer, code and model hashes, device, software, order, seeds, metrics, thresholds, exclusions, resource limits and stop rules. Bind the protocol digest to the run manifest. Record any later deviation without rewriting the frozen document.

## 2. Run a paired 2 × 2 experiment

| Arm | Decoding | Assistant prefix after the rendered prompt |
| --- | --- | --- |
| A, baseline | Sample, temperature 0.6, top-p 0.95 | Empty |
| B | Greedy argmax, sampling disabled | Empty |
| C | Same sampling as A | Literal `Answer:` |
| D | Same greedy rule as B | Literal `Answer:` |

Append the exact seven ASCII bytes `Answer:` immediately after the rendered `</think>` with no added spaces or line breaks. Do not change the user message or reapply the template. Verify the rendered input tokens before the added prefix are unchanged. Never provide a candidate, key hint or value in the prefix. Save the prefix separately from generated tokens. Verify A reproduces the original runner on an unscored example with the same seed, prompt and device.

- Use one backend throughout development. Derive the sampling seed with `derive_group_seed(base_group_id, 42)`, shared by both queries and sampled arms within each table. Reset RNG and cache on every request. Rotate ABCD, BCDA, CDAB and DABC across tables. Alternate the first query across tables and reverse the arm order on the second query.
- **32 scored generations** = 4 tables × 2 queries × 4 arms. Use the separate timing table for smoke and parity checks, including a short run through each arm. Only the timing pilot may use a smaller cap. Reforecast using measured prefill and decode speed. Log operational metrics only until the run is complete. Save token IDs, raw text, stop reasons, cap flags, seeds, arm, input/output lengths, latency, throughput and peak CUDA allocated/reserved or sampled MPS memory.
- Use exclusive writes and resumable table batches. Reject wrong hashes, duplicate IDs, mixed backends, missing cells or stale caches. Verify all 32 cells before scoring. If interrupted, preserve the partial data and label the run incomplete. No dropping hard prompts or replacing seeds.
- Add tests for isolation, q1/q2 pairing, deterministic arm order, seed reset, prefix boundaries, greedy argmax, baseline parity, no reference leakage, blinded operational logs, resume safety, missing cells, capped answers and budget cutoff. Run the full suite again.

## 3. Time and cost

| Work | Planning estimate | Incremental cloud charge |
| --- | --- | --- |
| Local preparation, tests, dry run and analysis | 45–90 min of agent work | $0 |
| Preferred if explicitly authorized, one RTX PRO 4500 | About 41 min generation at the old average, plus 5–10 min setup, pilot and sync | About $0.55–$0.62 at an illustrative $0.72/h, before storage |
| Local M1 Max alternative | Allow 1–3 h for generation, then revise with the pilot | $0 |

Phase 1B averaged 77.07 seconds per 32K free generation on that GPU. All four arms could differ. If every response reaches 4,096 tokens at the prior 36.3 tokens/s plus 1.76 seconds of prefill, the 32 generations alone take about 61 minutes. The estimates are planning scenarios. No cost or speed is guaranteed.

**Default to $0 in new cloud spend.** If the owner has not authorized a Phase 2 rental, use the M1 Max with restartable batches under two hours, and report MPS separately. Complete the whole screen on one device. If the owner selects RunPod, use the approved all-in limit, with **$0.75 proposed for the screen**. Check balance, actual rate, storage, startup and shutdown before launch. Include pilot and failed attempts. Use a hard deadline, independent shutdown safeguard and a buffer for export. If the forecast with contingency exceeds the limit, use MPS for the whole scored screen before starting CUDA scoring. If interrupted during CUDA scoring, do not mix in MPS results. Verify exported hashes before terminating an authorized study pod, confirm termination and log actual charges or mark billing pending. No top-ups, Modal or other jobs.

## 4. Grade and decide

- **Primary comparison:** D minus A on `final_answer_correct_v1`. Grade the model-generated continuation alone with the original prompt text in every arm. Extract before looking at references. Keep caps, refusals, clarifications, malformed UUIDs and wrong answers in the denominator. Also grade the full displayed answer including any fixed prefix as a sensitivity check. List every disagreement. A score gain caused solely by the supplied marker does not qualify.
- Report A, B, C and D out of eight, both queries correct out of four, wins and losses per table, and percentage-point changes. Show B−A and D−C for decoding, C−A and D−B for prefixing, and the interaction (D−C)−(B−A). Treat these other contrasts as exploratory. Bootstrap 10,000 paired draws over **whole tables** with seed 42. Four tables give very limited uncertainty estimates. Do not claim general benchmark improvement.
- For each answer record the extracted source row, first-value errors, key echoes, wrong values, invented UUIDs, mentions of the correct value before an incorrect final answer, cap hits, first UUID offset, mean and median output length, latency and memory. Separate shorter answers from accuracy gains.
- **Proposed screening rule, freeze before scoring.** An alternative qualifies for fresh confirmation if it gains at least 2 net correct answers over A, improves the number correct on at least 2 different tables, has no increase in cap hits, and still has a positive gain when scoring the displayed answer. Rank qualifying arms by net gain, then by fewer losses, lower median latency and finally B, C, D in that order. Report the primary D−A contrast even if a different arm wins. If none qualify, retain baseline. These thresholds guide follow-up spending only.
- Generate `reports/retrieval_v3/phase2a/report.md` with item and table CSVs, a machine-readable summary, a paired accuracy/latency plot, exact commands, test output, hashes and elapsed time/cost. Generate numeric tables from the saved rows. Recompute grades, verify every displayed count and check every hash after final writes. Update `STATUS.md`. End with one decision and **stop for review**.

## 5. Later decisions only

- **If an arm qualifies**, lock one candidate before seeing fresh results. Propose paired confirmation on eight new 32K tables with two queries each, fresh sampling seeds, 16K controls including first-row targets and a small 64K transfer check. Compare against a fresh baseline on the same device. Submit a separate cost estimate before any new rental.
- **Phase 2B** should separate distance and competing UUIDs. Use matched total token budgets, change target distance while holding distractor count fixed, then replace distractor rows with token-matched neutral filler at fixed distance. Counterbalance positions and filler content and check spans. Track free accuracy and candidate gaps after 1, 2, 5 and all value tokens.
- **Phase 2C** is conditional on a reproducible failure and a specific attention hypothesis from 2B. Require an intervention, a matched control and a fresh evaluation. Do not automatically launch attention edits, RoPE scaling, LoRA, a full RULER run or deployment.
