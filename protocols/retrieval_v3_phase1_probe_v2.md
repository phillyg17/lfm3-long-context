# Phase 1 measurement addendum • 15 December 2026

This supplement follows inspection of the original 16K pilot. The [locked protocol](retrieval_v3_phase1_20261215.md) and [original runner](../scripts/run_retrieval_v3_probe.py) are unchanged. The behavioral experiment remains blinded. No prompt, model parameter, generation, head selection, cost limit or existing decision threshold changes.

## Why the measurements need separating

On the pilot at the last question token, the original strongest competitor was in the question in 12 of 24 selected head observations, in repeated formatting or prose in 8 and within a distractor UUID in 4. These observations share two prompts and two arms. They are correlated. The original window ends at the query **key**, so it includes text introducing the query. In variant B the original 75% distractor moved to the first position. Its recorded span follows its identity, making the two legacy landmarks coincide.

## Run instructions

Use the [supplemental runner](../scripts/run_retrieval_v3_probe_v2.py) for Phase 1 measurements. Its SHA256 is `0e7f400f201b13ec2599bd8390939230872095b9c0f3e30ad068347df23fdbbd`. It imports an isolated copy of the locked hook and retains the original measurements under `legacy`. Running it replaces the need for a separate v1 probe job. Preserve any original outputs.

From the project root on the M1 Max after the behavioral batch finishes, run

```sh
.venv/bin/python scripts/run_retrieval_v3_probe_v2.py --audit-only
.venv/bin/python scripts/run_retrieval_v3_probe_v2.py
```

The first command checks tokenizer offsets against the saved prompts at both lengths. The second requires MPS. It runs a four-pass 16K pilot then the 24 scheduled passes on the first six local groups, variants A and B, both arms. Each stage checks uninstrumented vs instrumented full-vocabulary logits for both arms before capture. The stop condition is a top-1 mismatch or maximum absolute difference above 0.0001. Outputs are exclusive under `results/retrieval_v3/phase1_probe_v2/{pilot,local}/`. If a run was interrupted, preserve it and specify a fresh `--out-dir`. No cloud jobs or behavioral reruns are required. Saved legacy maxima alone cannot reconstruct the UUID runner-up when a template token wins.

## Interpretation

- In `probe_records.jsonl` inspect `telemetry_by_role[role][layer][head].uuid`. Keep last question and first answer prediction separate. Use `last_question_pos` for the ranking diagnostic. Every position is a zero-based token index. Body rows start at one.
- `comparisons.any` compares the largest full attention logit over the target key and value with the largest over other UUIDs. `key` and `value` compare like fields. The pool comprises tokens overlapping UUIDs in parsed data rows only. A token can include leading whitespace. Headers, standalone punctuation, boilerplate, repeated question key, instructions and chat suffix are excluded. Both fields of the target row are excluded from all competitor pools.
- Select peaks with total logits, breaking ties by earliest token. For the same two positions, subtract competitor from target separately in the rotated and unrotated channels. The rank is one plus the number of eligible competing tokens strictly ahead. Mass uses the full causal softmax denominator. It is never renormalized over the UUID subset.
- `landmarks.first` and `position75` follow physical rows 1 and 210 at 16K. `original_first` and `original75` follow identities. These two identities exchange positions in B. The transfer audit uses rows 1 and 1,710. Row numbers can stay fixed while token offsets change. Report the observed shifts from the audit, particularly for A/B and A/E.
- `layer14_medians.csv` contains one row per item, arm and query position. Report `legacy_margin` alongside `uuid_margin`, `key_margin` and `value_margin`. Each is the median of the six preselected head margins. Keep groups as the statistical unit. Join with offline labels only after the assigned runs finish. Keep the original ranking test identifiable. A negative legacy margin alone cannot establish wrong-key preference. Flag any disagreement with the supplementary UUID measurement. No retrospective threshold change or training authorization follows from this addendum.

