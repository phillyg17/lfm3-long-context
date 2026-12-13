# LFM3-1.7B Long-Context Diagnosis and Targeted Intervention Study

Independent mechanistic and empirical study of long-context behavior in **`LiquidAI/LFM3-1.7B`** (24-layer tri-hybrid: 13 gated short convolutions `k=7`, 5 sliding-window GQA layers `W=256`, and 6 global GQA layers with `partial_rotary_factor=0.5`, $\theta=10^6$, QK RMSNorm, and head-wise sigmoid output gates).

**Status:** Gate A numerical chunk parity passed in `float32` (`max_abs_diff = 0.00009 < 1e-4` for both baseline and `c=0.2` global logit scaling); `16K`, `32K` (multikey), `64K`, and `128K` Official RULER dev screens completed (prose-haystack NIAH remains `100.0%` through `128K` with `think=off`; the `128K` cliff is isolated to dense competing-key interference `niah_multikey_2`/`niah_multikey_3`, `cwe`, and `qa_1`/`qa_2`). All Phase 3–6 local tooling, `dev` & untouched `confirm` transfer splits, paired statistical inference (`Tango 1998` + stratified/clustered bootstrap), executable native LFM3 tool-call & official 25/25 Google IFEval preservation suites, Figure 1/Table 1, and turnkey RunPod scripts are ready (`41/41` unit tests passing; see [`STATUS.md`](STATUS.md) and [`todo.md`](todo.md)). High-context Phase 4–6 GPU execution on RunPod is the next step; no confirmed benchmark improvement is claimed yet.

## Pinned Sources
- **Target Model:** [`LiquidAI/LFM3-1.7B`](https://huggingface.co/LiquidAI/LFM3-1.7B) @ `f382538cba9c99c6706a608e91c567c7b530b751`
- **Benchmark Suite:** [`NVIDIA/RULER`](https://github.com/NVIDIA/RULER) @ `db43f92ff634bbce1c33d1fb15858aec4bba509a`

## Quick Verification (No Model Weights Required)
```bash
python3 -m unittest discover -s tests -v
```
