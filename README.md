# LFM3-1.7B Long-Context Diagnosis and Targeted Intervention Study

Independent mechanistic and empirical study of long-context behavior in **`LiquidAI/LFM3-1.7B`** (24-layer tri-hybrid: 13 gated short convolutions `k=7`, 5 sliding-window GQA layers `W=256`, and 6 global GQA layers with `partial_rotary_factor=0.5`, $\theta=10^6$, QK RMSNorm, and head-wise sigmoid output gates).

**Status:** Gate A numerical parity pending; exploratory `16K` 13-task RULER dev subset completed (`n=260`); Phase 3–4 custom-probe, behavioral evaluation, and mechanistic tooling audited and hardened (`31/31` tests passing). Gate B (length/compute scope), matched-cap `think=off` control, and Gate C behavioral contrasts are pending (see [`STATUS.md`](STATUS.md) and [`todo.md`](todo.md)). No confirmed benchmark gains or causal root causes are claimed yet.

## Pinned Sources
- **Target Model:** [`LiquidAI/LFM3-1.7B`](https://huggingface.co/LiquidAI/LFM3-1.7B) @ `f382538cba9c99c6706a608e91c567c7b530b751`
- **Benchmark Suite:** [`NVIDIA/RULER`](https://github.com/NVIDIA/RULER) @ `db43f92ff634bbce1c33d1fb15858aec4bba509a`

## Quick Verification (No Model Weights Required)
```bash
python3 -m unittest discover -s tests -v
```
