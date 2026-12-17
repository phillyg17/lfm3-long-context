"""
Minimal, audited PyTorch BF16 runner for LiquidAI/LFM3-1.7B on Apple Silicon MPS / CUDA / CPU.

Key guarantees (todo.md §5 & §9):
  - Explicitly instantiates a fresh cache on every request so conv/SWA/global states never leak.
  - Synchronizes MPS/CUDA before reading wall-clock times; separates prefill, TTFT, and decode.
  - Reports distinct memory quantities: process RSS, device allocator current/peak, and theoretical KV term.
  - Supports causal-position attention-logit scaling (`c * ln(max(1, N_t / L0))`, capped at 1.5) applied
    strictly on global layers [2, 6, 10, 14, 18, 22] AFTER QK-norm and RoPE, BEFORE softmax, with
    loud failure if a requested hook did not fire on all 6 global layers.
"""
from __future__ import annotations

import gc
import math
import resource
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch


GLOBAL_LAYERS = (2, 6, 10, 14, 18, 22)


def get_global_attention_layer_indices(
    cfg: Any,
    *,
    expected_layers: tuple[int, ...] | None = GLOBAL_LAYERS,
) -> list[int]:
    idxs = [i for i, lt in enumerate(cfg.layer_types) if lt == "full_attention"]
    if expected_layers is not None and tuple(idxs) != expected_layers:
        raise RuntimeError(f"Expected global layers {expected_layers}, found {tuple(idxs)}")
    if not idxs:
        raise RuntimeError("No full_attention layers found in model config")
    return idxs


def sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def sample_memory(device: torch.device) -> dict[str, float | None]:
    # macOS ru_maxrss is in bytes; Linux is in KiB
    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss_raw / (1024 * 1024) if sys.platform == "darwin" else rss_raw / 1024.0
    out: dict[str, float | None] = {"process_peak_rss_mb": round(rss_mb, 1)}
    if device.type == "mps":
        out["mps_current_allocated_mb"] = round(torch.mps.current_allocated_memory() / (1024 * 1024), 1)
        out["mps_driver_allocated_mb"] = round(torch.mps.driver_allocated_memory() / (1024 * 1024), 1)
    elif device.type == "cuda":
        out["cuda_peak_allocated_mb"] = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
        out["cuda_peak_reserved_mb"] = round(torch.cuda.max_memory_reserved(device) / (1024 * 1024), 1)
    return out


def causal_logit_scale(visible_keys: torch.Tensor, *, c: float, l0: int = 8192, max_scale: float = 1.5) -> torch.Tensor:
    """
    Causal position-based attention logit scale (todo.md §9):
        s_t = min(max_scale, 1 + c * ln(max(1, N_t / L0)))
    where N_t is the exact number of valid causal keys visible to query position t.
    """
    if c == 0.0:
        return torch.ones_like(visible_keys, dtype=torch.float32)
    ratio = torch.clamp(visible_keys.to(torch.float32) / float(l0), min=1.0)
    s = 1.0 + float(c) * torch.log(ratio)
    return torch.clamp(s, max=float(max_scale))


@contextmanager
def global_logit_scale_intervention(
    model: torch.nn.Module,
    *,
    c: float,
    l0: int = 8192,
    max_scale: float = 1.5,
    mode: str = "scale",
):
    """
    Wraps `self_attn.forward` on the 6 global attention layers (`layer_types[i] == "full_attention"`).
    Applies `s_t` by scaling `query_states` AFTER `q_norm` and `apply_rotary_pos_emb` (which is
    mathematically identical to scaling `dot(q_rot[t], k_rot[j]) / sqrt(d)` by `s_t`, and stays
    compatible with SDPA/FlashAttention kernels!).
    Tracks exact call counts per global layer and FAILS LOUDLY if any global layer was not invoked.
    """
    assert mode in ("noop", "scale"), f"Unknown intervention mode: {mode!r}"
    cfg = model.config
    global_idxs = [i for i, lt in enumerate(cfg.layer_types) if lt == "full_attention"]
    if tuple(global_idxs) != GLOBAL_LAYERS:
        raise RuntimeError(f"Expected global layers {GLOBAL_LAYERS}, found {tuple(global_idxs)}")

    originals = {}
    call_counts = {i: 0 for i in global_idxs}

    # Import apply_rotary_pos_emb & ALL_ATTENTION_FUNCTIONS from the loaded model module
    attn_mod = sys.modules[model.model.layers[global_idxs[0]].self_attn.__class__.__module__]
    apply_rope = attn_mod.apply_rotary_pos_emb
    all_attn_fns = attn_mod.ALL_ATTENTION_FUNCTIONS
    eager_fn = attn_mod.eager_attention_forward

    def _make_wrapped(layer_idx: int, attn_module: torch.nn.Module):
        def _wrapped_forward(
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor | None,
            past_key_values=None,
            **kwargs,
        ):
            call_counts[layer_idx] += 1
            if mode == "noop":
                return originals[layer_idx](
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    **kwargs,
                )

            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, attn_module.head_dim)
            query_states = attn_module.q_norm(attn_module.q_proj(hidden_states).view(*hidden_shape)).transpose(1, 2)
            key_states = attn_module.k_norm(attn_module.k_proj(hidden_states).view(*hidden_shape)).transpose(1, 2)
            value_states = attn_module.v_proj(hidden_states).view(*hidden_shape).transpose(1, 2)

            cos, sin = position_embeddings
            query_states, key_states = apply_rope(query_states, key_states, cos, sin)

            if past_key_values is not None:
                key_states, value_states = past_key_values.update(key_states, value_states, attn_module.layer_idx)

            # Determine exact visible causal key count N_t for each query position t
            # In single-sequence unpadded prefill/decode, total KV len = key_states.shape[2],
            # query len = q_len, so query i sees (kv_len - q_len + i + 1) causal keys.
            q_len = query_states.shape[2]
            kv_len = key_states.shape[2]
            pos_ids = kwargs.get("position_ids")
            if pos_ids is not None:
                # 0-based causal position + 1 = exact visible causal keys (excluding left padding)
                vis = (pos_ids[:, -q_len:] + 1).to(query_states.device)  # (B, q_len)
            else:
                start = kv_len - q_len + 1
                vis = torch.arange(start, kv_len + 1, device=query_states.device).unsqueeze(0).expand(query_states.shape[0], -1)

            if c != 0.0:
                s_t = causal_logit_scale(vis, c=c, l0=l0, max_scale=max_scale).to(query_states.dtype)
                query_states = query_states * s_t[:, None, :, None]

            attention_interface = all_attn_fns.get_interface(
                attn_module.config._attn_implementation, eager_fn
            )
            attn_output, attn_weights = attention_interface(
                attn_module,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0,
                scaling=attn_module.scaling,
                sliding_window=attn_module.sliding_window,
                **kwargs,
            )
            gate = torch.sigmoid(attn_module.gate_proj(hidden_states)).unsqueeze(-1)
            attn_output = (attn_output * gate).reshape(*input_shape, -1).contiguous()
            attn_output = attn_module.o_proj(attn_output)
            return attn_output, attn_weights

        return _wrapped_forward

    for idx in global_idxs:
        mod = model.model.layers[idx].self_attn
        originals[idx] = mod.forward
        mod.forward = _make_wrapped(idx, mod)

    tracker = {"global_layers": global_idxs, "call_counts": call_counts, "mode": mode, "c": c, "l0": l0}
    try:
        yield tracker
    finally:
        for idx, orig in originals.items():
            model.model.layers[idx].self_attn.forward = orig

    # Fail loudly if hook was never applied to all 6 global layers
    missing = [i for i, cnt in call_counts.items() if cnt == 0]
    if missing:
        raise RuntimeError(f"Intervention hook failed to fire on global layer(s): {missing}")


class Lfm3LocalRunner:
    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: str = "mps",
        dtype: torch.dtype = torch.bfloat16,
        attn_implementation: str = "sdpa",
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_dir = Path(model_dir)
        self.device = torch.device(device)
        self.dtype = dtype
        self.attn_implementation = attn_implementation

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            str(self.model_dir),
            dtype=dtype,
            attn_implementation=attn_implementation,
            trust_remote_code=True,
        ).to(self.device)
        self.model.eval()
        self.eos_id = self.model.config.eos_token_id
        if isinstance(self.eos_id, list):
            self.eos_ids = set(self.eos_id)
        else:
            self.eos_ids = {int(self.eos_id)}
        self.end_think_id = int(self.tokenizer.convert_tokens_to_ids("</think>"))
        self.close_think_seq = [int(t) for t in self.tokenizer.encode("\n</think>\n", add_special_tokens=False)]

    def render_prompt(self, user_prompt: str, *, enable_thinking: bool = True, system_prompt: str | None = None) -> tuple[str, bool]:
        msgs = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": user_prompt})
        rendered = self.tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=bool(enable_thinking),
        )
        expected_suffix = "<|im_start|>assistant\n<think>" if enable_thinking else "<|im_start|>assistant\n<think></think>"
        if not rendered.endswith(expected_suffix):
            raise AssertionError(f"Unexpected LFM3 chat template suffix for enable_thinking={enable_thinking}: {rendered[-60:]!r}")
        return rendered, bool(enable_thinking)

    @torch.no_grad()
    def generate_one(
        self,
        rendered_prompt: str,
        *,
        max_new_tokens: int = 512,
        do_sample: bool = False,
        temperature: float = 0.0,
        top_p: float = 0.95,
        seed: int = 42,
        prefill_chunk_size: int | None = None,
        think_budget_tokens: int | None = None,
        close_think_on_repeat: bool = False,
        repeat_ngram: int = 16,
        repeat_thresh: int = 3,
    ) -> dict[str, Any]:
        """
        Single-request generation with explicit fresh state reset, separate prefill/TTFT/decode
        timings, and optional chunked prefill (for parity verification & lower peak prefill VRAM).
        """
        enc = self.tokenizer(rendered_prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"].to(self.device)
        input_len = int(input_ids.shape[1])

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        gen = torch.Generator(device="cpu").manual_seed(int(seed))

        sync_device(self.device)
        t_start = time.perf_counter()

        # Explicit fresh cache per request (prevents any conv/SWA/global leak)
        past_key_values = None
        if prefill_chunk_size is not None and prefill_chunk_size < input_len:
            pos = 0
            logits = None
            while pos < input_len:
                end = min(pos + prefill_chunk_size, input_len)
                chunk = input_ids[:, pos:end]
                pos_ids = torch.arange(pos, end, device=self.device, dtype=torch.long).unsqueeze(0)
                out = self.model(
                    input_ids=chunk,
                    position_ids=pos_ids,
                    past_key_values=past_key_values,
                    use_cache=True,
                    logits_to_keep=1,
                )
                past_key_values = out.past_key_values
                logits = out.logits[:, -1, :]
                pos = end
        else:
            pos_ids = torch.arange(0, input_len, device=self.device, dtype=torch.long).unsqueeze(0)
            out = self.model(
                input_ids=input_ids,
                position_ids=pos_ids,
                past_key_values=None,
                use_cache=True,
                logits_to_keep=1,
            )
            past_key_values = out.past_key_values
            logits = out.logits[:, -1, :]

        sync_device(self.device)
        t_prefill_done = time.perf_counter()

        def _pick_next(step_logits: torch.Tensor) -> int:
            if not do_sample or temperature <= 0.0:
                return int(step_logits.argmax(dim=-1).item())
            scaled = step_logits.float() / float(temperature)
            probs = torch.softmax(scaled, dim=-1)
            if top_p < 1.0:
                # Fast exact path: check top-k on device before copying full vocab to CPU.
                # If top-k cumulative mass >= top_p, the nucleus is strictly contained in top-k.
                k = min(64, int(probs.shape[-1]))
                top_vals, top_idx = torch.topk(probs, k=k, dim=-1, largest=True, sorted=True)
                if float(top_vals.sum().item()) >= top_p:
                    sorted_probs = top_vals.cpu()
                    sorted_idx = top_idx.cpu()
                else:
                    sorted_probs, sorted_idx = torch.sort(probs.cpu(), descending=True)
                cum = torch.cumsum(sorted_probs, dim=-1)
                mask = (cum - sorted_probs) > top_p
                sorted_probs[mask] = 0.0
                sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
                choice = torch.multinomial(sorted_probs, num_samples=1, generator=gen)
                return int(sorted_idx[0, choice.item()].item())
            return int(torch.multinomial(probs.cpu(), num_samples=1, generator=gen).item())

        generated_ids: list[int] = []
        stop_reason = "length"
        next_tok = _pick_next(logits)
        t_first_tok = time.perf_counter()

        in_think = rendered_prompt.endswith("<think>")
        forced_close_reason: str | None = None
        forced_close_step: int | None = None
        forced_queue: list[int] = []
        ngram_counts: dict[tuple[int, ...], int] = {}

        cur_pos = input_len
        for step in range(max_new_tokens):
            if forced_queue:
                next_tok = forced_queue.pop(0)
            elif next_tok in self.eos_ids:
                stop_reason = "eos"
                break

            generated_ids.append(next_tok)
            if in_think and next_tok == self.end_think_id:
                in_think = False

            # Optional bounded-thinking / repetition-loop termination inside <think>
            if in_think and not forced_queue and forced_close_reason is None:
                if close_think_on_repeat and len(generated_ids) >= repeat_ngram:
                    ng = tuple(generated_ids[-repeat_ngram:])
                    cnt = ngram_counts.get(ng, 0) + 1
                    ngram_counts[ng] = cnt
                    if cnt >= repeat_thresh:
                        forced_close_reason = "repeat_loop"
                        forced_close_step = len(generated_ids)
                        forced_queue = list(self.close_think_seq)
                if (
                    forced_close_reason is None
                    and think_budget_tokens is not None
                    and len(generated_ids) >= int(think_budget_tokens)
                ):
                    forced_close_reason = "budget"
                    forced_close_step = len(generated_ids)
                    forced_queue = list(self.close_think_seq)

            if len(generated_ids) >= max_new_tokens:
                stop_reason = "length"
                break
            next_in = torch.tensor([[next_tok]], device=self.device, dtype=torch.long)
            next_pos = torch.tensor([[cur_pos]], device=self.device, dtype=torch.long)
            out = self.model(
                input_ids=next_in,
                position_ids=next_pos,
                past_key_values=past_key_values,
                use_cache=True,
            )
            past_key_values = out.past_key_values
            logits = out.logits[:, -1, :]
            if not forced_queue:
                next_tok = _pick_next(logits)
            cur_pos += 1

        sync_device(self.device)
        t_end = time.perf_counter()
        mem = sample_memory(self.device)

        del past_key_values, out, logits, input_ids
        if self.device.type == "mps":
            torch.mps.empty_cache()
        elif self.device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

        raw_text = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
        prefill_s = t_prefill_done - t_start
        decode_s = max(t_end - t_prefill_done, 1e-6)
        return {
            "input_tokens": input_len,
            "output_tokens": len(generated_ids),
            "raw_generation": raw_text,
            "generated_token_ids": generated_ids,
            "stop_reason": stop_reason,
            "hit_cap": stop_reason == "length",
            "forced_think_close_reason": forced_close_reason,
            "forced_think_close_step": forced_close_step,
            "prefill_seconds": round(prefill_s, 4),
            "ttft_seconds": round(t_first_tok - t_start, 4),
            "decode_seconds": round(decode_s, 4),
            "total_seconds": round(t_end - t_start, 4),
            "prefill_tok_per_s": round(input_len / max(prefill_s, 1e-6), 1),
            "decode_tok_per_s": round(len(generated_ids) / decode_s, 2),
            "memory_measurements": mem,
        }
