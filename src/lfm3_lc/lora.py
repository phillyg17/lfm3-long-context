"""
Zero-dependency pure-PyTorch LoRA adapter module for LiquidAI/LFM3-1.7B.

Design invariants:
  - Frozen base weights are never mutated during training (`requires_grad=False`).
  - `set_lora_enabled(model, False)` guarantees bit-identical (`0.0` max diff)
    outputs relative to the unmodified backbone.
  - Adapter weights (`lora_A`, `lora_B`) are stored in FP32 and serialized via
    `safetensors` alongside a SHA256-pinned `adapter_config.json`.
  - `merge_lora()` / `unmerge_lora()` enables zero-overhead inference on a copy
    while keeping the base checkpoint on disk completely untouched.
  - `exact_answer_only_loss()` uses `Lfm3ForCausalLM(..., logits_to_keep=A+1)`
    for bit-identical cross-entropy on assistant answer + EOS tokens while
    reducing 16K `lm_head` activation VRAM from ~12.6 GB to <50 MB.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

from lfm3_lc.provenance import sha256_file, sha256_json

DEFAULT_GLOBAL_LAYERS = (2, 6, 10, 14, 18, 22)
DEFAULT_SLIDING_LAYERS = (4, 8, 12, 16, 20)
DEFAULT_ALL_ATTN_LAYERS = tuple(sorted(DEFAULT_GLOBAL_LAYERS + DEFAULT_SLIDING_LAYERS))
DEFAULT_TARGET_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj")
PINNED_LFM3_FINGERPRINT = "877972c76376710f377f06b5"


@dataclass(frozen=True)
class LoRAConfig:
    r: int = 16
    alpha: float = 32.0
    dropout: float = 0.05
    layer_indices: tuple[int, ...] = DEFAULT_ALL_ATTN_LAYERS
    target_projections: tuple[str, ...] = DEFAULT_TARGET_PROJS
    init_seed: int = 42
    backbone_fingerprint: str = PINNED_LFM3_FINGERPRINT
    schema_version: str = "lfm3_lora_v1"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["layer_indices"] = list(self.layer_indices)
        d["target_projections"] = list(self.target_projections)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LoRAConfig":
        return cls(
            r=int(data["r"]),
            alpha=float(data["alpha"]),
            dropout=float(data.get("dropout", 0.05)),
            layer_indices=tuple(int(i) for i in data["layer_indices"]),
            target_projections=tuple(str(p) for p in data["target_projections"]),
            init_seed=int(data.get("init_seed", 42)),
            backbone_fingerprint=str(data.get("backbone_fingerprint", PINNED_LFM3_FINGERPRINT)),
            schema_version=str(data.get("schema_version", "lfm3_lora_v1")),
        )


class LoRALinear(nn.Module):
    """Drop-in wrapper around a frozen `nn.Linear` adding a trainable FP32 low-rank delta."""

    def __init__(
        self,
        base: nn.Linear,
        *,
        r: int,
        alpha: float,
        dropout: float = 0.05,
        init_generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRALinear expects nn.Linear, got {type(base).__name__}")
        if r <= 0:
            raise ValueError(f"LoRA rank r must be > 0, got {r}")
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(r)
        self.dropout_p = float(dropout)
        self.enabled: bool = True
        self.merged: bool = False
        self._merged_delta_backup: torch.Tensor | None = None

        device = base.weight.device
        # Initialize deterministically on CPU then move to device so CPU/MPS/CUDA share identical init
        a_init = torch.empty((self.r, self.in_features), dtype=torch.float32)
        nn.init.kaiming_uniform_(a_init, a=math.sqrt(5), generator=init_generator)
        self.lora_A = nn.Parameter(a_init.to(device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.r), device=device, dtype=torch.float32))

    def _compute_delta_weight(self) -> torch.Tensor:
        # (out_features, in_features) in FP32
        return (self.lora_B @ self.lora_A) * self.scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled or self.merged:
            return out
        x_in = F.dropout(x, p=self.dropout_p, training=self.training) if self.dropout_p > 0.0 else x
        delta = F.linear(F.linear(x_in.float(), self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(dtype=out.dtype)

    @torch.no_grad()
    def merge(self) -> None:
        if self.merged:
            return
        # Save exact pre-merge base weight clone so unmerge() restores bit-for-bit parity
        self._merged_delta_backup = self.base.weight.detach().clone()
        delta = self._compute_delta_weight().to(device=self.base.weight.device, dtype=torch.float32)
        updated = (self.base.weight.float() + delta).to(dtype=self.base.weight.dtype)
        self.base.weight.copy_(updated)
        self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if not self.merged:
            return
        if self._merged_delta_backup is None:
            raise RuntimeError("Cannot unmerge LoRALinear without saved base weight backup")
        self.base.weight.copy_(self._merged_delta_backup)
        self._merged_delta_backup = None
        self.merged = False


def iter_lora_modules(model: nn.Module) -> list[tuple[str, LoRALinear]]:
    return [(name, mod) for name, mod in model.named_modules() if isinstance(mod, LoRALinear)]


def attach_lora(model: nn.Module, config: LoRAConfig) -> dict[str, LoRALinear]:
    """
    Freeze all backbone weights and attach deterministic `LoRALinear` wrappers to the
    specified attention layers and projections on an `Lfm3ForCausalLM` model.
    """
    if iter_lora_modules(model):
        raise RuntimeError("LoRA adapters are already attached to this model")

    for p in model.parameters():
        p.requires_grad_(False)

    layers = model.model.layers
    layer_types = getattr(model.config, "layer_types", None)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(config.init_seed))

    attached: dict[str, LoRALinear] = {}
    for layer_idx in config.layer_indices:
        if layer_idx < 0 or layer_idx >= len(layers):
            raise IndexError(f"Layer index {layer_idx} out of range for model with {len(layers)} layers")
        if layer_types is not None and layer_types[layer_idx] not in ("full_attention", "sliding_attention"):
            raise ValueError(
                f"Layer {layer_idx} has layer_type={layer_types[layer_idx]!r}, expected attention layer"
            )
        layer = layers[layer_idx]
        if not hasattr(layer, "self_attn"):
            raise AttributeError(f"Layer {layer_idx} has no `self_attn` module")
        attn = layer.self_attn
        for proj_name in config.target_projections:
            if not hasattr(attn, proj_name):
                raise AttributeError(f"Layer {layer_idx}.self_attn has no projection `{proj_name}`")
            base_proj = getattr(attn, proj_name)
            wrapped = LoRALinear(
                base_proj,
                r=config.r,
                alpha=config.alpha,
                dropout=config.dropout,
                init_generator=gen,
            )
            setattr(attn, proj_name, wrapped)
            key = f"model.layers.{layer_idx}.self_attn.{proj_name}"
            attached[key] = wrapped

    if not attached:
        raise RuntimeError("attach_lora attached 0 modules")
    return attached


def set_lora_enabled(model: nn.Module, enabled: bool) -> int:
    mods = iter_lora_modules(model)
    if not mods:
        raise RuntimeError("No LoRA modules attached to model")
    for _, mod in mods:
        if mod.merged:
            raise RuntimeError("Cannot toggle `enabled` while LoRA weights are merged; call unmerge_lora() first")
        mod.enabled = bool(enabled)
    return len(mods)


def merge_lora(model: nn.Module) -> int:
    mods = iter_lora_modules(model)
    if not mods:
        raise RuntimeError("No LoRA modules attached to model")
    for _, mod in mods:
        mod.merge()
    return len(mods)


def unmerge_lora(model: nn.Module) -> int:
    mods = iter_lora_modules(model)
    if not mods:
        raise RuntimeError("No LoRA modules attached to model")
    for _, mod in mods:
        mod.unmerge()
    return len(mods)


def count_lora_parameters(model: nn.Module) -> dict[str, Any]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    lora_params = sum(m.lora_A.numel() + m.lora_B.numel() for _, m in iter_lora_modules(model))
    if trainable != lora_params:
        raise RuntimeError(f"Trainable parameter mismatch: trainable={trainable} vs lora_params={lora_params}")
    return {
        "total_params": int(total),
        "trainable_params": int(trainable),
        "frozen_params": int(total - trainable),
        "trainable_pct": round(100.0 * trainable / max(1, total), 6),
        "num_lora_modules": len(iter_lora_modules(model)),
    }


def save_lora_adapter(
    model: nn.Module,
    config: LoRAConfig,
    out_dir: str | Path,
    *,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mods = iter_lora_modules(model)
    if not mods:
        raise RuntimeError("No LoRA modules attached to save")

    tensors: dict[str, torch.Tensor] = {}
    for name, mod in mods:
        tensors[f"{name}.lora_A"] = mod.lora_A.detach().to(device="cpu", dtype=torch.float32).contiguous()
        tensors[f"{name}.lora_B"] = mod.lora_B.detach().to(device="cpu", dtype=torch.float32).contiguous()

    weights_path = out / "adapter.safetensors"
    safetensors_save_file(tensors, str(weights_path))
    weights_sha = sha256_file(weights_path)

    cfg_payload = config.to_dict()
    cfg_payload["adapter_safetensors_sha256"] = weights_sha
    cfg_payload["param_summary"] = count_lora_parameters(model)
    if extra_metadata:
        cfg_payload["metadata"] = dict(extra_metadata)

    config_path = out / "adapter_config.json"
    config_path.write_text(json.dumps(cfg_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "adapter_safetensors": str(weights_path),
        "adapter_safetensors_sha256": weights_sha,
        "adapter_config": str(config_path),
        "adapter_config_sha256": sha256_file(config_path),
    }


def load_lora_adapter(
    model: nn.Module,
    adapter_dir: str | Path,
    *,
    expected_weights_sha256: str | None = None,
    expected_backbone_fingerprint: str | None = None,
) -> tuple[LoRAConfig, dict[str, LoRALinear]]:
    adir = Path(adapter_dir)
    cfg_path = adir / "adapter_config.json"
    weights_path = adir / "adapter.safetensors"
    if not cfg_path.exists() or not weights_path.exists():
        raise FileNotFoundError(f"Missing adapter files in {adir}")

    cfg_raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    actual_sha = sha256_file(weights_path)
    recorded_sha = cfg_raw.get("adapter_safetensors_sha256")
    if recorded_sha and actual_sha != recorded_sha:
        raise ValueError(f"Adapter weights SHA256 mismatch: {actual_sha} != {recorded_sha}")
    if expected_weights_sha256 and actual_sha != expected_weights_sha256:
        raise ValueError(f"Adapter weights SHA256 mismatch vs expected: {actual_sha} != {expected_weights_sha256}")

    config = LoRAConfig.from_dict(cfg_raw)
    if expected_backbone_fingerprint and config.backbone_fingerprint != expected_backbone_fingerprint:
        raise ValueError(
            f"Backbone fingerprint mismatch: adapter={config.backbone_fingerprint} vs {expected_backbone_fingerprint}"
        )

    attached = attach_lora(model, config)
    state = safetensors_load_file(str(weights_path), device="cpu")

    expected_keys: set[str] = set()
    with torch.no_grad():
        for name, mod in attached.items():
            ka, kb = f"{name}.lora_A", f"{name}.lora_B"
            expected_keys.update((ka, kb))
            if ka not in state or kb not in state:
                raise KeyError(f"Missing LoRA tensor(s) for {name}")
            mod.lora_A.copy_(state[ka].to(device=mod.lora_A.device, dtype=torch.float32))
            mod.lora_B.copy_(state[kb].to(device=mod.lora_B.device, dtype=torch.float32))

    extra_keys = set(state.keys()) - expected_keys
    if extra_keys:
        raise KeyError(f"Unexpected extra LoRA tensors: {sorted(extra_keys)[:5]}")
    return config, attached


def exact_answer_only_loss(
    model: nn.Module,
    prompt_ids: torch.LongTensor,
    answer_ids: torch.LongTensor,
) -> tuple[torch.Tensor, int]:
    """
    Compute exact next-token cross-entropy loss strictly over `answer_ids` (which should
    end with EOS) given `prompt_ids`, using `logits_to_keep = answer_len + 1`.

    Mathematically identical (`0.00e+00` diff) to full-sequence `labels` with `-100` on
    prompt tokens, while avoiding materializing `[1, prompt_len, vocab_size]` logits.
    """
    if prompt_ids.ndim != 2 or answer_ids.ndim != 2:
        raise ValueError("prompt_ids and answer_ids must be 2D tensors [batch, seq]")
    if prompt_ids.shape[0] != 1 or answer_ids.shape[0] != 1:
        raise ValueError("exact_answer_only_loss supports batch_size=1 for unpadded long contexts")
    ans_len = int(answer_ids.shape[1])
    if ans_len <= 0:
        raise ValueError("answer_ids must have length >= 1")

    full_ids = torch.cat([prompt_ids, answer_ids], dim=1)
    outputs = model(input_ids=full_ids, logits_to_keep=ans_len + 1, use_cache=False)
    # logits[:, :-1, :] are predictions at positions (P-1 .. P+A-2) for targets (P .. P+A-1)
    shift_logits = outputs.logits[:, :-1, :].float()
    loss = F.cross_entropy(shift_logits.reshape(-1, shift_logits.shape[-1]), answer_ids.reshape(-1))
    return loss, ans_len


def lora_state_fingerprint(model: nn.Module) -> str:
    summary = {}
    for name, mod in iter_lora_modules(model):
        summary[name] = {
            "A_norm": round(float(mod.lora_A.detach().float().norm().item()), 8),
            "B_norm": round(float(mod.lora_B.detach().float().norm().item()), 8),
        }
    return sha256_json(summary)
