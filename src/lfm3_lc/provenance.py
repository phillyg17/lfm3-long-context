"""Compact normalized provenance, hashing, and strict validation (todo.md §11)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(canonical)


def checkpoint_manifest_hashes(model_dir: str | Path) -> dict[str, str]:
    """Hash key checkpoint files (config, tokenizer, template, generation_config, safetensors)."""
    d = Path(model_dir)
    out: dict[str, str] = {}
    for name in (
        "config.json",
        "generation_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "chat_template.jinja",
        "configuration_lfm3.py",
        "modeling_lfm3.py",
        "lfm3_conv.py",
        "model.safetensors",
    ):
        p = d / name
        if p.exists():
            out[name] = sha256_file(p)
    out["checkpoint_fingerprint"] = sha256_json(out)[:24]
    return out


def validate_response_rows(
    rows: list[dict],
    expected_item_ids: list[str],
    expected_binding_hash: str,
) -> dict:
    """
    Validate completeness, uniqueness, pairing identity, and provenance binding.
    Raises ValueError on duplicate IDs, unknown IDs, missing items, or mismatched binding hashes.
    """
    exp_set = set(expected_item_ids)
    seen: set[str] = set()
    infra_errors = 0
    for r in rows:
        iid = str(r["item_id"])
        if iid not in exp_set:
            raise ValueError(f"Unknown item_id not in manifest: {iid}")
        if iid in seen:
            raise ValueError(f"Duplicate completed record for item_id: {iid}")
        if r.get("provenance_binding_sha256") != expected_binding_hash:
            raise ValueError(
                f"Resume/provenance binding mismatch for {iid}: "
                f"got {r.get('provenance_binding_sha256')!r}, expected {expected_binding_hash!r}"
            )
        seen.add(iid)
        if r.get("infrastructure_error") is not None:
            infra_errors += 1

    missing = exp_set - seen
    if missing:
        raise ValueError(f"Incomplete run: missing {len(missing)} item(s), e.g. {sorted(missing)[:5]}")
    return {
        "n_expected": len(expected_item_ids),
        "n_present": len(seen),
        "n_infra_errors": infra_errors,
        "valid": True,
    }


def validate_paired_runs(
    ref_rows: list[dict],
    cand_rows: list[dict],
    expected_item_ids: list[str],
    ref_binding: str,
    cand_binding: str,
) -> tuple[list[dict], list[dict]]:
    """Align and validate paired reference/candidate runs in exact manifest order."""
    validate_response_rows(ref_rows, expected_item_ids, ref_binding)
    validate_response_rows(cand_rows, expected_item_ids, cand_binding)
    ref_map = {str(r["item_id"]): r for r in ref_rows}
    cand_map = {str(r["item_id"]): r for r in cand_rows}
    return [ref_map[i] for i in expected_item_ids], [cand_map[i] for i in expected_item_ids]


def execution_identity(root: Path, entrypoint: Path, device: str) -> dict:
    """Bind resumptions to source contents, runtime versions, and execution host/device."""
    import importlib.metadata
    import platform
    import sys

    files = sorted((root / 'src' / 'lfm3_lc').glob('*.py')) + [entrypoint]
    versions = {}
    for package in ('torch', 'transformers', 'numpy', 'safetensors'):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    gpu_info = None
    if str(device).startswith('cuda'):
        try:
            import torch

            if torch.cuda.is_available():
                gpu_info = {
                    'gpu_name': torch.cuda.get_device_name(0),
                    'cuda_version': torch.version.cuda,
                    'capability': list(torch.cuda.get_device_capability(0)),
                }
        except Exception:  # noqa: BLE001
            gpu_info = None
    out = {
        'source_sha256': {str(p.relative_to(root)): sha256_file(p) for p in files},
        'device': str(device),
        'host': platform.node(),
        'machine': platform.machine(),
        'platform': platform.platform(),
        'python': sys.version,
        'packages': versions,
    }
    if gpu_info is not None:
        out['cuda_gpu'] = gpu_info
    return out


def require_incomplete_run(out_dir: Path) -> None:
    """A completed run is immutable, including when --resume is requested."""
    if (out_dir / 'summary.json').exists():
        raise FileExistsError(f'Completed run is immutable: {out_dir}. Use a new run directory.')


def write_new_json(path: Path, payload: Any) -> None:
    """Exclusive creation also prevents accidentally replacing an existing artifact."""
    with path.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(payload, indent=2) + '\n')


def validate_frozen_head_groups(payload: dict, eval_groups: list[str]) -> list[str]:
    """Imported selections must declare their search groups and exclude evaluation groups."""
    groups = payload.get('search_groups')
    if not isinstance(groups, list) or not groups or any(not isinstance(g, str) or not g for g in groups):
        raise ValueError('Frozen head selection must declare nonempty search_groups; isolation is unknown.')
    if len(set(groups)) != len(groups):
        raise ValueError('Duplicate search_groups in frozen head selection')
    overlap = set(groups) & set(eval_groups)
    if overlap:
        raise ValueError(f'Frozen head search/evaluation group overlap: {sorted(overlap)}')
    return groups


def summarize_memory_samples(rows: list[dict]) -> dict:
    """Summarize distinct memory quantities (CUDA per-request peaks, MPS post-request samples, process RSS)."""
    def maximum(field):
        values = [r.get('memory_measurements', {}).get(field) for r in rows]
        present = [float(v) for v in values if v is not None]
        return round(max(present), 1) if present else None

    cuda_alloc = maximum('cuda_peak_allocated_mb')
    cuda_res = maximum('cuda_peak_reserved_mb')
    out = {
        'max_sampled_mps_allocated_mb': maximum('mps_current_allocated_mb'),
        'max_sampled_mps_driver_mb': maximum('mps_driver_allocated_mb'),
        'peak_cuda_allocated_mb': cuda_alloc,
        'peak_cuda_reserved_mb': cuda_res,
        'process_lifetime_peak_rss_mb': maximum('process_peak_rss_mb'),
        'memory_measurement_note': (
            'CUDA metrics are per-request allocator peaks (reset before each request). '
            'MPS metrics are post-request sampled allocations (within-request MPS peaks unmeasured). '
            'RSS is process-lifetime peak.'
        ),
    }
    return out


def validate_chunk_parity(max_abs_diff: float, top1_match: bool, *, atol: float, text_match: bool = True) -> None:
    """Fail closed on nonfinite values, tolerance violation, or behavioral disagreement."""
    import math
    if not math.isfinite(atol) or atol < 0:
        raise ValueError('Chunk parity tolerance must be finite and nonnegative')
    if not math.isfinite(max_abs_diff) or max_abs_diff > atol or not top1_match or not text_match:
        raise RuntimeError(f'Chunk parity failed: max_abs_diff={max_abs_diff}, atol={atol}, top1_match={top1_match}, text_match={text_match}')
