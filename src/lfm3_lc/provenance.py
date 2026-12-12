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
