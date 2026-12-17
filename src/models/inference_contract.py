"""Lightweight frozen probability, decision and local-resource contracts."""

import hashlib
import json
from pathlib import Path
from numbers import Real
import re

import numpy as np

CLASS_ORDER = [0, 1, 2]
PROBABILITY_ATOL = 1e-3  # Also accepts legacy probabilities rounded to six decimals.


def validate_probabilities(probs):
    p = np.asarray(probs, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError("Expected probabilities with shape (N, 3) in class order [0,1,2]")
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Probabilities must be finite and within [0,1]")
    if not np.allclose(p.sum(axis=1), 1, atol=PROBABILITY_ATOL, rtol=0):
        raise ValueError("Probabilities must sum to one per row (absolute tolerance 1e-3)")
    return p


def neutral_predictions(probs, tau):
    p = validate_probabilities(probs)
    if isinstance(tau, (bool, np.bool_)) or not isinstance(tau, Real) or not np.isfinite(tau) or not 0 <= tau <= 1:
        raise ValueError("Neutral threshold must be finite and within [0,1]")
    polar = np.where(p[:, 0] >= p[:, 2], 0, 2)
    return np.where(p[:, 1] >= tau, 1, polar).astype(np.int64)


def temperature_probabilities(probs, temperature):
    p = validate_probabilities(probs)
    if isinstance(temperature, (bool, np.bool_)) or not isinstance(temperature, Real) or not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite")
    logits = np.log(np.clip(p, 1e-12, 1)) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    return weights / weights.sum(axis=1, keepdims=True)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_model_contract(contract, root):
    order = contract.get("class_order")
    if order != CLASS_ORDER or any(type(value) is not int for value in order):
        raise ValueError("Unsupported or missing class_order; expected [0,1,2]")
    for key in ("model_version", "training_snapshot_id", "decision_probability_space"):
        if not isinstance(contract.get(key), str) or not contract[key].strip():
            raise ValueError(f"Missing {key}")
    for key in ("training_snapshot_id", "adjudication_sha256"):
        if not isinstance(contract.get(key), str) or not re.fullmatch(r"[0-9a-f]{64}", contract[key]):
            raise ValueError(f"{key} must be a SHA-256 identity")
    if contract["decision_probability_space"] != "original_model_probabilities":
        raise ValueError("Unsupported decision_probability_space for frozen thresholds")
    neutral_predictions(np.array([[.3, .3, .4]]), contract.get("tau_neutral"))
    calibration = contract.get("calibration")
    if calibration is not None:
        if not isinstance(calibration, dict) or not calibration.get("version") or not calibration.get("evidence_sha256"):
            raise ValueError("Calibration requires version and digest-bound evidence")
        temperature_probabilities(np.array([[.3, .3, .4]]), calibration.get("temperature"))
    evidence = contract.get("evidence_sha256", {})
    if not evidence:
        raise ValueError("Missing digest-bound model/decision lineage evidence")
    for relative, expected in {**evidence, **(calibration or {}).get("evidence_sha256", {})}.items():
        path = Path(root) / relative
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Lineage evidence missing or changed: {relative}")
    return contract


def validate_checkpoint(path):
    """Check concrete single-file or complete indexed checkpoints; loading is final validation."""
    path = Path(path)
    if not (path / "config.json").is_file():
        raise ValueError(f"Missing local checkpoint config.json: {path}")
    for single_name, index_name in (("model.safetensors", "model.safetensors.index.json"),
                                     ("pytorch_model.bin", "pytorch_model.bin.index.json")):
        # Use the same safetensors-first preference as the transformer loader.
        single, index = path / single_name, path / index_name
        if single.is_file():
            if single.stat().st_size == 0:
                raise ValueError(f"Empty local checkpoint weights: {single}")
            return [single]
        if not index.is_file():
            continue
        weights = json.loads(index.read_text(encoding="utf-8")).get("weight_map")
        if not isinstance(weights, dict) or not weights:
            raise ValueError(f"Invalid shard weight_map: {index}")
        shard_paths = set()
        for shard in weights.values():
            if not isinstance(shard, str) or Path(shard).name != shard or not (path / shard).is_file() or (path / shard).stat().st_size == 0:
                raise ValueError(f"Missing or invalid local checkpoint shard: {shard}")
            shard_paths.add(path / shard)
        return sorted(shard_paths)
    raise ValueError(f"Missing supported nonempty local checkpoint weights: {path}")
