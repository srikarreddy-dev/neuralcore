"""Portable experiment manifests; no executable serialization."""

import hashlib
import json
import math


def run_manifest(seed, hyperparameters, losses):
    """Return deterministic, JSON-compatible experiment metadata."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("invalid seed")
    if not isinstance(hyperparameters, dict) or len(hyperparameters) > 64:
        raise ValueError("invalid hyperparameters")
    for key, value in hyperparameters.items():
        if not isinstance(key, str) or not key or len(key) > 128:
            raise ValueError("invalid parameter name")
        if type(value) not in (int, float, str, bool):
            raise ValueError("invalid parameter value")
        if isinstance(value, str) and len(value) > 256:
            raise ValueError("parameter too long")
        if isinstance(value, (float, int)) and not -1e100 <= value <= 1e100:
            raise ValueError("invalid numeric parameter")
    if not isinstance(losses, (list, tuple)) or len(losses) > 100000 or not losses:
        raise ValueError("invalid loss history")
    for value in losses:
        if type(value) not in (int, float) or not 0 <= value <= 1e100:
            raise ValueError("invalid loss")
        if not math.isfinite(value):
            raise ValueError("nonfinite loss")
    payload = {"version": 1, "seed": seed, "hyperparameters": dict(hyperparameters),
               "losses": list(losses)}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {**payload, "sha256": hashlib.sha256(raw.encode()).hexdigest()}
