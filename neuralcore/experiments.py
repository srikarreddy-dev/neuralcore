"""Portable experiment manifests; no executable serialization."""

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path


MAX_MANIFEST_BYTES = 4 * 1024 * 1024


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


def verify_manifest(manifest):
    """Validate and recompute the canonical manifest; the digest is not authentication."""
    if not isinstance(manifest, dict) or set(manifest) != {
        "version", "seed", "hyperparameters", "losses", "sha256"
    } or type(manifest["version"]) is not int or manifest["version"] != 1:
        raise ValueError("invalid manifest schema")
    expected = run_manifest(manifest["seed"], manifest["hyperparameters"], manifest["losses"])
    if manifest["sha256"] != expected["sha256"]:
        raise ValueError("manifest fingerprint mismatch")
    return expected


def save_manifest(manifest, target):
    path = Path(target)
    raw = json.dumps(verify_manifest(manifest), sort_keys=True, allow_nan=False,
                     separators=(",", ":")).encode("utf-8")
    if len(raw) > MAX_MANIFEST_BYTES:
        raise ValueError("manifest exceeds size limit")
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temp = handle.name
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        if temp and os.path.exists(temp):
            os.unlink(temp)


def load_manifest(source):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate manifest key")
            result[key] = value
        return result

    with Path(source).open("rb") as handle:
        raw = handle.read(MAX_MANIFEST_BYTES + 1)
    if len(raw) > MAX_MANIFEST_BYTES:
        raise ValueError("manifest exceeds size limit")
    return verify_manifest(json.loads(raw, object_pairs_hook=unique))


def compare_manifests(baseline, candidate, max_final_loss_increase=0.0):
    """Compare validated manifests; caller must establish equivalent datasets."""
    if type(max_final_loss_increase) not in (int, float) or not 0 <= max_final_loss_increase <= 1e100:
        raise ValueError("invalid loss threshold")
    before, after = verify_manifest(baseline), verify_manifest(candidate)
    if before["seed"] != after["seed"] or len(before["losses"]) != len(after["losses"]):
        raise ValueError("compare equivalent seeds and training lengths")
    changes = sorted(key for key in before["hyperparameters"].keys() | after["hyperparameters"].keys()
                     if key not in before["hyperparameters"] or key not in after["hyperparameters"]
                     or type(before["hyperparameters"][key]) is not type(after["hyperparameters"][key])
                     or before["hyperparameters"][key] != after["hyperparameters"][key])
    delta = after["losses"][-1] - before["losses"][-1]
    return {"schema_version": 1, "baseline_sha256": before["sha256"],
            "candidate_sha256": after["sha256"], "changed_parameters": changes,
            "final_loss_delta": delta, "passed": delta <= max_final_loss_increase}


def comparison_evidence(baseline, candidate, dataset_sha256, max_final_loss_increase=0.0):
    """Bind two validated manifests to a caller-supplied dataset fingerprint."""
    if (not isinstance(dataset_sha256, str) or len(dataset_sha256) != 64
            or any(ch not in "0123456789abcdef" for ch in dataset_sha256)):
        raise ValueError("invalid dataset fingerprint")
    report = compare_manifests(baseline, candidate, max_final_loss_increase)
    body = {**report, "dataset_sha256": dataset_sha256,
            "max_final_loss_increase": max_final_loss_increase}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {**body, "evidence_sha256": hashlib.sha256(raw.encode()).hexdigest()}


def verify_comparison_evidence(evidence, expected_sha256):
    try:
        body = {key: value for key, value in evidence.items() if key != "evidence_sha256"}
        raw = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return evidence["evidence_sha256"] == expected_sha256 == hashlib.sha256(raw.encode()).hexdigest()
    except (AttributeError, KeyError, TypeError, ValueError, RecursionError):
        return False
