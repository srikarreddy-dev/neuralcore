"""Bounded JSON weights, no executable deserialization or optimizer state."""
import json
import os
import tempfile
from pathlib import Path

LIMIT = 16 * 1024 * 1024


def _reject_constant(value):
    raise ValueError(f"non-standard JSON constant: {value}")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def save_weights(model, target):
    path = Path(target)
    raw = json.dumps(
        {"version": 1, "parameters": [p.data.tolist() for p in model.parameters()]},
        allow_nan=False,
        separators=(",", ":"),
    ).encode()
    if len(raw) > LIMIT:
        raise ValueError("weights exceed size limit")
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            temp = f.name
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        if temp and os.path.exists(temp):
            os.unlink(temp)


def load_weights(model, source):
    with open(source, "rb") as f:
        raw = f.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("weights exceed size limit")
    data = json.loads(
        raw,
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
    )
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("parameters"), list):
        raise ValueError("invalid weight document")
    # MLP.replace validates all tensors before mutating any layer.
    model.replace(data["parameters"])
