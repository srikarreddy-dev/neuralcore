"""Bounded JSON weights, no executable deserialization or optimizer state."""
import json
import os
import tempfile
from pathlib import Path

LIMIT = 16*1024*1024

def save_weights(model, target):
    path = Path(target)
    raw = json.dumps({"version":1,"parameters":[p.data.tolist() for p in model.parameters()]},
                     allow_nan=False,separators=(",",":")).encode()
    if len(raw)>LIMIT:
        raise ValueError("weights exceed size limit")
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
            temp = f.name
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp,path)
    finally:
        if temp and os.path.exists(temp):
            os.unlink(temp)

def load_weights(model, source):
    with open(source,"rb") as f:
        raw=f.read(LIMIT+1)
    if len(raw)>LIMIT:
        raise ValueError("weights exceed size limit")
    data=json.loads(raw)
    if not isinstance(data,dict) or data.get("version")!=1 or not isinstance(data.get("parameters"),list):
        raise ValueError("invalid weight document")
    model.replace(data["parameters"])
