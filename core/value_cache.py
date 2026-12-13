"""Data-only cache. The widget filename is opaque, including old .pkl names."""
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

KEY = "mienodes.value.v1"
MISS = object()


def save(value, path):
    tensors = {}

    def encode(item):
        if item is None or type(item) in (bool, int, float, str):
            return item
        if isinstance(item, dict):
            return ["dict", [[encode(k), encode(v)] for k, v in item.items()]]
        if type(item) in (list, tuple):
            return [type(item).__name__, [encode(v) for v in item]]
        if isinstance(item, (torch.Tensor, np.ndarray, np.generic)):
            if isinstance(item, torch.Tensor):
                tag = "tensor"
                tensor = item.detach().cpu()
            else:
                if item.dtype.kind not in "biuf":
                    raise TypeError(f"Unsupported NumPy cache type: {item.dtype}")
                tag = "array" if isinstance(item, np.ndarray) else "scalar"
                tensor = torch.from_numpy(np.array(item, copy=True))
            name = str(len(tensors))
            # Views may share storage, which safetensors cannot persist directly.
            tensors[name] = tensor.clone(memory_format=torch.contiguous_format)
            return [tag, name]
        raise TypeError(f"Unsupported cache value: {type(item).__name__}")

    manifest = json.dumps(encode(value), separators=(",", ":"))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        save_file(tensors, str(tmp), metadata={KEY: manifest})
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load(path):
    """Legacy pickle, malformed data and unknown formats are always misses."""
    if not path or not Path(path).is_file():
        return MISS
    try:
        with safe_open(str(path), framework="pt", device="cpu") as data:
            def decode(node):
                if node is None or type(node) in (str, bool, int, float):
                    return node
                if type(node) is not list or len(node) != 2:
                    raise ValueError("Invalid cache entry")
                tag, payload = node
                if tag in ("dict", "list", "tuple") and isinstance(payload, list):
                    if tag == "dict":
                        return {decode(k): decode(v) for k, v in payload}
                    items = [decode(v) for v in payload]
                    return tuple(items) if tag == "tuple" else items
                if tag in ("tensor", "array", "scalar") and isinstance(payload, str):
                    tensor = data.get_tensor(payload)
                    if tag == "tensor":
                        return tensor
                    array = tensor.numpy()
                    return array[()] if tag == "scalar" else array
                raise ValueError("Unknown cache entry")

            return decode(json.loads((data.metadata() or {})[KEY]))
    except (SafetensorError, OSError, ValueError, TypeError, KeyError, RuntimeError, OverflowError):
        return MISS
