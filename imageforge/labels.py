"""Short display forms of GPU and model names (no Tk dependency)."""

from __future__ import annotations

import re
from pathlib import Path


def short_gpu(name: str | None) -> str:
    """'cuda:0 NVIDIA GeForce RTX 2060 SUPER : cudaMallocAsync' -> name."""
    name = re.sub(r"^\w+:\d+\s+", "", name or "")
    return name.split(" : ")[0].strip() or "unknown GPU"


def short_model(path: str) -> str:
    name = Path(path or "?").name
    return re.sub(r"(-\d{5}-of-\d{5})?\.gguf$", "", name)
