"""Where fetched public data is kept: outside the package, and never shipped with it."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

import numpy as np

HOME = "GRAPHITE_PENCIL_DATA"  # set this to keep the data somewhere else


def cache_dir() -> Path:
    path = Path(os.environ.get(HOME, Path.home() / ".cache" / "graphite-pencil"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def load(name: str, script: str) -> Dict[str, np.ndarray]:
    path = cache_dir() / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run `python scripts/{script}` first")
    with np.load(path) as held:
        return {key: held[key] for key in held.files}
