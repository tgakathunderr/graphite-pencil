"""The socket's sensory front end: whatever numbers arrive, the brain sees them
on one common scale, learned from the stream itself."""
from __future__ import annotations

import numpy as np

CLIP = 5.0


class SensoryNorm:
    """Welford running mean/variance per channel; always normalises."""

    def __init__(self, size: int) -> None:
        self.n = 0
        self.mean = np.zeros(size)
        self.m2 = np.zeros(size)

    def observe(self, x: np.ndarray) -> None:
        self.n += 1
        delta = x - self.mean
        self.mean = self.mean + delta / self.n
        self.m2 = self.m2 + delta * (x - self.mean)

    def restore(self, scaled: np.ndarray) -> np.ndarray:
        """Undo the scaling, for reporting a prediction in the world's own units."""
        if self.n < 2:
            return self.mean + scaled
        return self.mean + scaled * (np.sqrt(self.m2 / (self.n - 1)) + 1e-6)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.n < 2:
            return np.zeros_like(x, dtype=np.float64)
        std = np.sqrt(self.m2 / (self.n - 1)) + 1e-6
        return np.clip((x - self.mean) / std, -CLIP, CLIP)
