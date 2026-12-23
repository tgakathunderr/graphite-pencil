"""Curiosity: a drive towards what the brain cannot yet predict.

When the world says nothing, a brain with no other motive just wanders. The
brain is always guessing what it will sense next, so a large miss means the
moment is unusual, and that miss is what draws it onward. There is no separate
curiosity network: novelty is the brain's own prediction error.

The miss is reported as a z-score against its own recent history, so novelty
has a common size in every world.
"""
from __future__ import annotations

import numpy as np

MEMORY = 1000  # ticks of history that define "usual"
WARM_UP = 50
LIMIT = 3.0
SEED_OFFSET = 991  # own stream, so curiosity never disturbs the brain's choices


class Novelty:
    def __init__(self, seed: int) -> None:
        self.mean = 0.0
        self.var = 1.0
        self.n = 0

    def __call__(self, miss: float) -> float:
        """How unusual this miss was."""
        self.n += 1
        weight = max(1.0 / self.n, 1.0 / MEMORY)
        self.mean += weight * (miss - self.mean)
        self.var += weight * ((miss - self.mean) ** 2 - self.var)
        if self.n <= WARM_UP:
            return 0.0
        return float(np.clip((miss - self.mean) / (np.sqrt(self.var) + 1e-8), -LIMIT, LIMIT))


class BlindNovelty:
    """Control: the same size of signal, with no information in it."""

    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed + SEED_OFFSET)

    def __call__(self, miss: float) -> float:
        return float(np.clip(self.rng.normal(), -LIMIT, LIMIT))
