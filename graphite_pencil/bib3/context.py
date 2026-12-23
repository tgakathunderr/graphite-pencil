"""Context: a sense of where one is in the course of things, and what was expected there.

Every input pushes the context a little, each in its own direction, and the
pushes add up. One local rule shapes them: an input's push moves against where
the context already stands. Inputs that tend to finish what other inputs began
so come to undo their pushes, and the context returns to where it was before the
thing began. The same place in the course of events then feels the same,
however much happened in between.

A small, fast store binds what the brain expected to the context it expected it
in. Coming back to a context recalls the expectation last held there, in one
shot, the way returning to a room brings back what one meant to do in it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

SEED_OFFSET = 5303
TINY = 1e-9


@dataclass(frozen=True)
class ContextConfig:
    width: int = 32  # lesion: 0
    rate: float = 0.01  # how far a push moves against the context at birth
    settling: float = 2_000.0  # age at which that has halved
    leak: float = 0.01  # how quickly the trace that teaches the pushes forgets
    fade: float = 1e-4  # how quickly the context itself forgets
    kept: int = 256  # expectations held, oldest dropped first
    sharpness: float = 8.0  # how quickly familiarity falls with distance
    staleness: float = 1e-3  # how much an older memory loses to a newer one equally close


class Context:
    def __init__(self, size: int, seed: int, cfg: ContextConfig) -> None:
        rng = np.random.default_rng(seed + SEED_OFFSET)
        self.cfg = cfg
        pushes = rng.normal(size=(cfg.width, size))
        self.pushes = pushes / (np.linalg.norm(pushes, axis=0) + TINY)
        self.place = np.zeros(cfg.width)
        self.trace = np.zeros(cfg.width)
        self.ticks = 0

    def sense(self, x: np.ndarray, learn: bool) -> np.ndarray:
        push = self.pushes @ x
        if learn and self.cfg.width:
            self.ticks += 1
            self.trace = (1.0 - self.cfg.leak) * self.trace + push
            step = self.cfg.rate / (1.0 + self.ticks / self.cfg.settling)
            active = np.flatnonzero(x)
            moved = self.pushes[:, active] - step * np.outer(self.trace, x[active])
            pushes = self.pushes.copy()
            pushes[:, active] = moved / (np.linalg.norm(moved, axis=0) + TINY)
            self.pushes = pushes
            push = self.pushes @ x
        self.place = (1.0 - self.cfg.fade) * self.place + push
        return self.place


class Bound:
    """Expectations bound to the contexts they were held in, the newest winning."""

    def __init__(self, size: int, cfg: ContextConfig) -> None:
        self.size, self.cfg = size, cfg
        self.places = np.zeros((cfg.kept, cfg.width))
        self.expected = np.zeros((cfg.kept, size))
        self.count = 0

    def bind(self, place: np.ndarray, expected: np.ndarray) -> None:
        slot = self.count % self.cfg.kept
        self.places[slot], self.expected[slot] = place, expected
        self.count += 1

    def recall(self, place: np.ndarray) -> Tuple[np.ndarray, float]:
        """What was last expected here, and how familiar here feels (0 to 1)."""
        filled = min(self.count, self.cfg.kept)
        if not filled or not self.cfg.width:
            return np.zeros(self.size), 0.0
        apart = ((self.places[:filled] - place) ** 2).sum(axis=1)
        age = (self.count - 1 - np.arange(filled)) % self.cfg.kept  # 0 is the newest
        best = int(np.argmax(-self.cfg.sharpness * apart - self.cfg.staleness * age))
        familiar = float(np.exp(-self.cfg.sharpness * apart[best]))
        return familiar * self.expected[best], familiar
