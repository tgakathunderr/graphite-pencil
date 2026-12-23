"""Working memory: neurons whose activity outlasts the moment.

A recurrent pool of neurons, each with its own time constant, from units that
follow the present to units that hold on for a long time. Past input stays in
the pool's activity, and the brain reads it like any other sense. The pool runs
continuously: it is not cleared between episodes, and it needs no learning to
hold what it is given.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SEED_OFFSET = 2207


@dataclass(frozen=True)
class MemoryConfig:
    width: int = 256  # lesion: 0
    echo: float = 0.9  # how strongly activity feeds back into the pool
    longest: float = 0.98  # how much the slowest neuron keeps from one tick to the next


class WorkingMemory:
    def __init__(self, size: int, seed: int, cfg: MemoryConfig) -> None:
        rng = np.random.default_rng(seed + SEED_OFFSET)
        self.entry = rng.normal(size=(cfg.width, size)) / np.sqrt(size)
        self.loop = cfg.echo * rng.normal(size=(cfg.width, cfg.width)) / np.sqrt(max(cfg.width, 1))
        self.hold = np.linspace(0.0, cfg.longest, cfg.width)
        self.gain = np.sqrt((1.0 + self.hold) / (1.0 - self.hold))  # slow neurons change little
        self.state = np.zeros(cfg.width)
        self.reading = np.zeros(cfg.width)

    def sense(self, x: np.ndarray) -> np.ndarray:
        drive = np.tanh(self.entry @ x + self.loop @ self.state)
        self.state = self.hold * self.state + (1.0 - self.hold) * drive
        self.reading = self.gain * self.state  # every neuron speaks at a similar level
        return self.reading
