"""Drifting sensors: name the gas while the sensors age.

Sixteen gas sensors sniffed six gases for three years, and slowly changed as they did (UCI
data set 224). Sniffs come in ten batches, oldest first. The brain names each one and is
told only whether it was right. The rivals are told the true gas."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from graphite_pencil.bib3.easy import Muscles, Nerves
from graphite_pencil.jobs.base import Job, Step
from graphite_pencil.jobs.data import load

GASES = 6
USUAL = 1.0 / GASES  # how often a guess is right by luck


def sniffs(batches: Sequence[int], seed: int = 0):
    """Readings and gases of ``batches``, shuffled within each: the published files are
    sorted by gas, which would give the answer away."""
    held, rng = load("gas.npz", "get_sensors.py"), np.random.default_rng(seed)
    order = np.concatenate([rng.permutation(np.flatnonzero(held["batch"] == b)) for b in batches])
    x = held["x"][order].astype(np.float64)
    return np.sign(x) * np.log1p(np.abs(x)), held["gas"][order].astype(int), held["batch"][order]


class Nose(Job):
    name = "nose"
    nerves = Nerves(size=128)
    muscles = Muscles(size=GASES)

    def __init__(self, x: np.ndarray, gas: np.ndarray, batch: np.ndarray) -> None:
        self.x, self.gas, self.batch = x, gas, batch

    def start(self) -> np.ndarray:
        self.right: List[bool] = []
        return self.x[0]

    def step(self, setting: int) -> Step:
        self.right.append(int(setting) == self.gas[len(self.right)])
        done = len(self.right) == len(self.x)
        seen = self.x[-1 if done else len(self.right)]
        return Step(seen, float(self.right[-1]) - USUAL, False, done)

    def report(self) -> Dict[str, float]:
        right, batch = np.array(self.right), self.batch[:len(self.right)]
        each = {f"batch_{b}": float(right[batch == b].mean() * 100) for b in np.unique(batch)}
        return {"bill": 100.0 - float(np.mean(list(each.values()))), **each}
