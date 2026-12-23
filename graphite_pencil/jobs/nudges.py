"""The machine again, but steered as Graphite Pencil steers: the site's own rule runs it, and
every five steps somebody picks one of eight nudges to that rule."""
from __future__ import annotations

from typing import Callable, List

import numpy as np

from graphite_pencil.jobs.machine import HOLD, LENGTH, Machines, line, loads, toward

# The best straight line in the load, found by scripts/next_jobs/machine_gate.py on practice loads.
RULE = np.array([38.0, 69.0, 52.0, -15.0, -52.0, 40.0])
NUDGES = np.array([[0, 0, 0], [0, 0, 12], [0, 0, -12], [0, 0, 30], [0, 0, -30],
                   [0, 15, 0], [0, -15, 0], [8, 0, 0]], float)
LOOK, COPIES, KEPT = 6, 12, 3  # decisions looked ahead; copies averaged; decisions remembered


def held(m: Machines, nudge: np.ndarray, steps: int = HOLD) -> np.ndarray:
    """Hold a nudge to the rule and return what it cost."""
    aim, cost = np.clip(line(RULE)(m) + nudge, 0, 100), np.zeros(m.v.size)
    for _ in range(steps):
        cost += m.step(toward(m, aim))
    return cost


def savings(m: Machines, seed: int) -> np.ndarray:
    """What each nudge saves against the bare rule, in the true state and on average, for
    every machine. The rule carries on afterwards."""
    n, k = m.v.size, len(NUDGES)
    rows = np.repeat(np.arange(n), k * COPIES)
    twin = m.pick(rows, seed)
    cost = held(twin, np.tile(np.repeat(NUDGES, COPIES, 0), (n, 1)))
    for _ in range(LOOK):
        cost += held(twin, np.zeros(3))
    cost = cost.reshape(n, k, COPIES).mean(2)
    return cost[:, :1] - cost


class Eyes:
    """What a site can see: the six meters now, and three of them a few decisions back."""

    def __init__(self, m: Machines) -> None:
        self.past: List[np.ndarray] = [self._few(m)] * KEPT

    @staticmethod
    def _few(m: Machines) -> np.ndarray:
        return np.column_stack([m.now, m.h, m.used]) / 100

    def look(self, m: Machines) -> np.ndarray:
        seen = np.concatenate([m.seen(), *self.past], 1)
        self.past = [self._few(m), *self.past[:-1]]
        return seen


def run(choose: Callable[[Machines, np.ndarray, int], np.ndarray], load: np.ndarray, seed: int
        ) -> np.ndarray:
    m, total = Machines(load, seed), np.zeros(load.shape[0])
    eyes = Eyes(m)
    for t in range(LENGTH // HOLD):
        total += held(m, NUDGES[choose(m, eyes.look(m), t)])
    return total / LENGTH
