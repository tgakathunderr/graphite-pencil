"""Tuning a machine as its load changes: many copies at once of Siemens' Industrial Benchmark
(Hein et al. 2017), written in numpy so that thousands run side by side. The brain sees only
load, velocity, gain, shift, fatigue and consumption; wear, delay and shift phase are hidden.

Run ``python scripts/get_machine.py`` once first: the penalty for a wrong shift is read off
Siemens' own code."""
from __future__ import annotations

import sys
from functools import lru_cache
from typing import Callable

import numpy as np

from graphite_pencil.jobs.data import cache_dir

SAFE = float(np.sin(np.pi / 12) / 2)
SHIFT = float(np.sin(np.pi / 12) / 0.9 * 100 / 5)
WEIGHTS = np.array([0.11111, 0.22222, 0.33333, 0.22222, 0.11111, 0, 0, 0, 0, 0])
TOP, GRID = 6, 3001  # the strongest phase; points of the tabulated penalty
HOLD, LENGTH = 5, 400  # steps a choice is held; steps of a stretch


def _siemens():
    room = cache_dir() / "machine"
    if not (room / "industrial_benchmark_python" / "IDS.py").exists():
        raise FileNotFoundError(f"{room} is empty: run `python scripts/get_machine.py` first")
    if not hasattr(np, "float"):
        np.float = float  # the original predates numpy 1.24
    if str(room) not in sys.path:
        sys.path.insert(0, str(room))
    from industrial_benchmark_python.IDS import IDS
    return IDS


@lru_cache(None)
def penalties() -> np.ndarray:
    """Penalty by phase and effective shift, read off the original."""
    _siemens()
    from industrial_benchmark_python.goldstone.dynamics import dynamics
    made = dynamics(24, 2 * SAFE, SAFE)
    at = np.linspace(-1.5, 1.5, GRID)
    return np.array([made.get_penalty_function(k).reward(at) for k in range(-TOP, TOP + 1)])


class Machines:
    """``n`` machines. ``load`` is their load at every step, settled beforehand."""

    def __init__(self, load: np.ndarray, seed: int) -> None:
        self.load, self.rng, self.t = load, np.random.default_rng(seed), 0
        n = load.shape[0]
        self.v, self.g, self.h = (np.full(n, 50.0) for _ in range(3))
        self.wear_g, self.wear_v, self.phase = np.zeros(n), np.zeros(n), np.zeros(n, int)
        self.side, self.answer = np.ones(n, int), np.ones(n, int)
        self.past = None
        self.step(np.zeros((n, 3)))

    @property
    def p(self) -> np.ndarray:
        return self.load[:, min(self.t, self.load.shape[1] - 1)]

    def seen(self) -> np.ndarray:
        return np.stack([self.now, self.v, self.g, self.h, self.fatigue, self.used], 1) / 100.0

    def step(self, move: np.ndarray) -> np.ndarray:
        """Move velocity, gain and shift by -1 to 1 each and return what the step cost."""
        move, p = np.clip(move, -1, 1), self.p
        self.now = p
        self.v = np.clip(self.v + move[:, 0], 0, 100)
        self.g = np.clip(self.g + 10 * move[:, 1], 0, 100)
        self.h = np.clip(self.h + SHIFT * move[:, 2], 0, 100)
        self._tire(p)
        cost = np.exp((2 * p + 2.5 * self.g + 4 * self.v) / 100)
        self.past = (np.repeat(cost[:, None], 10, 1) if self.past is None
                     else np.concatenate([self.past[:, 1:], cost[:, None]], 1))
        self._turn(np.clip(self.h / 20 - 0.02 * p - 1.5, -1.5, 1.5))
        plain = self.past @ WEIGHTS + 25 * (self.penalty + 1)
        self.used = plain - self.rng.standard_normal(p.size) * (1 + 0.005 * plain)
        self.t += 1
        return 3 * self.fatigue + self.used

    def _tire(self, p: np.ndarray) -> None:
        a, b = lambda v: v + 101 - p, lambda g: g + 1 + p
        raw = lambda v, g: (b(g) + 1) / a(v)
        ev = (raw(self.v, self.g) - raw(100, 0)) / (raw(0, 100) - raw(100, 0))
        eg = (1 / b(self.g) - 1 / b(100)) / (1 / b(0) - 1 / b(100))
        noises = []
        for name, eff in (("wear_g", eg), ("wear_v", ev)):
            noise = 2 / (1 + np.exp(-self.rng.exponential(0.1, p.size))) - 1
            hit = self.rng.random(p.size) < np.clip(eff, 0.001, 0.999)
            noise = noise + (1 - noise) * self.rng.random(p.size) * hit * eff
            old = getattr(self, name)
            grown = np.where(old >= 1.2, np.minimum(5.0, 1.1 * old), 0.9 * old + noise / 3)
            setattr(self, name, np.where(eff <= 0.05, eff, grown))
            noises.append(noise)
        broken = np.maximum(self.wear_g, self.wear_v) == 5.0
        worst = 1 / (1 + np.exp(-self.rng.normal(2.4, 0.4, p.size)))
        alpha = np.where(broken, worst, np.maximum(*noises))
        base = np.maximum(0, 30000 / (5 * self.v + 100) - 0.01 * self.g ** 2)
        self.fatigue = base * (1 + 2 * alpha) / 3

    def _turn(self, shift: np.ndarray) -> None:
        near, sign = np.abs(shift) <= SAFE, np.sign(shift).astype(int)
        side = np.where(near, self.side, sign)
        answer = np.where(side != self.side, 1, self.answer)
        turn = np.where(near, -np.sign(self.phase),
                        np.where(self.phase == -side * TOP, 0, answer * sign))
        phase = self.phase + turn
        answer = np.where(np.abs(phase) >= TOP, -1, answer)
        phase = np.where(np.abs(phase) < TOP, phase, 2 * TOP - (phase + 4 * TOP) % (4 * TOP))
        rest = (phase == 0) & near
        self.side, self.answer = np.where(rest, 1, side), np.where(rest, 1, answer)
        self.phase = np.where(rest, 0, phase)
        at = np.rint((shift + 1.5) / 3 * (GRID - 1)).astype(int)
        self.penalty = penalties()[self.phase + TOP, at]

    def pick(self, rows: np.ndarray, seed: int) -> "Machines":
        """Copies of the machines ``rows``, in the very state they are in now."""
        twin = object.__new__(Machines)
        for name, value in vars(self).items():
            setattr(twin, name, value[rows] if isinstance(value, np.ndarray) else value)
        twin.rng = np.random.default_rng(seed)
        return twin


def loads(n: int, seed: int, steps: int = LENGTH + 1) -> np.ndarray:
    """Load that drifts up and down as in Siemens' own varying-load mode."""
    rng = np.random.default_rng(seed)
    out, p = np.empty((n, steps)), rng.uniform(10, 90, n)
    left, slope = np.zeros(n, int), np.zeros(n)
    for t in range(steps):
        new = left == 0
        left = np.where(new, rng.integers(1, 100, n), left)
        slope = np.where(new, rng.uniform(-1, 1, n) * (rng.random(n) > 0.1), slope)
        p = p + slope
        slope = np.where(((p > 100) | (p < 0)) & (rng.random(n) > 0.5), -slope, slope)
        p, left = np.clip(p, 0, 100), left - 1
        out[:, t] = p
    return out


Goal = Callable[[Machines], np.ndarray]  # where velocity, gain and shift should head


def toward(m: Machines, goal: np.ndarray) -> np.ndarray:
    return (goal - np.stack([m.v, m.g, m.h], 1)) / np.array([1.0, 10.0, SHIFT])


def bill(goal: Goal, load: np.ndarray, seed: int) -> np.ndarray:
    """What each machine cost a step, over the stretch."""
    m, total = Machines(load, seed), np.zeros(load.shape[0])
    aim = goal(m)
    for t in range(LENGTH):
        if t % HOLD == 0:
            aim = goal(m)
        total += m.step(toward(m, aim))
    return total / LENGTH


def line(theta: np.ndarray) -> Goal:
    """Goals on a straight line in the load: three starts, three slopes."""
    def goal(m: Machines) -> np.ndarray:
        x = (m.now / 100 - 0.5)[:, None]
        return np.clip(theta[..., :3] + theta[..., 3:] * x, 0, 100)
    return goal
