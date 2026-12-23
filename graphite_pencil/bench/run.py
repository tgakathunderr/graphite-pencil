"""Run any agent on any job. An agent is anything with ``act`` and ``end``.

Rules, rivals and the brain are all driven by the same loop, see the same readings and
are charged the same bill."""
from __future__ import annotations

from typing import Dict, Protocol

import numpy as np

from graphite_pencil.jobs.base import Job


class Worker(Protocol):
    def act(self, seen: np.ndarray, reward: float, learn: bool) -> int:
        """Feel the last reward, see the readings and pick a setting."""

    def end(self, seen: np.ndarray, reward: float, final: bool, learn: bool) -> None:
        """The stretch is over."""


class Rule:
    """A fixed rule: readings in, setting out."""

    def __init__(self, choose) -> None:
        self.choose = choose

    def act(self, seen: np.ndarray, reward: float, learn: bool) -> int:
        return int(self.choose(seen))

    def end(self, seen: np.ndarray, reward: float, final: bool, learn: bool) -> None:
        """A rule keeps nothing."""


class Dice:
    """Picks at random: the floor."""

    def __init__(self, settings: int, seed: int) -> None:
        self.settings, self.rng = settings, np.random.default_rng(seed)

    def act(self, seen: np.ndarray, reward: float, learn: bool) -> int:
        return int(self.rng.integers(self.settings))

    def end(self, seen: np.ndarray, reward: float, final: bool, learn: bool) -> None:
        """Dice keep nothing."""


def work(job: Job, worker: Worker, learn: bool) -> Dict[str, float]:
    """One stretch of a job from start to end. Returns the job's own report."""
    seen, reward = job.start(), 0.0
    while True:
        seen, reward, final, over = job.step(worker.act(seen, reward, learn))
        if final or over:
            worker.end(seen, reward, final, learn)
            return job.report()


def share(bill: float, floor: float, best: float) -> float:
    """Where a bill lies between the floor (0) and the best known (1)."""
    if floor <= best:
        raise ValueError("the floor must cost more than the best")
    return (floor - bill) / (floor - best)
