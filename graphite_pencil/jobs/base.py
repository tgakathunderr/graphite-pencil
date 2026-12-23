"""What a job is: a stream of sensor readings, a few settings to pick from, and a bill.

A job never tells the brain what the numbers mean. It declares how many readings arrive,
how many of the last ones are the plant's own state (1.0 is well, 0.0 is failing), and how
many settings there are."""
from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from typing import Dict, NamedTuple

import numpy as np

from graphite_pencil.bib3.easy import Muscles, Nerves


class Step(NamedTuple):
    seen: np.ndarray
    reward: float
    final: bool  # nothing more could follow
    over: bool  # the stretch of data ran out


class Job(ABC):
    """One stretch of work. Everything it does is settled by its arguments, so any two
    agents given the same job face the same world."""

    name: str
    nerves: Nerves
    muscles: Muscles

    @abstractmethod
    def start(self) -> np.ndarray:
        """Begin the stretch and return the first readings."""

    @abstractmethod
    def step(self, setting: int) -> Step:
        """Hold ``setting`` until the next decision."""

    @abstractmethod
    def report(self) -> Dict[str, float]:
        """What the stretch so far came to, in the job's own units. ``bill`` is the one
        number everything is judged by: lower is better."""

    def fork(self) -> "Job":
        """A copy that lives on by itself, in the same world."""
        return deepcopy(self)

    def meets(self, other: "Job") -> bool:
        """Whether this and a fork of it have come to the same state again."""
        return False

    def worth(self) -> float:
        """What is in store, such as water in a tank, in units of reward."""
        return 0.0


class Paced(Job):
    """The same job, decided less often: each setting is held for ``hold`` of its steps, and
    the rewards on the way are added up. A slow plant needs no decision every few minutes,
    and with fewer of them it is plainer which one did what."""

    def __init__(self, job: Job, hold: int) -> None:
        if hold < 1:
            raise ValueError("a setting must be held for at least one step")
        self.job, self.hold = job, hold
        self.name, self.nerves, self.muscles = job.name, job.nerves, job.muscles

    def start(self) -> np.ndarray:
        return self.job.start()

    def step(self, setting: int) -> Step:
        total = 0.0
        for _ in range(self.hold):
            seen, reward, final, over = self.job.step(setting)
            total += reward
            if final or over:
                break
        return Step(seen, total, final, over)

    def report(self) -> Dict[str, float]:
        return self.job.report()
