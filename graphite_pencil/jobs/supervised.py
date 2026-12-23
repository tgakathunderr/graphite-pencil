"""Work through the controller a site already has, not around it.

The controller goes on running the machine at its own pace. The brain only chooses which of
its presets it runs with. Every choice is one the site would allow, and with the brain
switched off the site is as it was."""
from __future__ import annotations

from copy import copy
from typing import Callable, Dict, Sequence

import numpy as np

from graphite_pencil.bib3.easy import Muscles
from graphite_pencil.jobs.base import Job, Step

Preset = Callable[[np.ndarray], int]  # readings in, the machine's setting out


class Supervised(Job):
    """``job`` run by one of ``presets``, chosen anew every ``hold`` of the job's steps."""

    def __init__(self, job: Job, presets: Sequence[Preset], hold: int) -> None:
        if hold < 1 or not presets:
            raise ValueError("a preset must be held for at least one step, and there must be one")
        self.job, self.presets, self.hold = job, tuple(presets), hold
        self.name, self.nerves = job.name, job.nerves
        self.muscles = Muscles(size=len(self.presets))

    def start(self) -> np.ndarray:
        self.seen = self.job.start()
        return self.seen

    def step(self, setting: int) -> Step:
        preset, total = self.presets[int(setting)], 0.0
        for _ in range(self.hold):
            self.seen, reward, final, over = self.job.step(int(preset(self.seen)))
            total += reward
            if final or over:
                break
        return Step(self.seen, total, final, over)

    def fork(self) -> "Supervised":
        twin = copy(self)
        twin.job = self.job.fork()
        return twin

    def meets(self, other: "Supervised") -> bool:
        return self.job.meets(other.job)

    def worth(self) -> float:
        return self.job.worth()

    def report(self) -> Dict[str, float]:
        return self.job.report()
