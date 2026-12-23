"""School with a fair marker: each choice is paid by what it saved, not by what the day cost.

Demand and the price of power move the bill far more than any one choice does, so in the plain
bill a good choice is hard to hear. Here the simulator replays the same hours twice from the
same moment: once with the choice, once with the setting the site usually runs, both followed
by the usual one until the two come together again. The difference is the reward.

Those savings add up, over a stretch, to exactly what was saved. Only a simulator can do this:
a real site lives each hour once."""
from __future__ import annotations

from typing import Dict

import numpy as np

from graphite_pencil.jobs.base import Job, Step


class Compared(Job):
    """``job``, with rewards measured against its setting ``usual``. ``look`` is how many
    decisions ahead the two may be followed before what still differs is valued as it is."""

    def __init__(self, job: Job, usual: int, look: int = 12) -> None:
        if not 0 <= usual < job.muscles.size or look < 1:
            raise ValueError("the usual setting must exist, and look at least one decision ahead")
        self.job, self.usual, self.look = job, usual, look
        self.name, self.nerves, self.muscles = job.name, job.nerves, job.muscles

    def start(self) -> np.ndarray:
        return self.job.start()

    def step(self, setting: int) -> Step:
        if int(setting) == self.usual:
            return self.job.step(setting)._replace(reward=0.0)
        theirs = self.job.fork()
        step = self.job.step(setting)
        saved = step.reward - theirs.step(self.usual).reward
        ours, over = self.job.fork(), step.final or step.over
        for _ in range(self.look):
            if over or ours.meets(theirs):
                break
            one, other = ours.step(self.usual), theirs.step(self.usual)
            saved += one.reward - other.reward
            over = one.final or one.over
        return step._replace(reward=saved + ours.worth() - theirs.worth())

    def report(self) -> Dict[str, float]:
        return self.job.report()
