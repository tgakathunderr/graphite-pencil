"""What the brain has to beat at the pumps: two rules an operator could write on paper,
tuned on the training year, and a planner that is told the future."""
from __future__ import annotations

from itertools import product
from typing import Dict, NamedTuple

import numpy as np

from graphite_pencil.bench.run import Rule
from graphite_pencil.jobs.data import load
from graphite_pencil.jobs.pumps import (AREA, CEILING, FLOOR, MINUTES, NIGHT, SAFE, SWITCH,
                                        UNSAFE, Pumps, running)

LEVEL, PRICE, ON = 0, 6, 7  # where these sit among the readings
GRID = np.linspace(FLOOR, CEILING, 201)
ON_FLOW = 200.0  # cubic metres an hour: below this a pump is not really running
MARGIN = 0.3  # metres from a limit at which the operators' log gives way


class Band(NamedTuple):
    """Run ``pump`` from ``low`` until ``high``; other limits while power is dear."""

    pump: int
    low: float
    high: float
    dear_low: float
    dear_high: float


def rule(band: Band, dear: float) -> Rule:
    def choose(seen: np.ndarray) -> int:
        costly = seen[PRICE] >= dear
        low, high = (band.dear_low, band.dear_high) if costly else (band.low, band.high)
        return band.pump if seen[LEVEL] < (high if seen[ON] else low) else 0

    return Rule(choose)


def candidates(dear: float = NIGHT.dear) -> Dict[str, Dict[str, Rule]]:
    """Every band to try: one that ignores the price, and one that does not."""
    plain, priced = {}, {}
    for pump, low, high in product((1, 2, 3, 4), (51.0, 52.0, 53.0, 54.0, 55.5),
                                   (54.0, 55.0, 56.0, 56.5)):
        if low >= high:
            continue
        band = Band(pump, low, high, low, high)
        plain[_name(band)] = rule(band, dear)
        for dear_low, dear_high in product((50.5, 51.0, 51.5, 52.0), (51.5, 52.0, 53.0, 54.0)):
            if dear_low < dear_high:
                band = Band(pump, low, high, dear_low, dear_high)
                priced[_name(band)] = rule(band, dear)
    return {"level band": plain, "level band by price": priced}


def _name(band: Band) -> str:
    return ",".join(f"{part:g}" for part in band)


class Logged:
    """The plant's own operators: whichever pump they ran in each quarter of an hour.

    Their choices are replayed as they were, so small errors in the simulator add up. When
    the tank would leave its range, their choice gives way until it is back inside."""

    def __init__(self, year: int) -> None:
        held = load(f"pumps_{year}.npz", "get_pumps.py")
        flow = np.stack([np.nan_to_num(held[f"flow{n}"]) for n in range(1, 5)])
        whole = flow.shape[1] // MINUTES * MINUTES
        blocks = (flow[:, :whole] > ON_FLOW).reshape(4, -1, MINUTES).sum(axis=2)
        self.pumps = np.where(blocks.max(axis=0) * 2 > MINUTES, blocks.argmax(axis=0) + 1, 0)
        self.t = 0

    def act(self, seen: np.ndarray, reward: float, learn: bool) -> int:
        pump = int(self.pumps[self.t])
        self.t += 1
        if seen[LEVEL] < SAFE + MARGIN:
            return pump or 2
        return 0 if seen[LEVEL] > CEILING - MARGIN else pump

    def end(self, seen: np.ndarray, reward: float, final: bool, learn: bool) -> None:
        """The log is over."""


class Oracle:
    """Knows all the demand to come and plans the cheapest way through it.

    Solved backwards over tank level and the pump already running. No agent that has to live
    in the present can be expected to match it: it marks the end of the scale."""

    def __init__(self, job: Pumps) -> None:
        self.job, self.t, self.pump = job, 0, 0
        settings = job.muscles.size
        self.value = np.zeros((job.steps + 1, settings, GRID.size))
        rate = 0.2 * (job.tariff.cheap + job.tariff.dear) / 2  # what water left over is worth
        self.value[-1] = -(GRID - job.first) * AREA * rate
        for t in range(job.steps - 1, -1, -1):
            for setting in range(settings):
                level, cost = self._through(t, setting, GRID)
                ahead = cost + np.interp(level, GRID, self.value[t + 1, setting])
                for before in range(settings):
                    paid = ahead + SWITCH * (setting not in (0, before))
                    self.value[t, before] = (paid if setting == 0 else
                                             np.minimum(self.value[t, before], paid))

    def _through(self, t: int, setting: int, level: np.ndarray):
        """Level and cost after holding ``setting`` through decision ``t``."""
        price, cost = self.job.tariff.at(t * MINUTES), np.zeros_like(level)
        for demand in self.job.demand[t * MINUTES:(t + 1) * MINUTES]:
            flow = 0.0
            if setting:
                flow, power = running(setting - 1, level, demand, self.job.plant.worn[setting - 1])
                cost = cost + power / 60.0 * price
            level = level + (flow - demand) / 60.0 / AREA
            cost = cost + UNSAFE * ((level < SAFE) | (level >= CEILING))
            level = np.clip(level, FLOOR, CEILING)
        return level, cost

    def act(self, seen: np.ndarray, reward: float, learn: bool) -> int:
        here, costs = np.array([seen[LEVEL]]), []
        for setting in range(self.job.muscles.size):
            level, cost = self._through(self.t, setting, here)
            ahead = np.interp(level, GRID, self.value[self.t + 1, setting])
            costs.append(float((cost + ahead)[0]) + SWITCH * (setting not in (0, self.pump)))
        self.pump = int(np.argmin(costs))
        self.t += 1
        return self.pump

    def end(self, seen: np.ndarray, reward: float, final: bool, learn: bool) -> None:
        """The plan is spent."""
