"""Wastewater air: blow just enough air into the tanks for the germs that eat ammonia.

Air is over half of a plant's power. A plain controller already blows more when ammonia
rises above a target. Every 15 minutes the brain picks that target, so it can never do
worse than a badly set controller. Power is dear by day and cheap by night.
The plant is the public Benchmark Simulation Model No. 1 (five tanks and a settler), run by
the ``bsm2-python`` package. The sewage is Benchmark Model No. 2's 609 days of influent.
That model settles its sewage first and this one does not, so half of the solids are taken
out here. Its tanks are also twice this plant's size, so half its flow is taken.

    pip install graphite-pencil[air]"""
from __future__ import annotations

import csv
import math
from functools import lru_cache
from importlib.resources import files
from typing import Dict

import numpy as np

from graphite_pencil.bib3.easy import Muscles, Nerves
from graphite_pencil.jobs.base import Job, Step
from graphite_pencil.jobs.pumps import MINUTES, NIGHT, Tariff

A_DAY = 96  # decisions
TARGETS = (1.0, 2.5, 4.0, 6.0, 9.0)  # g/m3 of ammonia in the last tank
MIDDLE, GAIN = 180.0, 40.0  # air (oxygen transfer of tanks 3 and 4, 1/day) on target, and off it
LEAST, MOST = 40.0, 360.0
PLAIN = 240.0  # the benchmark's own fixed setting
LAST = 0.35  # tank 5's share of that, as in the benchmark (240, 240, 84)
SOLIDS = [3, 4, 5, 12, 14]  # columns of the influent file that settle
FLOW, MEAN_FLOW = 15, 10_511.0  # its column, and half of the influent's own mean
O2, NO3, NH4 = 7, 8, 9  # where these sit in a stream
LIMIT = 4.0  # g/m3 of ammonia the benchmark allows out
# Our own assumption, not a published tariff: 50 a year for each kg of pollution units a day.
DIRT = 50.0 / 365.0
USUAL = 4.5  # money a quarter of an hour usually costs; reward is what was saved on it
WARM = 3  # days run at the plant's fixed setting before the job begins


@lru_cache(maxsize=1)
def sewage() -> np.ndarray:
    """Time and 21 components, a row for each quarter of an hour of 609 days."""
    path = files("bsm2_python") / "data" / "dyninfluent_bsm2.csv"
    with path.open(encoding="utf-8-sig") as file:
        raw = np.array([[float(x) for x in row] for row in csv.reader(file)])
    raw[:, SOLIDS] *= 0.5
    raw[:, FLOW] *= MEAN_FLOW / raw[:, FLOW].mean()
    raw.setflags(write=False)
    return raw


class Air(Job):
    """Days ``first`` to ``last`` of the sewage. ``fouled`` is the share of air lost to
    clogged diffusers, whose power is paid for all the same."""

    name = "air"
    nerves = Nerves(size=11)
    muscles = Muscles(size=len(TARGETS))

    def __init__(self, first: int, last: int, fouled: float = 0.0,
                 tariff: Tariff = NIGHT) -> None:
        if not WARM <= first < last or last * A_DAY >= len(sewage()):
            raise ValueError(f"days must run from {WARM} up to 608, first before last")
        self.first, self.last, self.fouled, self.tariff = first, last, fouled, tariff
        self.steps = (last - first) * A_DAY

    def start(self) -> np.ndarray:
        from bsm2_python import BSM1OL  # a heavy import, needed by this job alone
        stretch = sewage()[(self.first - WARM) * A_DAY:self.last * A_DAY + 1].copy()
        stretch[:, 0] -= stretch[0, 0]
        self.plant, self.moment = BSM1OL(data_in=stretch), 0
        self.bills, self.power, self.dirt, self.out = [], [], [], []
        for _ in range(WARM * A_DAY):
            self.blow(PLAIN)
        self.bills, self.power, self.dirt, self.out = [], [], [], []
        return self._seen()

    def blow(self, air: float) -> float:
        """Run the plant for one decision and return what it cost."""
        reach = 1.0 - self.fouled
        self.plant.step(self.moment, np.array([0.0, 0.0, air, air, LAST * air]) * reach)
        power = self.plant.perf_factors_all[self.moment, 1] / reach  # kWh a day
        dirt = self.plant.eqi_all[self.moment]  # kg of pollution units a day
        cost = (power * self.price() + dirt * DIRT) / A_DAY
        self.moment += 1
        self.air = air
        self.bills.append(cost)
        self.power.append(power)
        self.dirt.append(dirt)
        self.out.append(self.plant.ys_eff[NH4])
        return cost

    def step(self, setting: int) -> Step:
        setting = int(setting)
        if not 0 <= setting < len(TARGETS):
            raise ValueError(f"there is no target {setting}")
        over = self.plant.y_out5[NH4] - TARGETS[setting]
        cost = self.blow(min(max(MIDDLE + GAIN * over, LEAST), MOST))
        return Step(self._seen(), USUAL - cost, False, len(self.bills) >= self.steps)

    def price(self) -> float:
        return self.tariff.at(self.moment * MINUTES)

    def _seen(self) -> np.ndarray:
        plant = self.plant
        flow = plant.y_in[min(self.moment, len(plant.y_in) - 1), FLOW - 1]
        turn = 2.0 * math.pi * (self.moment % A_DAY) / A_DAY
        return np.array([
            plant.y_out2[NH4], plant.y_out5[NH4], plant.y_out5[NO3], plant.y_out3[O2],
            plant.y_out5[O2], flow / MEAN_FLOW, math.sin(turn), math.cos(turn),
            self.air / MOST, self.price(), plant.ys_eff[NH4]], dtype=np.float64)

    def report(self) -> Dict[str, float]:
        out = np.array(self.out)
        return {"bill": float(np.mean(self.bills)) * A_DAY,
                "power_per_day": float(np.mean(self.power)),
                "pollution_per_day": float(np.mean(self.dirt)),
                "ammonia": float(out.mean()), "hours_over_limit_per_day":
                float((out > LIMIT).mean() * 24.0)}

