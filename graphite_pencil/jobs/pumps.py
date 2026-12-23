"""Water pumps: keep a town's tank in range for the least money.

Every 15 minutes one of four fixed-speed pumps runs, or none. Demand is the town's own,
measured each minute. Pump and pipe curves are the plant's, as published with the Pump
Scheduling testbed (Donancio et al., arXiv 2210.11111). Power is hydraulic power *divided*
by efficiency: the testbed's own code multiplies by it, which disagrees with the plant's
power meters (``scripts/check_pumps.py``).

The tariff is not the plant's, which was never published. It is a plain two-rate one."""
from __future__ import annotations

import math
from copy import copy
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np

from graphite_pencil.bib3.easy import Muscles, Nerves
from graphite_pencil.jobs.base import Job, Step
from graphite_pencil.jobs.data import load

MINUTES = 15  # between decisions
DAY = 1440
FLOOR, CEILING = 47.0, 57.0  # the tank's bottom and top, in metres of head
SAFE = 50.0  # three metres of water: the plant's own minimum
AREA = math.pi * 44.0 ** 2 / 4  # of the tank, in square metres
WEIGHT = 1000.0 * 9.81 / 3600.0 / 1000.0  # kW to lift one cubic metre an hour by one metre
MOTOR = 0.95  # share of electric power that reaches the pump's shaft
PIPE = (-2.713e-09, 6.504e-06, 4.384e-07, -1.768e-04)

FLOWS = (
    (0.0, 320.0, 570.0, 670.0, 897.0, 1099.0, 1298.0, 1597.3, 1823.2),
    (0.0, 240.0, 494.0, 694.0, 899.0, 1095.7, 1209.3, 1465.3),
    (0.0, 237.0, 470.0, 645.0, 797.3, 1000.3, 1208.7, 1410.0),
    (0.0, 195.0, 440.0, 659.7, 806.3, 998.7, 1204.0),
)
HEADS = (
    (76.81, 74.70, 71.61, 71.75, 72.29, 69.99, 67.95, 61.88, 55.79),
    (74.15, 72.15, 70.78, 69.34, 66.44, 62.75, 60.12, 52.57),
    (63.84, 62.46, 61.98, 60.61, 58.68, 54.87, 50.07, 43.83),
    (64.13, 63.19, 61.62, 59.35, 56.61, 51.21, 43.71),
)
EFFICIENCIES = (
    (0.00, 38.60, 55.55, 60.68, 72.28, 78.85, 83.12, 85.96, 85.07),
    (0.00, 40.65, 63.22, 75.36, 83.02, 87.09, 88.32, 87.11),
    (0.00, 38.28, 61.02, 72.36, 79.05, 84.94, 87.08, 84.91),
    (0.00, 41.95, 67.50, 80.96, 84.84, 86.04, 83.42),
)
HEAD_CURVES = tuple(tuple(map(float, np.polyfit(q, h, 2))) for q, h in zip(FLOWS, HEADS))
WORTH_CURVES = tuple(tuple(map(float, np.polyfit(q, e, 2))) for q, e in zip(FLOWS, EFFICIENCIES))

NEW = (0.21, 0.19, 0.20, 0.19)  # kWh for a cubic metre each pump needs when new
WASTE = 1.0  # kWh for a cubic metre: the most a pump's reading shows, as when it stalls
WATER = 0.2  # kWh it takes to put a cubic metre in the tank, about
SAME = 0.001  # metres between two tanks that count as equally full

UNSAFE = 1.0  # money a minute costs with the tank out of range
SWITCH = 1.0  # money one pump start costs in wear
USUAL = 6.0  # money a quarter of an hour usually costs
REWARD = 5.0  # money that makes one unit of reward


@dataclass(frozen=True)
class Tariff:
    """Money per kWh: ``cheap`` from hour ``start`` to hour ``stop``, ``dear`` otherwise."""

    cheap: float = 0.10
    dear: float = 0.20
    start: int = 22
    stop: int = 6

    def at(self, minute: int) -> float:
        hour = minute % DAY // 60
        inside = (self.start <= hour < self.stop if self.start < self.stop
                  else hour >= self.start or hour < self.stop)
        return self.cheap if inside else self.dear


NIGHT = Tariff()
SOLAR = Tariff(start=10, stop=18)  # cheap power moves to the middle of the day


@dataclass(frozen=True)
class Plant:
    """The state of the machinery. ``worn`` is the share of head and efficiency each lost.
    ``off`` is how far each one's efficiency lies below its published curve besides."""

    worn: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    off: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


@lru_cache(maxsize=4096)
def _worn_curve(pump: int, worn: float) -> Tuple[float, float, float]:
    h2, h1, h0 = (c * (1.0 - worn) for c in HEAD_CURVES[pump])
    return h2, h1, h0


def running(pump: int, level, demand, worn: float = 0.0, off: float = 0.0):
    """Flow (cubic metres an hour) and electric power (kW) of one pump against the pipes.

    A pump too worn to reach the tank's level stalls: it moves nothing, and draws what it
    would at the smallest flow it was measured at."""
    h2, h1, h0 = _worn_curve(pump, worn)
    a = h2 - (PIPE[0] * demand + PIPE[1])
    b = h1 - (PIPE[2] * demand + PIPE[3])
    reach = b * b - 4.0 * a * (h0 - level)
    if isinstance(level, np.ndarray):
        stalled = reach < 0.0
        flow = np.where(stalled, FLOWS[pump][1], (-b - np.maximum(reach, 0.0) ** 0.5) / (2.0 * a))
        return np.where(stalled, 0.0, flow), _power(pump, flow, (h2, h1, h0), worn, off)
    if reach < 0.0:
        return 0.0, _power(pump, FLOWS[pump][1], (h2, h1, h0), worn, off)
    flow = (-b - reach ** 0.5) / (2.0 * a)
    return flow, _power(pump, flow, (h2, h1, h0), worn, off)


def _power(pump: int, flow, curve: Tuple[float, float, float], worn: float, off: float = 0.0):
    head = (curve[0] * flow + curve[1]) * flow + curve[2]
    e2, e1, e0 = WORTH_CURVES[pump]
    worth = ((e2 * flow + e1) * flow + e0) * (1.0 - worn) * (1.0 - off) / 100.0
    return WEIGHT * flow * head / worth / MOTOR


def demand_of(year: int) -> np.ndarray:
    """The town's demand each minute, with gaps carried over from the last reading."""
    raw = load(f"pumps_{year}.npz", "get_pumps.py")["demand"].astype(np.float64)
    good = np.isfinite(raw) & (raw > 0)
    last = np.maximum.accumulate(np.where(good, np.arange(raw.size), 0))
    return np.where(good[last], raw[last], raw[good][0])


class Pumps(Job):
    """``demand`` is one value a minute, starting at midnight. ``weekday`` is the first day's
    (Monday is 0). With ``meters`` the kWh per cubic metre each pump last needed is among the
    readings, as any plant with power and flow meters can work out. ``breaks`` is a minute, and
    the state the machinery is in from then on."""

    name = "pumps"
    nerves = Nerves(size=9, intero=1)
    muscles = Muscles(size=5)  # none, or one of the four

    def __init__(self, demand: np.ndarray, tariff: Tariff = NIGHT, plant: Plant = Plant(),
                 weekday: int = 0, level: float = 53.5, meters: bool = False,
                 breaks: Optional[Tuple[int, Plant]] = None) -> None:
        self.demand = [float(d) for d in demand]
        self.steps = len(self.demand) // MINUTES
        if self.steps < 1:
            raise ValueError("the demand is shorter than one decision")
        self.tariff, self.plant, self.weekday, self.first = tariff, plant, weekday, level
        self.meters, self.breaks = meters, breaks
        if meters:
            self.nerves = Nerves(size=Pumps.nerves.size + len(NEW), intero=1)

    def start(self) -> np.ndarray:
        self.level, self.minute, self.pump = self.first, 0, 0
        self.lately = self.demand[0]  # demand over about the last day
        self.levels: List[float] = []
        self.money = self.energy = self.lifted = self.used = 0.0
        self.starts = self.unsafe = 0
        self.rates = list(NEW)
        return self._seen()

    def step(self, setting: int) -> Step:
        setting = int(setting)
        if not 0 <= setting < self.muscles.size:
            raise ValueError(f"there is no pump setting {setting}")
        price, spent, pumped, unsafe = self.tariff.at(self.minute), 0.0, 0.0, 0
        started = setting not in (0, self.pump)
        broken = self.breaks is not None and self.minute >= self.breaks[0]
        plant = self.breaks[1] if broken else self.plant
        worn, off = (plant.worn[setting - 1], plant.off[setting - 1]) if setting else (0.0, 0.0)
        for demand in self.demand[self.minute:self.minute + MINUTES]:
            flow = 0.0
            if setting:
                flow, power = running(setting - 1, self.level, demand, worn, off)
                spent += power / 60.0
                pumped += flow / 60.0
            self.level += (flow - demand) / 60.0 / AREA
            self.lifted += flow / 60.0
            self.used += demand / 60.0
            unsafe += self.level < SAFE or self.level >= CEILING
            self.level = min(max(self.level, FLOOR), CEILING)
            self.lately += (demand - self.lately) / DAY
        if setting:
            self.rates[setting - 1] = min(spent / max(pumped, 1e-9), WASTE)
        self.minute += MINUTES
        self.pump = setting
        self.energy += spent
        self.unsafe += unsafe
        self.starts += started
        cost = spent * price + UNSAFE * unsafe + SWITCH * started
        self.money += cost
        self.levels.append(self.level)
        return Step(self._seen(), (USUAL - cost) / REWARD, False, self.minute // MINUTES >= self.steps)

    def _seen(self) -> np.ndarray:
        now = min(self.minute, len(self.demand) - 1)
        turn = 2.0 * math.pi * (self.minute % DAY) / DAY
        day = (self.weekday + self.minute // DAY) % 7
        return np.array([
            self.level, self.demand[now], self.lately, math.sin(turn), math.cos(turn),
            float(day >= 5), self.tariff.at(self.minute), float(self.pump > 0),
            *(self.rates if self.meters else ()), comfort(self.level)], dtype=np.float64)

    def fork(self) -> "Pumps":
        """Shares the demand, which never changes, and starts its own log."""
        twin = copy(self)
        twin.levels, twin.rates = [], list(self.rates)
        return twin

    def meets(self, other: "Pumps") -> bool:
        return self.pump == other.pump and abs(self.level - other.level) < SAME

    def worth(self) -> float:
        middle = (self.tariff.cheap + self.tariff.dear) / 2
        return self.level * AREA * WATER * middle / REWARD

    def report(self) -> Dict[str, float]:
        days = self.minute / DAY
        # Water left in the tank was paid for and will be used, and water missing is owed.
        owed = (self.first - self.level) * AREA
        rate = self.energy / max(self.lifted, 1.0)
        middle = (self.tariff.cheap + self.tariff.dear) / 2
        return {"bill": (self.money + owed * rate * middle) / days,
                "kwh_per_m3": rate, "energy_per_day": self.energy / days,
                "starts_per_day": self.starts / days, "unsafe_minutes_per_day": self.unsafe / days,
                "lowest": min(self.levels), "highest": max(self.levels)}


def comfort(level: float) -> float:
    """1 while the tank is well inside its range, falling to 0 at the limits."""
    return min(max(min((level - SAFE) / 1.0, (CEILING - level) / 0.5), 0.0), 1.0)
