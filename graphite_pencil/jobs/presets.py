"""The presets a site would already have, and plants of many kinds to learn them on.

A pump preset says which pump to lean on and when to fill the tank. A hard limit stands over
every one of them: near empty the strongest pump runs, near full none does."""
from __future__ import annotations

from typing import List, NamedTuple, Optional, Tuple

import numpy as np

from graphite_pencil.jobs.pumps import DAY, Plant, Pumps, Tariff
from graphite_pencil.jobs.shop import Shop
from graphite_pencil.jobs.shop_rules import DAYS
from graphite_pencil.jobs.supervised import Preset, Supervised

LEVEL, PRICE, ON = 0, 6, 7  # where these sit among the pump readings
CUT_IN, CUT_OUT, STRONGEST = 50.6, 56.7, 1  # metres, metres, and the pump that cuts in
SHAPES = ((54.0, 56.5, 50.8, 51.6), (54.0, 56.0, 51.5, 52.0))  # fill from, to; and when dear
SHOP_PRESETS = ((5.0, 5), (5.0, 3), (5.0, 2), (6.0, 3), (6.0, 5), (4.0, 5))  # below, order up to
RATES = slice(8, 12)  # where the pumps' meters sit among the pump readings
USUAL = {"pumps": 1, "shop": 1}  # the preset each site runs today: the one that did best in school
SHOP_HOLD = 7  # days a shop preset is kept


def pump_preset(pump: int, shape: Tuple[float, float, float, float], dear: float) -> Preset:
    low, high, dear_low, dear_high = shape

    def choose(seen: np.ndarray) -> int:
        if seen[LEVEL] < CUT_IN:
            return STRONGEST
        if seen[LEVEL] > CUT_OUT:
            return 0
        start, stop = (dear_low, dear_high) if seen[PRICE] >= dear else (low, high)
        return pump if seen[LEVEL] < (stop if seen[ON] else start) else 0

    return choose


def pump_presets(count: int, tariff: Tariff) -> List[Preset]:
    """The first ``count`` presets: pumps 1 to 4 with one filling habit, then the other."""
    if count not in (4, 8):
        raise ValueError("there are 4 or 8 pump presets")
    return [pump_preset(pump, shape, tariff.dear) for shape in SHAPES[:count // 4]
            for pump in (1, 2, 3, 4)]


def cheapest_pump(seen: np.ndarray) -> int:
    """What a sharp engineer would do: the preset of the pump whose meters last showed the
    least power for a cubic metre, filling as the usual preset does."""
    return int(np.argmin(seen[RATES]))


def shop_preset(below: float, setting: int) -> Preset:
    return lambda seen: setting if seen[DAYS] < below else 0


class World(NamedTuple):
    """One pump plant for one year."""

    worn: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    tariff: Tariff = Tariff()
    demand: float = 1.0  # times the town's own
    off: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # efficiency below the curves
    breaks: Optional[Tuple[int, int, float]] = None  # the day, the pump, and how worn it is then

    def job(self, demand: np.ndarray, weekday: int, presets: int, hold: int) -> Supervised:
        plant = Pumps(demand * self.demand, self.tariff, Plant(self.worn, self.off), weekday,
                      meters=True, breaks=self._broken())
        return Supervised(plant, pump_presets(presets, self.tariff), hold)

    def _broken(self) -> Optional[Tuple[int, Plant]]:
        if self.breaks is None:
            return None
        day, broken, loss = self.breaks
        worn = tuple(loss if pump == broken else w for pump, w in enumerate(self.worn))
        return day * DAY, Plant(worn, self.off)


def some_world(rng: np.random.Generator, healthy: float = 0.0) -> World:
    """A plant drawn at random, on any of three tariffs. A share of them is ``healthy``; in the
    others about half the pumps are worn."""
    worn = tuple(float(w) for w in np.where(rng.random(4) < 0.5, 0.0, rng.uniform(0, 0.15, 4)))
    if rng.random() < healthy:
        worn = (0.0, 0.0, 0.0, 0.0)
    start = int(rng.choice([22, 10, 0]))
    tariff = Tariff(cheap=float(rng.uniform(0.07, 0.13)), dear=float(rng.uniform(0.16, 0.26)),
                    start=start, stop=(start + 8) % 24)
    return World(worn, tariff, float(rng.uniform(0.85, 1.1)))


def true_to_life(rng: np.random.Generator, world: World, breaks: bool) -> World:
    """``world`` with pumps that do not quite follow their curves, and, if it ``breaks``, one
    that wears badly in the first half of the year."""
    off = tuple(float(share) for share in rng.uniform(-0.05, 0.05, 4))
    if not breaks:
        return world._replace(off=off)
    pump = int(rng.integers(1, 4))  # not the one that cuts in near empty: no preset mends that
    loss = min(world.worn[pump] + float(rng.uniform(0.10, 0.25)), 0.30)
    return world._replace(off=off, breaks=(int(rng.integers(60, 180)), pump, loss))


def some_shop(rng: np.random.Generator, days: int, seed: Optional[int] = None) -> Supervised:
    """A shop drawn at random: from a quarter to one and a half times the usual trade."""
    trade = Shop(days, int(rng.integers(10**6, 10**7)) if seed is None else seed,
                 swing=float(rng.uniform(0.0, 0.5)), jump=float(rng.uniform(0.25, 1.5)))
    return Supervised(trade, [shop_preset(*preset) for preset in SHOP_PRESETS], SHOP_HOLD)
