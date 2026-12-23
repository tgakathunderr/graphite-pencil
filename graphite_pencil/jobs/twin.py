"""A fair marker for a real pump site.

The plain bill says next to nothing about whether a choice was a good one: the town's demand
and the price of power move it far more. In school a simulator replays each choice against the
usual preset (``compared``). A real site lives each hour once, but it knows its pumps' curves,
its presets and its tariff, so it can work the comparison out.

The twin sees only the readings the brain sees. It learns the town's day as it goes, and how
worn each pump is from what the meters say it needs for a cubic metre."""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

from graphite_pencil.bench.run import work
from graphite_pencil.jobs.compared import Compared
from graphite_pencil.jobs.presets import ON, RATES, USUAL, pump_presets
from graphite_pencil.jobs.pumps import DAY, MINUTES, NEW, WASTE, Plant, Pumps, Tariff, running
from graphite_pencil.jobs.supervised import Supervised

LEVEL, DEMAND, LATELY, SIN, COS, WEEKEND = range(6)  # where these sit among the readings
AHEAD = 96  # quarters of an hour a choice is followed for, as in school
WORN = np.linspace(0.0, 0.5, 51)  # shares of head and efficiency a pump may have lost
PRACTICE = 120  # days of work in one practice
BUSY = 0.1  # how much busier or quieter one day is than another, about
TRUST = 0.3  # how far one new look moves what is held to be true


class PumpTwin:
    """What a choice of preset saved against the ``usual`` one, by the site's own readings."""

    def __init__(self, tariff: Tariff, presets: int = 8, hold: int = 16,
                 usual: int = USUAL["pumps"]) -> None:
        self.tariff, self.hold, self.usual = tariff, hold, usual
        self.presets = pump_presets(presets, tariff)
        self.look = max(AHEAD // hold, 1)
        self.shape = np.full((2, 24), np.nan)  # demand by hour, as a share of the last day's
        self.worn, self.rates = np.zeros(len(NEW)), np.array(NEW)

    def watch(self, seen: np.ndarray) -> None:
        """Take in one set of readings. Call it at every decision, whoever makes it."""
        hour, weekend = _minute(seen) // 60, int(seen[WEEKEND] > 0.5)
        share, old = seen[DEMAND] / max(seen[LATELY], 1e-9), self.shape[weekend, hour]
        self.shape[weekend, hour] = share if np.isnan(old) else old + TRUST * (share - old)
        rates = np.asarray(seen[RATES], dtype=np.float64)
        for pump in np.flatnonzero(rates != self.rates):
            look = _wear(int(pump), float(rates[pump]), float(seen[LEVEL]), float(seen[DEMAND]))
            self.worn[pump] += TRUST * (look - self.worn[pump])
        self.rates = rates.copy()

    def kept(self) -> Dict[str, list]:
        """What it has learned of the site, in plain numbers. An hour not yet seen is None."""
        return {"shape": [[None if np.isnan(h) else float(h) for h in day] for day in self.shape],
                "worn": self.worn.tolist(), "rates": self.rates.tolist()}

    def recall(self, kept: Dict[str, list]) -> None:
        self.shape = np.array(kept["shape"], dtype=np.float64)  # None becomes NaN
        self.worn, self.rates = (np.array(kept[name], dtype=np.float64)
                                 for name in ("worn", "rates"))

    def saved(self, seen: np.ndarray, choice: int) -> float:
        """What ``choice`` saves from ``seen`` on, in units of reward."""
        if int(choice) == self.usual:
            return 0.0
        compared = Compared(self._plant(seen, int(choice)), self.usual, self.look)
        return float(compared.step(int(choice)).reward)

    def stretch(self, seen: np.ndarray, days: int, rng: np.random.Generator) -> Compared:
        """``days`` of work on a plant like this one, to practise on: the town's own day, with
        busier and quieter ones as they come, and each choice marked by what it saved."""
        weekday = np.array([self._day(seen, 0), self._day(seen, 0) if np.isnan(
            self.shape[1]).all() else self._day(seen, 1)])
        busy = np.exp(rng.normal(0.0, BUSY, days))
        first = int(rng.integers(7))
        demand = np.concatenate([weekday[int((first + day) % 7 >= 5)] * busy[day]
                                 for day in range(days)])
        pumps = Pumps(demand, self.tariff, Plant(tuple(map(float, self.worn))), first, meters=True)
        return Compared(Supervised(pumps, self.presets, self.hold), self.usual, self.look)

    def _plant(self, seen: np.ndarray, choice: int) -> Supervised:
        """The site as it stood at ``seen``, with the demand it can expect."""
        start = _minute(seen)
        demand = np.empty(start + (self.look + 1) * self.hold * MINUTES)
        demand[:] = self._day(seen, int(seen[WEEKEND] > 0.5))[np.arange(demand.size) % DAY]
        pumps = Pumps(demand, self.tariff, Plant(tuple(map(float, self.worn))), meters=True)
        plant = Supervised(pumps, self.presets, self.hold)
        plant.start()
        pumps.level, pumps.minute, pumps.lately = float(seen[LEVEL]), start, float(seen[LATELY])
        pumps.rates = [float(rate) for rate in seen[RATES]]
        # Only that a pump runs is among the readings. It is taken to be the one chosen now,
        # so no start is charged for carrying on.
        pumps.pump = choice % len(NEW) + 1 if seen[ON] > 0.5 else 0
        plant.seen = np.array(seen, dtype=np.float64)
        return plant

    def _day(self, seen: np.ndarray, weekend: int) -> np.ndarray:
        """Demand each minute of a day of this kind, in a town as busy as it is now."""
        hours = self.shape[weekend]
        known = np.flatnonzero(~np.isnan(hours))
        if not known.size:
            return np.full(DAY, float(seen[DEMAND]))
        return float(seen[LATELY]) * np.interp(np.arange(DAY), known * 60, hours[known], period=DAY)


class Practised:
    """A hand that learns on the twin and not on the plant.

    On the plant it always makes its best guess, so learning costs the site nothing. It
    practises once the twin has seen ``settle`` decisions, and again whenever a pump has worn
    by ``shift`` more or less than when it last did."""

    def __init__(self, hand, twin: PumpTwin, days: int = PRACTICE, settle: int = 84,
                 shift: float = 0.04, seed: int = 0) -> None:
        self.hand, self.twin, self.days, self.settle, self.shift = hand, twin, days, settle, shift
        self.rng = np.random.default_rng(seed)
        self.count = self.sessions = self.last = 0
        self.known: Optional[np.ndarray] = None  # the wear it last practised with

    def watch(self, seen: np.ndarray) -> None:
        """Take in readings at a decision that someone else makes."""
        self.twin.watch(seen)
        self.count += 1

    def act(self, seen: np.ndarray, reward: float = 0.0, learn: bool = True) -> int:
        self.watch(seen)
        if learn:
            self.rest(seen)
        return int(self.hand.act(seen, 0.0, False))

    def end(self, seen: Optional[np.ndarray] = None, reward: float = 0.0, final: bool = False,
            learn: bool = True) -> None:
        self.hand.end(seen, 0.0, final, False)

    def rest(self, seen: np.ndarray) -> bool:
        """A quiet moment: practise if it is time to. It takes about half a minute."""
        moved = self.known is None or np.abs(self.twin.worn - self.known).max() > self.shift
        if self.count < self.last + self.settle or not moved:
            return False
        self.hand.end(None, 0.0, False, False)  # what follows is not what came before
        work(self.twin.stretch(seen, self.days, self.rng), self.hand, learn=True)
        self.known, self.last, self.sessions = self.twin.worn.copy(), self.count, self.sessions + 1
        return True

    def kept(self) -> Dict[str, object]:
        return {"twin": self.twin.kept(), "count": self.count, "last": self.last,
                "sessions": self.sessions,
                "known": None if self.known is None else self.known.tolist()}

    def recall(self, kept: Dict) -> None:
        self.twin.recall(kept["twin"])
        self.count, self.last, self.sessions = kept["count"], kept["last"], kept["sessions"]
        self.known = None if kept["known"] is None else np.array(kept["known"])
        self.rng = np.random.default_rng(self.sessions)


def _minute(seen: np.ndarray) -> int:
    turn = math.atan2(float(seen[SIN]), float(seen[COS])) / (2.0 * math.pi)
    return round(turn * DAY / MINUTES) * MINUTES % DAY


def _wear(pump: int, rate: float, level: float, demand: float) -> float:
    """The wear at which this pump would need ``rate`` kWh for a cubic metre."""
    needs: List[float] = []
    for worn in WORN:
        flow, power = running(pump, level, demand, float(worn))
        needs.append(min(power / max(flow, 1e-9), WASTE))
    return float(WORN[int(np.argmin(np.abs(np.array(needs) - rate)))])
