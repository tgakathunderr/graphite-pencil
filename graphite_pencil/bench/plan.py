"""What is trained on, and what is held back.

"dev" splits were looked at while building. "final" ones are opened once, after
everything here was settled."""
from __future__ import annotations

from typing import Callable, Dict, List, NamedTuple, Optional, Sequence

from graphite_pencil.bench.crew import Post
from graphite_pencil.jobs.base import Job, Paced
from graphite_pencil.jobs.nose import Nose, sniffs
from graphite_pencil.jobs.pumps import DAY, NIGHT, SOLAR, Plant, Pumps, Tariff, demand_of
from graphite_pencil.jobs.shop import Shop

SPLITS = ("dev", "final")
PUMP_HOLD = 8  # quarters of an hour a pump choice is held: two hours
WEEKDAY = {2012: 6, 2013: 1, 2014: 2}  # of the first of January; Monday is 0
HALF = 182  # days
WORN = Plant(worn=(0.0, 0.15, 0.0, 0.0))  # the plant's favourite pump loses 15%
JUMP = 0.4  # demand at the shop falls to this share
YEARS = 3_650  # days of trade in a test of the shop

Make = Callable[[], Job]


class Split(NamedTuple):
    train: Dict[str, List[Make]]
    passes: Dict[str, int]  # times through the training stretches
    test: Dict[str, List[Make]]


class Change(NamedTuple):
    """Something about a known job changes for good. The brain lives through it on one
    stretch and is examined on another, both changed (``later``) and as it was (``back``)."""

    job: str
    live: Make
    later: Make
    back: Make


def pumps(year: int, hold: int = PUMP_HOLD, tariff: Tariff = NIGHT, plant: Plant = Plant(),
          half: Optional[int] = None) -> Make:
    """A year at the pumps, or its first (0) or second (1) ``half``."""
    def make() -> Job:
        demand, day = demand_of(year), 0
        if half is not None:
            day = half * HALF
            demand = demand[:HALF * DAY] if half == 0 else demand[HALF * DAY:]
        return Paced(Pumps(demand, tariff, plant, (WEEKDAY[year] + day) % 7), hold)

    return make


def shop(days: int, seed: int, jump: float = 1.0) -> Make:
    return lambda: Shop(days, seed, jump=jump)


def nose(*batches: int) -> Make:
    return lambda: Nose(*sniffs(batches))


def split(which: str, hold: int = PUMP_HOLD) -> Split:
    """``hold`` is the pace at the pumps, for rivals that decide more often."""
    shops = [shop(10_000, 900), shop(10_000, 910)]
    if which == "dev":
        return Split({"pumps": [pumps(2013, hold)], "shop": shops, "nose": [nose(1, 2, 3)]},
                     {"pumps": 8, "shop": 1, "nose": 2},
                     {"pumps": [pumps(2014, hold)], "shop": [shop(YEARS, 901)], "nose": [nose(4, 5, 6)]})
    if which == "final":
        return Split({"pumps": [pumps(2013, hold), pumps(2014, hold)], "shop": shops,
                      "nose": [nose(1, 2, 3, 4, 5, 6)]},
                     {"pumps": 4, "shop": 1, "nose": 2},
                     {"pumps": [pumps(2012, hold)], "shop": [shop(YEARS, seed) for seed in range(3)],
                      "nose": [nose(7, 8, 9, 10)]})
    raise ValueError(f"split must be dev or final, not {which!r}")


def posts(which: str, names: Sequence[str]) -> List[Post]:
    chosen = split(which)
    return [Post(name, chosen.train[name] * chosen.passes[name]) for name in names]


def changes(which: str, hold: int = PUMP_HOLD) -> Dict[str, Change]:
    year, seed = (2014, 902) if which == "dev" else (2012, 3)
    back = pumps(year, hold, half=1)
    return {
        "favourite pump worn": Change("pumps", pumps(year, hold, plant=WORN, half=0),
                                      pumps(year, hold, plant=WORN, half=1), back),
        "cheap power moves to midday": Change("pumps", pumps(year, hold, tariff=SOLAR, half=0),
                                              pumps(year, hold, tariff=SOLAR, half=1), back),
        "demand falls by 60%": Change("shop", shop(YEARS, seed, JUMP), shop(YEARS, seed + 1, JUMP),
                                      shop(YEARS, seed + 1))}
