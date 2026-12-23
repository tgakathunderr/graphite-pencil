"""Wake the trained model and let it steer the water pumps for a month.

    python scripts/get_pumps.py            # once: fetches the plant's public logs
    python examples/trained.py graphite-pencil.npz"""
from __future__ import annotations

import sys

from graphite_pencil import Pencil
from graphite_pencil.bench.plan import WEEKDAY
from graphite_pencil.bench.run import Rule, work
from graphite_pencil.jobs.presets import World
from graphite_pencil.jobs.pumps import DAY, demand_of

YEAR, DAYS = 2012, 30
PRESETS, HOLD = 8, 16  # what the shipped model was taught with: 8 presets, 4 hours each
TUNED = 1  # the preset that did best in school
WORN = World(worn=(0.0, 0.15, 0.0, 0.0))  # the plant's favourite pump has lost 15%


def main(path: str) -> None:
    pencil, demand = Pencil.load(path), demand_of(YEAR)[:DAYS * DAY]
    print("it knows:", ", ".join(pencil.jobs))
    for name, world in (("as it is", World()), ("favourite pump worn", WORN)):
        def bill(worker) -> float:
            return work(world.job(demand, WEEKDAY[YEAR], PRESETS, HOLD), worker, False)["bill"]
        print(f"{name}: {bill(pencil.job('pumps')):.0f} a day, "
              f"tuned rule {bill(Rule(lambda seen: TUNED)):.0f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
