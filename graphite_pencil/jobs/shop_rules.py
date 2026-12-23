"""What the brain has to beat at the shop: the textbook rule that stock software uses,
"below so many days of sales, order up to so many", tuned on the training years."""
from __future__ import annotations

from typing import Dict

from graphite_pencil.bench.run import Rule
from graphite_pencil.jobs.shop import COVER

DAYS = 8  # where stock, counted in days of recent sales, sits among the readings


def reorder(below: float, up_to: int) -> Rule:
    return Rule(lambda seen: up_to if seen[DAYS] < below else 0)


def candidates() -> Dict[str, Dict[str, Rule]]:
    every = range(1, len(COVER))
    return {"every day": {f"{COVER[s]:g}": reorder(1e9, s) for s in every},
            "below, up to": {f"{below:g},{COVER[s]:g}": reorder(below, s) for s in every
                             for below in (4.0, 4.5, 5.0, 5.5, 6.0, 7.0) if below < COVER[s]}}
