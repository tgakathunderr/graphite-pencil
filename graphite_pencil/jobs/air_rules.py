"""What the brain has to beat at the blowers: the benchmark's own fixed air, the ammonia
controller at its best single target, and the same with one target for dear power and
another for cheap, all tuned on the training days."""
from __future__ import annotations

from itertools import product
from typing import Dict

from graphite_pencil.bench.run import Rule
from graphite_pencil.jobs.air import TARGETS

PRICE = 9  # where it sits among the readings
DEAR = 0.15  # any price above this is the dear one


def fixed(setting: int) -> Rule:
    return Rule(lambda seen: setting)


def priced(cheap: int, dear: int) -> Rule:
    return Rule(lambda seen: dear if seen[PRICE] > DEAR else cheap)


def candidates() -> Dict[str, Dict[str, Rule]]:
    """Every rule to try, by family."""
    every = range(len(TARGETS))
    return {"one target": {f"{TARGETS[s]:g}": fixed(s) for s in every},
            "target by price": {f"{TARGETS[a]:g},{TARGETS[b]:g}": priced(a, b)
                                for a, b in product(every, every) if a < b}}
