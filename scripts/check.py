"""The first quick check of each job, kept because it is how the sewage job was judged. The
other jobs are now trained by scripts/train.py and examined by scripts/exam.py.

    python scripts/check.py air --who brain --seed 900
    python scripts/check.py air --who rules

Each run trains on the training stretch, then works the held-out stretch twice from the
same saved state: frozen, and still learning. One JSON line per run goes to reports/."""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path
from typing import Callable, Dict, NamedTuple

from graphite_pencil.bench.run import Dice, work
from graphite_pencil.jobs.base import Job

HANDS = 6  # rules tried at once
LOG = Path(__file__).parents[1] / "reports" / "quick_check.jsonl"


class Task(NamedTuple):
    train: Callable[[], Job]
    test: Callable[[], Job]
    rules: Callable[[], Dict]


def task(name: str) -> Task:
    """Development splits only. The final ones (pumps 2012, sewage from day 245, gas batches
    7 to 10, shop seeds 0 to 9) are opened once, by scripts/final.py."""
    if name == "air":
        from graphite_pencil.jobs import air, air_rules
        return Task(lambda: air.Air(3, 170), lambda: air.Air(170, 244), air_rules.candidates)
    if name == "shop":
        from graphite_pencil.jobs import shop, shop_rules
        return Task(lambda: shop.Shop(10_000, 900), lambda: shop.Shop(3_650, 901),
                    shop_rules.candidates)
    if name == "pumps":
        from graphite_pencil.jobs import pump_rules, pumps
        return Task(lambda: pumps.Pumps(pumps.demand_of(2013), weekday=1),
                    lambda: pumps.Pumps(pumps.demand_of(2014), weekday=2), pump_rules.candidates)
    if name == "nose":
        from graphite_pencil.jobs import nose
        return Task(lambda: nose.Nose(*nose.sniffs([1, 2, 3])),
                    lambda: nose.Nose(*nose.sniffs([4, 5, 6])), dict)
    raise ValueError(f"no job called {name}")


def keep(line: Dict) -> None:
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a", encoding="utf-8") as file:
        file.write(json.dumps(line) + "\n")
    print(json.dumps(line), flush=True)


def trial(name: str, family: str, key: str) -> float:
    job = task(name)
    return work(job.train(), job.rules()[family][key], learn=False)["bill"]


def rules(name: str) -> None:
    job = task(name)
    keep({"job": name, "who": "chance",
          **work(job.test(), Dice(job.test().muscles.size, 0), learn=False)})
    if name == "pumps":
        from graphite_pencil.jobs.pump_rules import Logged, Oracle
        keep({"job": name, "who": "operators' log", **work(job.test(), Logged(2014), False)})
        keep({"job": name, "who": "knows the future",
              **work(job.test(), Oracle(job.test()), False)})
    with ProcessPoolExecutor(HANDS) as pool:
        for family, tried in job.rules().items():
            bills = dict(zip(tried, pool.map(trial, repeat(name), repeat(family), tried,
                                             chunksize=4)))
            best = min(bills, key=bills.get)
            keep({"job": name, "who": family, "set": best, "trained": bills[best],
                  **work(job.test(), tried[best], learn=False)})


def brain(name: str, seed: int, passes: int) -> None:
    from graphite_pencil.bib3_rs import BIB
    job = task(name)
    grow = lambda: BIB().plug(job.train().nerves, job.train().muscles, seed)
    body, begun, lived = grow(), time.time(), []
    for _ in range(passes):
        lived.append(work(job.train(), body, learn=True)["bill"])
    with tempfile.TemporaryDirectory() as room:
        path = Path(room) / "brain.npz"
        body.save(path)
        for learn in (False, True):
            woken = grow()
            woken.load(path)
            keep({"job": name, "who": "brain", "seed": seed, "learning": learn, "lived": lived,
                  **work(job.test(), woken, learn), "seconds": round(time.time() - begun)})


def dqn(name: str, seed: int, passes: int) -> None:
    from copy import deepcopy
    from graphite_pencil.bench.dqn import DQN
    job = task(name)
    rival, begun, lived = DQN(job.train().nerves.size, job.train().muscles.size, seed), time.time(), []
    for _ in range(passes):
        lived.append(work(job.train(), rival, learn=True)["bill"])
    for learn in (False, True):
        keep({"job": name, "who": "dqn", "seed": seed, "learning": learn, "lived": lived,
              **work(job.test(), deepcopy(rival), learn), "seconds": round(time.time() - begun)})


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__)
    ask.add_argument("job")
    ask.add_argument("--who", choices=("rules", "brain", "dqn"), required=True)
    ask.add_argument("--seed", type=int, default=900)
    ask.add_argument("--passes", type=int, default=1)
    a = ask.parse_args()
    if a.who == "rules":
        rules(a.job)
    else:
        {"brain": brain, "dqn": dqn}[a.who](a.job, a.seed, a.passes)


if __name__ == "__main__":
    main()
