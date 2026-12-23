"""Train or tune the rivals on what the pencil trains on, and set them the same exam.

    python scripts/rivals.py dev rules pumps
    python scripts/rivals.py dev dqn shop --seed 900
    python scripts/rivals.py dev students nose"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
from itertools import repeat
from typing import Dict, Optional


from graphite_pencil.bench.book import Book
from graphite_pencil.bench.exam import score, sit
from graphite_pencil.bench.plan import PUMP_HOLD, SPLITS, changes, posts, split
from graphite_pencil.bench.run import Dice, Rule, work
from graphite_pencil.jobs.base import Paced

HANDS = 5  # rules tried at once


def rulebook(job: str) -> Dict[str, Dict[str, Rule]]:
    if job == "pumps":
        from graphite_pencil.jobs.pump_rules import candidates
        return candidates()
    if job == "shop":
        from graphite_pencil.jobs.shop_rules import candidates
        return candidates()
    return {}


def trial(which: str, job: str, hold: int, change: Optional[str], family: str, key: str) -> float:
    """The bill of one rule in training, or on the stretch where a change is lived through."""
    stretches = [changes(which, hold)[change].live] if change else split(which, hold).train[job]
    return score(rulebook(job)[family][key], stretches, False)["bill"]


def rules(which: str, job: str) -> None:
    settings = split(which).test[job][0]().muscles.size
    sit(which, [job], lambda: lambda _: Dice(settings, 0), Book(which, "chance", "0", job).keep, False)
    tune(which, job, PUMP_HOLD, "")
    if job == "pumps":
        tune(which, job, 1, ", every 15 minutes")  # as a real level switch would
        _pump_marks(which)


def tune(which: str, job: str, hold: int, note: str) -> None:
    """Try every rule on the training stretches and examine the best of each family. Then
    do what a careful engineer would: tune it again after each change."""
    with ProcessPoolExecutor(HANDS) as pool:
        for family, tried in rulebook(job).items():
            def best(change: Optional[str] = None) -> str:
                bills = pool.map(trial, repeat(which), repeat(job), repeat(hold), repeat(change),
                                 repeat(family), tried, chunksize=4)
                return min(zip(bills, tried))[1]

            first = best()
            book = Book(which, family + note, first, job)
            sit(which, [job], lambda: lambda _: tried[first], book.keep, False, hold)
            for name, change in changes(which, hold).items():
                if change.job == job:
                    again = tried[best(name)]
                    book.keep(job, f"{name}, later", "tuned again",
                              score(again, [change.later], False))


def _pump_marks(which: str) -> None:
    """The plant's own operators, and a planner that knows the future. Both decide every
    quarter of an hour, eight times as often as the pencil."""
    from graphite_pencil.jobs.pump_rules import Logged, Oracle
    year = 2014 if which == "dev" else 2012
    job = split(which).test["pumps"][0]()
    fast = job.job if isinstance(job, Paced) else job
    Book(which, "operators' log", str(year), "pumps").keep(
        "pumps", "held out", "frozen", work(fast, Logged(year), False))
    Book(which, "knows the future", str(year), "pumps").keep(
        "pumps", "held out", "frozen", work(fast, Oracle(fast), False))


def dqn(which: str, job: str, seed: int, gamma: float) -> None:
    from graphite_pencil.bench.dqn import DQN, Settings
    stretches = posts(which, [job])[0].stretches
    first = stretches[0]()
    rival = DQN(first.nerves.size, first.muscles.size, seed, replace(Settings(), gamma=gamma))
    for make in stretches:
        print(f"{job}: {work(make(), rival, True)['bill']:.2f}", flush=True)

    def wake():
        woken = deepcopy(rival)
        return lambda _: woken

    sit(which, [job], wake, Book(which, f"dqn {gamma:g}", str(seed), job).keep)


def students(which: str) -> None:
    from graphite_pencil.jobs.nose_rules import Forest, Neighbours, compare
    batches = lambda job: (job.x, job.gas, job.batch)
    train, test = (batches(part["nose"][0]()) for part in (split(which).train, split(which).test))
    room = len(train[0]) + len(test[0])
    ways = {"frozen": (False, True), "told right or wrong": (True, False),
            "told the true gas": (True, True)}
    for name, make in (("nearest neighbours", lambda: Neighbours(room)), ("forest", Forest)):
        book = Book(which, name, "0", "nose")
        for mode, (learn, truth) in ways.items():
            found = compare(make(), train, test, learn, truth)
            book.keep("nose", "held out", mode, {k: round(float(v), 3) for k, v in found.items()})


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__)
    ask.add_argument("split", choices=SPLITS)
    ask.add_argument("who", choices=("rules", "dqn", "students"))
    ask.add_argument("job", choices=("pumps", "shop", "nose"))
    ask.add_argument("--seed", type=int, default=900)
    ask.add_argument("--gamma", type=float, default=0.99)
    a = ask.parse_args()
    if a.who == "dqn":
        dqn(a.split, a.job, a.seed, a.gamma)
    elif a.who == "rules":
        rules(a.split, a.job)
    else:
        students(a.split)


if __name__ == "__main__":
    main()
