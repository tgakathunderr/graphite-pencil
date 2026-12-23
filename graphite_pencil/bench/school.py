"""The school of the shipped model: many plants to learn on, and an exam on others.

"dev" plants run on the town's demand of 2014 and choose the settings. "final" ones run on
2012 and are opened once, after that. Every run of the school that opens them needs new seeds:
5000 and 7000 were used up by the first (``reports/kaggle-1``). Brains and rivals all learn on 2013 (and, for the
final, 2014), on plants drawn from the same lot."""
from __future__ import annotations

from functools import lru_cache
from typing import Callable, Dict, List, NamedTuple, Tuple

import numpy as np

from graphite_pencil.bench.plan import WEEKDAY
from graphite_pencil.bench.run import Worker, work
from graphite_pencil.jobs.compared import Compared
from graphite_pencil.jobs.presets import USUAL, World, some_shop, some_world
from graphite_pencil.jobs.pumps import DAY, demand_of
from graphite_pencil.jobs.supervised import Supervised

Told = Callable[[Dict], None]
TEST_YEAR = {"dev": 2014, "final": 2012}
SCHOOL_YEARS = {"dev": (2013,), "final": (2013, 2014)}
DRAWN = {"dev": 8_000, "final": 9_000}  # seeds of the random test plants
SHOPS = 10  # random shops in an exam
HEALTHY, WORN = 6, 10  # random plants of each kind in an exam
SCHOOL_HEALTHY = 0.35  # share of healthy plants in school
AHEAD = {"pumps": 96, "shop": 21}  # steps a choice is followed for when judged by what it saved


class Course(NamedTuple):
    presets: int = 8  # at the pumps
    hold: int = 32  # quarters of an hour a pump preset is kept
    plants: int = 48  # plant-years of school
    shops: int = 48  # shops of ``shop_days`` in school
    shop_days: int = 730
    paid: str = "saved"  # what the brain hears in school: money "saved", or the plain "bill"
    # Smaller only to try the machinery out:
    days: int = 366  # of each plant's year
    exam_days: int = 1_825  # of trade in each shop of the exam
    tests: int = 99  # of each job, at most


@lru_cache(maxsize=None)
def _demand(year: int, days: int) -> np.ndarray:
    return demand_of(year)[:days * DAY]


def worlds(which: str) -> Dict[str, World]:
    """The plants of an exam, all drawn at random."""
    rng = np.random.default_rng(DRAWN[which])
    return {**{f"healthy plant {n + 1}": some_world(rng, healthy=1.0) for n in range(HEALTHY)},
            **{f"worn plant {n + 1}": some_world(rng) for n in range(WORN)}}


def exam_jobs(which: str, course: Course,
              job: str) -> Dict[str, Callable[[], Supervised]]:
    if job == "pumps":
        year = TEST_YEAR[which]
        return {name: (lambda world=world: world.job(_demand(year, course.days), WEEKDAY[year],
                                                    course.presets, course.hold))
                for name, world in list(worlds(which).items())[:course.tests]}
    first = DRAWN[which]
    return {f"random shop {n + 1}": (lambda n=n: some_shop(np.random.default_rng(first + n),
                                                          course.exam_days, first + n))
            for n in range(min(SHOPS, course.tests))}


def lessons(which: str, course: Course, seed: int,
            jobs: Tuple[str, ...]) -> List[Tuple[str, Callable]]:
    """What is worked in school, in order: the jobs take turns, so neither is learned last."""
    rng, years = np.random.default_rng((seed, 1)), SCHOOL_YEARS[which]
    drawn: Dict[str, List[Callable]] = {"pumps": [], "shop": []}
    for n in range(course.plants):
        world, year = some_world(rng, SCHOOL_HEALTHY), years[n % len(years)]
        drawn["pumps"].append(lambda world=world, year=year: world.job(
            _demand(year, course.days), WEEKDAY[year], course.presets, course.hold))
    for _ in range(course.shops):
        own = int(rng.integers(10**9))
        drawn["shop"].append(lambda own=own: some_shop(np.random.default_rng(own),
                                                       course.shop_days))
    queue = [((n + 0.5) / len(drawn[job]), job, make) for job in jobs
             for n, make in enumerate(drawn[job])]
    return [(job, make) for _, job, make in sorted(queue, key=lambda item: item[:2])]


def teach(crew: Callable[[str, Supervised], Worker], plan: List[Tuple[str, Callable]],
          course: Course, tell: Callable[[str], None] = lambda line: None) -> None:
    for n, (job, make) in enumerate(plan):
        stretch = make()
        if course.paid == "saved":
            stretch = Compared(stretch, USUAL[job], look=max(AHEAD[job] // stretch.hold, 1))
        found = work(stretch, crew(job, stretch), learn=True)
        tell(f"{n + 1} of {len(plan)}  {job}: {found['bill']:.2f}")


def examine(which: str, course: Course, job: str, mode: str, wake: Callable[[Supervised], Worker],
            learn: bool, told: Told) -> None:
    """Each test starts from the same state: ``wake`` returns the examinee afresh."""
    for test, make in exam_jobs(which, course, job).items():
        stretch = make()
        found = work(stretch, wake(stretch), learn)
        told({"job": job, "test": test, "mode": mode,
              **{key: round(float(value), 3) for key, value in found.items()}})
