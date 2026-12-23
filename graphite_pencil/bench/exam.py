"""One exam for everybody: held-out work, then work after something changed for good.

``wake`` returns the examinee as it was after training, afresh each time: a function from a
job's name to its worker. "frozen" learns nothing; "on the job" goes on learning."""
from __future__ import annotations

from typing import Callable, Dict, List, Sequence

import numpy as np

from graphite_pencil.bench.plan import PUMP_HOLD, Make, changes, split
from graphite_pencil.bench.run import Worker, work

Crew = Callable[[str], Worker]
Keep = Callable[[str, str, str, Dict[str, float]], None]


def score(worker: Worker, stretches: Sequence[Make], learn: bool) -> Dict[str, float]:
    reports: List[Dict[str, float]] = [work(make(), worker, learn) for make in stretches]
    return {key: round(float(np.mean([r[key] for r in reports])), 3) for key in reports[0]}


def sit(which: str, jobs: Sequence[str], wake: Callable[[], Crew], keep: Keep,
        learns: bool = True, hold: int = PUMP_HOLD) -> None:
    """Sit the exam. ``keep`` is told the job, the test, the mode and what was found."""
    tests = split(which, hold).test
    for job in jobs:
        keep(job, "held out", "frozen", score(wake()(job), tests[job], False))
        if learns:
            keep(job, "held out", "on the job", score(wake()(job), tests[job], True))
    for name, change in changes(which, hold).items():
        if change.job not in jobs:
            continue
        crew = wake()
        keep(change.job, name, "frozen", score(crew(change.job), [change.live], False))
        keep(change.job, f"{name}, later", "untaught", score(crew(change.job), [change.later], False))
        keep(change.job, f"{name}, then back", "untaught", score(crew(change.job), [change.back], False))
        if not learns:
            continue
        crew = wake()
        keep(change.job, name, "on the job", score(crew(change.job), [change.live], True))
        keep(change.job, f"{name}, later", "taught", score(crew(change.job), [change.later], False))
        keep(change.job, f"{name}, then back", "taught", score(crew(change.job), [change.back], False))


def lifetime(which: str, jobs: Sequence[str], wake: Callable[[], Crew], keep: Keep) -> None:
    """Live through every change and every new batch in a row, then show what is left of
    each job: the held-out work of the pumps and the shop, and the oldest gas batches."""
    chosen = split(which)
    exams = {job: chosen.train[job] if job == "nose" else chosen.test[job] for job in jobs}
    crew = wake()
    for job in jobs:
        keep(job, "lifetime", "before", score(crew(job), exams[job], False))
    crew = wake()
    for change in changes(which).values():
        if change.job in jobs:
            work(change.live(), crew(change.job), True)
    if "nose" in jobs:
        for make in chosen.test["nose"]:
            work(make(), crew("nose"), True)
    for job in jobs:
        keep(job, "lifetime", "after", score(crew(job), exams[job], False))
