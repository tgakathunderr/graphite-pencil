"""Does learning at work pay? A year on plants that are true to life: their pumps stray from
their published curves, and in half the years one of pumps 2 to 4 wears badly on the way.

    python scripts/on_the_job.py final weights/kaggle-2 --out reports/on-the-job

"final" plants (seed 11000) are opened once, after everything was chosen on "dev" ones."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import mean, stdev
from typing import Callable, Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from graphite_pencil import Pencil
from graphite_pencil.bench.plan import WEEKDAY
from graphite_pencil.bench.run import Rule, work
from graphite_pencil.bench.school import TEST_YEAR
from graphite_pencil.careful import Careful
from graphite_pencil.jobs.presets import USUAL, World, some_world, true_to_life
from graphite_pencil.jobs.pumps import DAY, demand_of
from graphite_pencil.jobs.twin import Practised, PumpTwin

PLANTS, BRAINS = 12, (0, 1, 2)
DRAWN = {"dev": 10_000, "final": 11_000}
PRESETS, HOLD, DAYS = 8, 16, 366
RIVALS = ("tuned rule", "twin alone")
PENCILS = ("frozen", "learns from the bill", "practises on the twin")
T95 = 2.2  # Student's t for a 95% range over a dozen plants; the two years of one are averaged


class Task(NamedTuple):
    which: str
    plant: int
    breaks: bool
    who: str
    brain: int
    room: str
    days: int


class TwinAlone:
    """No brain at all: always the preset the twin reckons saves most."""

    def __init__(self, twin: PumpTwin) -> None:
        self.twin = twin

    def act(self, seen: np.ndarray, reward: float, learn: bool) -> int:
        self.twin.watch(seen)
        return int(np.argmax([self.twin.saved(seen, choice) for choice in range(PRESETS)]))

    def end(self, seen: np.ndarray, reward: float, final: bool, learn: bool) -> None:
        """The twin keeps what it knows."""


def plant(which: str, number: int, breaks: bool) -> World:
    """The same plant with and without the breakdown."""
    rng = np.random.default_rng((DRAWN[which], number))
    return true_to_life(rng, some_world(rng, healthy=0.35), breaks)


def worker(task: Task, world: World) -> Tuple[object, bool]:
    """Who does the work, and whether they learn from it."""
    if task.who == "tuned rule":
        return Rule(lambda seen: USUAL["pumps"]), False
    twin = PumpTwin(world.tariff, PRESETS, HOLD)
    if task.who == "twin alone":
        return TwinAlone(twin), False
    hand = Pencil.load(Path(task.room) / f"graphite-pencil-{task.brain}.npz").job("pumps")
    if task.who == "frozen":
        return hand, False
    if task.who == "learns from the bill":
        return Careful(hand, seed=task.brain), True
    return Practised(hand, twin, seed=task.brain), True


def live(task: Task) -> Dict:
    world, year = plant(task.which, task.plant, task.breaks), TEST_YEAR[task.which]
    who, learn = worker(task, world)
    found = work(world.job(demand_of(year)[:task.days * DAY], WEEKDAY[year], PRESETS, HOLD),
                 who, learn)
    return {"plant": task.plant + 1, "breaks": task.breaks, "who": task.who, "brain": task.brain,
            **{key: round(float(value), 3) for key, value in found.items()}}


def tasks(which: str, room: str, days: int, plants: int) -> List[Task]:
    return [Task(which, number, breaks, who, brain, room, days)
            for number in range(plants) for breaks in (False, True)
            for who in RIVALS + PENCILS for brain in (BRAINS if who in PENCILS else (0,))]


def report(lines: List[Dict]) -> str:
    """Mean bills over plants and brains, and how each worker compares with the frozen brain."""
    def bill(who: str, number: int, breaks: Optional[bool]) -> float:
        return mean(line["bill"] for line in lines if (line["who"], line["plant"]) == (who, number)
                    and breaks in (None, line["breaks"]))

    out, numbers = ["# A year at work", "", "Money a day; lower is better."], sorted(
        {line["plant"] for line in lines})
    for breaks, title in ((None, "All years"), (False, "Years in which nothing breaks"),
                          (True, "Years in which a pump wears badly on the way")):
        out += ["", f"## {title}", "", "| Who | Money a day | Against the frozen brain | "
                "Pump starts a day | Worst minutes a day out of range |", "|---|---|---|---|---|"]
        for who in RIVALS + PENCILS:
            gaps = [bill(who, n, breaks) - bill("frozen", n, breaks) for n in numbers]
            own = [line for line in lines if line["who"] == who
                   and breaks in (None, line["breaks"])]
            give = T95 * stdev(gaps) / len(gaps) ** 0.5 if len(gaps) > 1 else float("nan")
            against = "" if who == "frozen" else f"{mean(gaps):+.1f} ± {give:.1f}"
            out.append(f"| {who} | {mean(bill(who, n, breaks) for n in numbers):.1f} | {against} | "
                       f"{mean(line['starts_per_day'] for line in own):.1f} | "
                       f"{max(line['unsafe_minutes_per_day'] for line in own):.2f} |")
    return "\n".join(out) + "\n"


def main(run: Callable[[Task], Dict] = live) -> None:
    ask = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("which", choices=tuple(DRAWN))
    ask.add_argument("room", help="the folder with the three brains")
    ask.add_argument("--out", type=Path, required=True)
    ask.add_argument("--hands", type=int, default=8)
    ask.add_argument("--days", type=int, default=DAYS)
    ask.add_argument("--plants", type=int, default=PLANTS)
    a = ask.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    lines: List[Dict] = []
    with ProcessPoolExecutor(a.hands) as pool, (a.out / "exam.jsonl").open("w") as file:
        for done in as_completed([pool.submit(run, task)
                                  for task in tasks(a.which, a.room, a.days, a.plants)]):
            lines.append(done.result())
            file.write(json.dumps(lines[-1]) + "\n")
            file.flush()
    text = report(lines)
    (a.out / "REPORT.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
