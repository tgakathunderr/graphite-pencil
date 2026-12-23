"""Make the model that ships, from nothing to report. Meant for a free Kaggle CPU session.

    python scripts/make_model.py --out /kaggle/working          # a few hours on 4 cores
    python scripts/make_model.py --out try --quick              # a minute: only that it runs. It never opens the final exam

1. Choose the settings on development plants (seeds 900 to 902).
2. Teach three brains (seeds 0, 1, 2) both jobs with those settings.
3. Set them and every rival the final exam: plants and shops drawn at random and not seen
   until now, on the town's demand of 2012 (earlier exams used that year too).

Brain 0 ships, whatever its marks: picking the best of three by its exam would flatter it.
Results go to ``exam.jsonl`` as they come, and ``REPORT.md`` sums them up."""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import time
import traceback
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Tuple

import numpy as np

from graphite_pencil import Pencil
from graphite_pencil.bench.run import Dice, Rule, work
from graphite_pencil.bench.school import Course, exam_jobs, examine, lessons, teach
from graphite_pencil.careful import Careful
from graphite_pencil.jobs.presets import cheapest_pump
from graphite_pencil.pencil import SMALL, BrainConfig

SHORTLIST = ((16, "saved", 0.85), (16, "saved", 0.5), (32, "saved", 0.5),
             (16, "bill", 0.85))  # hours held x 4, what it is paid by, how far ahead it cares
DEV_SEEDS, SEEDS = (900, 901, 902), (0, 1, 2)
JOBS = ("pumps", "shop")
FINAL_PLANTS = 96
PLANNED = 3  # of the exam plants are also given to the planner, which is slow


class Recipe(NamedTuple):
    course: Course
    gamma: float
    exam: str = "final"  # "dev" when only trying the machinery out


def grow(which: str, recipe: Recipe, seed: int, jobs: Tuple[str, ...], tag: str) -> Pencil:
    pencil = Pencil(seed=seed * 100, settings=_settings(recipe))

    def crew(job, stretch):
        return pencil.job(job, stretch.nerves.size, stretch.muscles.size, stretch.nerves.intero)

    teach(crew, lessons(which, recipe.course, seed, jobs), recipe.course,
          lambda line: print(f"{time.strftime('%H:%M:%S')} {tag}: {line}", flush=True))
    return pencil


def try_out(args: Tuple[Recipe, int, str]) -> List[Dict]:
    """One recipe on the development plants, frozen."""
    recipe, seed, room = args
    path, found = Path(room) / f"dev-{os.getpid()}.npz", []
    grow("dev", recipe, seed, ("pumps",), f"dev {_name(recipe)}").save(path)
    examine("dev", recipe.course, "pumps", "frozen",
            lambda stretch: Pencil.load(path).job("pumps"), False, found.append)
    path.unlink()
    return [{"split": "dev", "who": "pencil", "seed": seed, "recipe": _name(recipe), **line}
            for line in found]


def pencil_exam(args: Tuple[Recipe, int, str]) -> List[Dict]:
    recipe, seed, room = args
    path, found = Path(room) / f"graphite-pencil-{seed}.npz", []
    grow(recipe.exam, recipe, seed, JOBS, f"brain {seed}").save(path)
    for job in JOBS:
        examine(recipe.exam, recipe.course, job, "frozen",
                lambda stretch: Pencil.load(path).job(job), False, found.append)
        examine(recipe.exam, recipe.course, job, "on the job",
                lambda stretch: Careful(Pencil.load(path).job(job), seed=seed), True, found.append)
    return [{"split": recipe.exam, "who": "pencil", "seed": seed, **line} for line in found]


def dqn_exam(args: Tuple[Recipe, int, str, float]) -> List[Dict]:
    """The backprop rival: the same presets, school and exam."""
    from graphite_pencil.bench.dqn import DQN, Settings
    recipe, seed, job, gamma = args
    held: Dict[str, DQN] = {}

    def crew(name, stretch):
        if name not in held:
            held[name] = DQN(stretch.nerves.size, stretch.muscles.size, seed,
                             replace(Settings(), gamma=gamma))
        return held[name]

    teach(crew, lessons(recipe.exam, recipe.course, seed, (job,)), recipe.course)
    found: List[Dict] = []
    examine(recipe.exam, recipe.course, job, "frozen", lambda s: deepcopy(held[job]), False, found.append)
    examine(recipe.exam, recipe.course, job, "on the job",
            lambda s: Careful(deepcopy(held[job]), seed=seed), True, found.append)
    return [{"split": recipe.exam, "who": f"dqn {gamma:g}", "seed": seed, **line} for line in found]


def preset_exam(args: Tuple[Recipe, str, int]) -> List[Dict]:
    """One preset left alone: first in school, where a site would tune it, then the exam."""
    recipe, job, preset = args
    keep, found = Rule(lambda seen: preset), []
    school = [work(make(), keep, False)["bill"] for name, make in
              lessons(recipe.exam, recipe.course, 0, (job,))]
    examine(recipe.exam, recipe.course, job, "frozen", lambda s: keep, False, found.append)
    who = f"preset {preset + 1}"
    return [{"split": "school", "who": who, "job": job, "test": "all", "bill": float(np.mean(school))},
            *({"split": recipe.exam, "who": who, **line} for line in found)]


def other_marks(args: Tuple[Recipe, str]) -> List[Dict]:
    """Chance, a rule that reads the meters, and a planner that knows the future."""
    from graphite_pencil.jobs.pump_rules import Oracle
    recipe, test = args
    if test == "chance":
        found: List[Dict] = []
        for job in JOBS:
            settings = next(iter(exam_jobs(recipe.exam, recipe.course, job).values()))().muscles.size
            examine(recipe.exam, recipe.course, job, "frozen", lambda s: Dice(settings, 0), False,
                    found.append)
        chance, found = [{"who": "chance", **line} for line in found], []
        examine(recipe.exam, recipe.course, "pumps", "frozen", lambda s: Rule(cheapest_pump), False,
                found.append)
        meter = [{"who": "cheapest pump", **line} for line in found]
        return [{"split": recipe.exam, **line} for line in chance + meter]
    plant = exam_jobs(recipe.exam, recipe.course, "pumps")[test]().job
    marks = {"knows the future": Oracle(plant)}
    return [{"split": recipe.exam, "who": who, "job": "pumps", "test": test, "mode": "frozen",
             "bill": work(plant, worker, False)["bill"]} for who, worker in marks.items()]


def _call(task: Tuple[Callable, Tuple]) -> List[Dict]:
    """One task. A failure is written down and the others go on: hours may hang on them."""
    begun = time.time()
    try:
        lines = task[0](task[1])
    except Exception:
        traceback.print_exc()
        return [{"split": "failed", "task": f"{task[0].__name__} {task[1][1:]}",
                 "why": traceback.format_exc(limit=-3)}]
    print(f"{time.strftime('%H:%M:%S')} done in {time.time() - begun:.0f} s: "
          f"{task[0].__name__} {task[1][1:]}", flush=True)
    return lines


def _name(recipe: Recipe) -> str:
    return f"held {recipe.course.hold // 4} h, paid by {recipe.course.paid}, gamma {recipe.gamma:g}"


def _settings(recipe: Recipe) -> BrainConfig:
    return replace(SMALL, ganglia=replace(SMALL.ganglia, gamma=recipe.gamma))


def choose(recipes: List[Recipe], lines: List[Dict], seeds: Tuple[int, ...]) -> Recipe:
    """The cheapest over all development plants and seeds, among those whose every seed
    finished."""
    bills = {}
    for recipe in recipes:
        own = [line for line in lines if line.get("recipe") == _name(recipe)]
        if {line["seed"] for line in own} == set(seeds):
            bills[recipe] = float(np.mean([line["bill"] for line in own]))
            print(f"{_name(recipe)}: {bills[recipe]:.1f}", flush=True)
    if not bills:
        raise RuntimeError("no recipe finished on every seed")
    return min(bills, key=bills.get)


def report(lines: List[Dict], chosen: Recipe) -> str:
    """Bills by test. The tuned rule is the preset that did best in school."""
    final = [line for line in lines if line["split"] == chosen.exam and "recipe" not in line]
    text = [f"# Graphite Pencil: {chosen.exam} exam", "", f"Settings chosen on development plants: "
            f"{_name(chosen)}.", "", "Money a day; lower is better, and below zero is profit. "
            "Means over three brains, or three DQNs."]
    for job in JOBS:
        school = {l["who"]: l["bill"] for l in lines if l["split"] == "school" and l["job"] == job}
        tuned = min(school, key=school.get)
        here = [line for line in final if line["job"] == job]
        columns = [("pencil", "frozen"), ("pencil", "on the job"), (tuned, "frozen"),
                   *sorted({(l["who"], l["mode"]) for l in here if l["who"].startswith("dqn")}),
                   ("chance", "frozen"), ("cheapest pump", "frozen"),
                   ("knows the future", "frozen")]
        columns = [c for c in columns if any((l["who"], l["mode"]) == c for l in here)]
        heads = [f"tuned rule ({who})" if who == tuned else f"{who}, {mode}" if
                 who.startswith(("pencil", "dqn")) else who for who, mode in columns]
        text += ["", f"## {job}", "", "| Test | " + " | ".join(heads) + " | best preset in hindsight |",
                 "|---" * (len(heads) + 2) + "|"]
        tests = list(dict.fromkeys(line["test"] for line in here))
        rows = {test: [_mean(here, test, *c) for c in columns] + [min(
            (l["bill"] for l in here if l["test"] == test and l["who"].startswith("preset")),
            default=None)] for test in tests}
        text += [f"| {test} | " + " | ".join("" if v is None else f"{v:.1f}" for v in row) + " |"
                 for test, row in rows.items()]
        kinds = sorted({test.rsplit(" ", 1)[0] for test in rows})  # "healthy plant 3" is one of its kind
        for kind in (*kinds, "") if len(kinds) > 1 else ("",):
            whole = [None if None in column else float(np.mean(column)) for column in
                     zip(*(row for test, row in rows.items() if test.startswith(kind)))]
            text += [f"| **mean{', ' + kind if kind else ''}** | " + " | ".join(
                "" if v is None else f"**{v:.1f}**" for v in whole) + " |"]
    unsafe = [l["unsafe_minutes_per_day"] for l in final if l["who"] == "pencil" and l["job"] == "pumps"]
    text += ["", f"Tank out of its safe range under the pencil: {np.mean(unsafe):.2f} minutes a day "
             f"on average, {max(unsafe):.2f} in the worst test."]
    return "\n".join(text) + "\n"


def _mean(lines: List[Dict], test: str, who: str, mode: str):
    found = [l["bill"] for l in lines if (l["test"], l["who"], l["mode"]) == (test, who, mode)]
    return float(np.mean(found)) if found else None


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("--out", type=Path, required=True)
    ask.add_argument("--hands", type=int, default=os.cpu_count() or 1)
    ask.add_argument("--quick", action="store_true")
    a = ask.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    book = a.out / "exam.jsonl"
    if book.exists():
        raise SystemExit(f"{book} exists: the final exam is sat once. Use a new folder.")
    base = Course(plants=2, shops=2, shop_days=30, days=4, exam_days=30, tests=2) if a.quick else Course()
    shortlist = SHORTLIST[:2] if a.quick else SHORTLIST
    dev_seeds, seeds = (DEV_SEEDS[:1], SEEDS[:1]) if a.quick else (DEV_SEEDS, SEEDS)
    recipes = [Recipe(base._replace(hold=hold, paid=paid), gamma) for hold, paid, gamma in shortlist]
    lines: List[Dict] = []

    def run(tasks: List[Tuple[Callable, Tuple]]) -> None:
        for found in pool.imap_unordered(_call, tasks):
            lines.extend(found)
            with book.open("a", encoding="utf-8") as file:
                file.writelines(json.dumps(line) + "\n" for line in found)

    room = str(a.out)
    with multiprocessing.get_context("spawn").Pool(a.hands, maxtasksperchild=1) as pool:
        run([(try_out, (recipe, seed, room)) for recipe in recipes for seed in dev_seeds])
        chosen = choose(recipes, lines, dev_seeds)
        chosen = (chosen._replace(exam="dev") if a.quick else
                  chosen._replace(course=chosen.course._replace(plants=FINAL_PLANTS)))
        (a.out / "chosen.json").write_text(json.dumps(
            {"name": _name(chosen), **chosen.course._asdict(), "gamma": chosen.gamma}, indent=1))
        print("chosen:", _name(chosen), flush=True)
        planned = list(exam_jobs(chosen.exam, chosen.course, "pumps"))[:PLANNED]
        gammas = ({"pumps": 0.85, "shop": 0.99} if chosen.course.paid == "bill" else
                  dict.fromkeys(JOBS, chosen.gamma))  # DQN's own best for the plain bill
        run([(pencil_exam, (chosen, seed, room)) for seed in seeds]
            + [(dqn_exam, (chosen, seed, job, gammas[job])) for job in JOBS for seed in seeds]
            + [(preset_exam, (chosen, "pumps", n)) for n in range(chosen.course.presets)]
            + [(preset_exam, (chosen, "shop", n)) for n in range(6)]
            + [(other_marks, (chosen, test)) for test in ("chance", *planned)])
    (a.out / "REPORT.md").write_text(report(lines, chosen), encoding="utf-8")
    print((a.out / "REPORT.md").read_text(encoding="utf-8"))
    failed = [line for line in lines if line["split"] == "failed"]
    if failed:
        raise SystemExit("these failed, so the report lacks them:\n"
                         + "\n".join(f"{line['task']}\n{line['why']}" for line in failed))


if __name__ == "__main__":
    main()
