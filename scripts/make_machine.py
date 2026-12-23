"""Teach three brains the machine job on nothing but its own bills, save them, and set each
saved file and every rival one exam on loads never used before.

    python scripts/make_machine.py --out /kaggle/working
    python scripts/make_machine.py --out /tmp/trial --quick     # in miniature, on practice loads
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).parent / "next_jobs"))
import brain
from final_machine import LOADS, RULES, report, sit
from graphite_pencil import Pencil
from graphite_pencil.jobs import nudges
from graphite_pencil.jobs.machine import HOLD, LENGTH, loads
from graphite_pencil.pencil import SMALL
from machine_gate import foresight

JOB, READINGS, BUDGET, SEEDS = "machine", 15, 24_000, (10, 11, 12)
LEARNERS = ("dqn", "dqn-paced", "lines", "trees")
TURNS = LENGTH // HOLD


def teach(out: Path, seed: int, budget: int, which: str) -> Dict:
    """School, then the exam sat by the file that was saved, not by the brain in memory."""
    usual, path = brain.usual_bill(), out / f"machine-{seed}.npz"
    pencil = Pencil(seed, engine="rust", settings=SMALL)
    hand = pencil.job(JOB, READINGS, len(nudges.NUDGES))
    school = [loads(1, 10_000 * (seed + 1) + k) for k in range(budget // TURNS)]
    spent = [brain.stretch(hand, load, k, usual, True) for k, load in enumerate(school)]
    pencil.save(path)
    rule = [float(nudges.run(RULES["rule"], load, k)[0]) for k, load in enumerate(school)]
    return {"who": "pencil", "seed": seed, "budget": budget, "which": which,
            "costs": examined(path, which), "spent": spent, "rule_spent": rule}


def examined(path: Path, which: str) -> list:
    hand, check = Pencil.load(path).job(JOB), loads(*LOADS[which])
    return [brain.stretch(hand, check[[i]], 1000 + i, None, False) for i in range(len(check))]


def task(job: Tuple[Path, str, int, int, str]) -> Dict:
    out, who, seed, budget, which = job
    if who == "pencil":
        return teach(out, seed, budget, which)
    if who == "perfect":
        return {"who": who, "seed": seed, "budget": 0, "which": which, "spent": None,
                "rule_spent": None, "costs": [float(c) for c in foresight(loads(*LOADS[which]), 1)]}
    return sit(who, seed, budget, which)


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__)
    ask.add_argument("--out", type=Path, required=True)
    ask.add_argument("--quick", action="store_true")
    ask.add_argument("--crew", type=int, default=4)
    a = ask.parse_args()
    which, budget = ("dev", 800) if a.quick else ("final", BUDGET)
    room = a.out / "machine-exam"
    room.mkdir(parents=True, exist_ok=True)
    plan = [(a.out, "pencil", seed, budget, which) for seed in SEEDS]
    plan += [(a.out, who, 10, 0, which) for who in ("rule", "swing", "perfect")]
    plan += [(a.out, who, seed, budget, which) for who in LEARNERS for seed in SEEDS]
    with ProcessPoolExecutor(a.crew) as crew:
        for done in as_completed([crew.submit(task, job) for job in plan]):
            run = done.result()
            name = f"{run['who']}-{run['seed']}-{run['budget']}"
            (room / f"{name}.json").write_text(json.dumps(run))
            print(name, round(float(np.mean(run["costs"])), 2), flush=True)
    text = "# Tuning a machine: the exam\n" + report(room) + "\n"
    (a.out / "MACHINE.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
