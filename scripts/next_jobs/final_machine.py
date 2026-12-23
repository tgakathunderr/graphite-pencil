"""The machine's final exam, on loads never used before. One learner a call:

    python scripts/next_jobs/final_machine.py pencil 10 8000 final
    python scripts/next_jobs/final_machine.py report reports/next-jobs/final

"dev" sits the same exam on practice loads, to try this script out."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

import brain
from graphite_pencil.jobs import nudges
from graphite_pencil.jobs.machine import HOLD, LENGTH, loads
from swings import swing

LOADS = {"dev": (16, 101), "final": (64, 777_000)}  # how many stretches, and their seed
RULES = {"rule": lambda m, seen, t: np.zeros(len(seen), int), "swing": swing(3, 2, 2)}


def sit(who: str, seed: int, budget: int, which: str) -> Dict:
    """Costs on every load of the exam, and what the learning itself cost a step."""
    check, spent = loads(*LOADS[which]), None
    if who in RULES:
        costs = np.mean([nudges.run(RULES[who], check, s) for s in range(seed, seed + 4)], 0)
    elif who in ("trees", "lines"):
        costs = brain.logged(brain.usual_bill(), check, seed, budget, who)
    else:
        usual, hand = brain.usual_bill(), brain.hired(who, 15, len(nudges.NUDGES), seed, budget)
        spent = [brain.stretch(hand, loads(1, 10_000 * (seed + 1) + k), k, usual, True)
                 for k in range(budget // (LENGTH // HOLD))]
        costs = [brain.stretch(hand, check[[i]], 1000 + i, usual, False) for i in range(len(check))]
    same = None if spent is None else [float(nudges.run(RULES["rule"], loads(
        1, 10_000 * (seed + 1) + k), k)[0]) for k in range(len(spent))]
    return {"who": who, "seed": seed, "budget": budget, "which": which,
            "costs": [float(c) for c in costs], "spent": spent, "rule_spent": same}


def report(room: Path) -> str:
    """Everyone against the pencil, resampling learners and loads both."""
    runs = [json.loads(path.read_text()) for path in sorted(room.glob("*.json"))]
    table = {}
    for run in runs:
        table.setdefault((run["who"], run["budget"]), []).append(run["costs"])
    rng, lines = np.random.default_rng(0), []
    for budget in sorted({b for w, b in table if w == "pencil"}):
        ours = np.array(table["pencil", budget])
        lines += [f"\n## After {budget:,} decisions\n", "| Who | Cost a step | Pencil minus them |",
                  "|---|---|---|", f"| **pencil** | **{ours.mean():.1f}** | |"]
        for (who, size), costs in sorted(table.items(), key=lambda kv: np.mean(kv[1])):
            if who == "pencil" or size not in (0, budget):
                continue
            low, high = _range(ours, np.array(costs), rng)
            lines.append(f"| {who} | {np.mean(costs):.1f} | {ours.mean() - np.mean(costs):+.1f} "
                         f"({low:+.1f} to {high:+.1f}) |")
    for run in runs:
        if run["spent"] and run["seed"] == 10:
            gap = np.array(run["spent"]) - np.array(run["rule_spent"])
            lines.append(f"\n{run['who']}, {run['budget']:,}: while learning it cost "
                         f"{gap.mean():+.1f} a step against the rule; by fifths "
                         + ", ".join(f"{part.mean():+.1f}" for part in np.array_split(gap, 5)))
    return "\n".join(lines)


def _range(ours: np.ndarray, theirs: np.ndarray, rng: np.random.Generator, tries: int = 4000
           ) -> List[float]:
    gaps = []
    for _ in range(tries):
        load = rng.integers(0, ours.shape[1], ours.shape[1])
        a = ours[rng.integers(0, len(ours), len(ours))][:, load].mean()
        b = theirs[rng.integers(0, len(theirs), len(theirs))][:, load].mean()
        gaps.append(a - b)
    return list(np.percentile(gaps, [2.5, 97.5]))


if __name__ == "__main__":
    if sys.argv[1] == "report":
        print(report(Path(sys.argv[2])))
    else:
        print(json.dumps(sit(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])))
