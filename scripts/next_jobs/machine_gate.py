"""How much room there is on the machine, and whether the fast copy is Siemens' machine.

    python scripts/next_jobs/machine_gate.py same
    python scripts/next_jobs/machine_gate.py gate"""
from __future__ import annotations

import sys
from typing import Dict, Tuple

import numpy as np

from graphite_pencil.jobs.machine import HOLD, LENGTH, Goal, Machines, _siemens, bill, line, loads, toward


def search(free: np.ndarray, load: np.ndarray, seed: int, start: np.ndarray, wide: float = 25.0,
           crowd: int = 200, rounds: int = 14) -> np.ndarray:
    """The best line, moving only the ``free`` numbers of ``start``."""
    rng, best = np.random.default_rng(seed), start.astype(float)
    spread, n = np.where(free, wide, 0.0), load.shape[0]
    for k in range(rounds):
        tries = best + rng.standard_normal((crowd, 6)) * spread
        tries[0] = best
        cost = bill(line(np.repeat(tries, n, 0)), np.tile(load, (crowd, 1)), seed + k)
        elite = tries[np.argsort(cost.reshape(crowd, n).mean(1))[:20]]
        best, spread = elite.mean(0), elite.std(0) + 0.3 * free
    return best


def foresight(load: np.ndarray, seed: int, crowd: int = 160, look: int = 30, rounds: int = 3
              ) -> np.ndarray:
    """Perfect: sees every hidden number and the load to come, and plans ``look`` steps."""
    n, rng = load.shape[0], np.random.default_rng(seed)
    m, total, parts = Machines(load, seed), np.zeros(n), look // HOLD
    plan = np.tile(np.array([50.0, 50.0, 50.0]), (n, parts, 1))
    rows = np.repeat(np.arange(n), crowd)
    for t in range(0, LENGTH, HOLD):
        spread = np.full_like(plan, 15.0)
        for k in range(rounds):
            tries = plan[rows] + rng.standard_normal((n * crowd, parts, 3)) * spread[rows]
            tries = np.clip(tries, 0, 100)
            tries[::crowd] = plan
            twin, cost = m.pick(rows, seed + 7 * t + k), np.zeros(n * crowd)
            for s in range(look):
                cost += twin.step(toward(twin, tries[:, s // HOLD]))
            order = np.argsort(cost.reshape(n, crowd), 1)[:, :16]
            elite = tries.reshape(n, crowd, parts, 3)[np.arange(n)[:, None], order]
            plan, spread = elite.mean(1), elite.std(1) + 1.0
        for _ in range(HOLD):
            total += m.step(toward(m, plan[:, 0]))
        plan = np.concatenate([plan[:, 1:], plan[:, -1:]], 1)
    return total / LENGTH


def logged(n: int, seed: int, hold: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    """A plain log: goals picked at random and held, and what the second half cost."""
    rng = np.random.default_rng(seed)
    m = Machines(loads(n, seed), seed)
    asked, paid = [], []
    for _ in range(LENGTH // hold):
        goal, cost = rng.uniform(0, 100, (n, 3)), np.zeros(n)
        for s in range(hold):
            cost += m.step(toward(m, goal)) * (s >= hold // 2)
        asked.append(np.column_stack([m.now, m.v, m.g, m.h]))
        paid.append(cost / (hold // 2))
    return np.concatenate(asked), np.concatenate(paid)


def learner(x: np.ndarray, y: np.ndarray) -> Goal:
    """No brain: a tree model of what a goal costs at a load, and the cheapest goal there."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06).fit(x, np.log(y))
    axis, tens = np.arange(0, 101, 5.0), np.arange(0, 101, 5.0)
    goals = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    table = np.array([goals[np.argsort(model.predict(np.column_stack(
        [np.full(len(goals), p), goals])))[:20]].mean(0) for p in tens])
    return lambda m: np.stack([np.interp(m.now, tens, table[:, k]) for k in range(3)], 1)


def gate(seed: int = 100) -> Dict[str, np.ndarray]:
    fit, check = loads(24, seed), loads(32, seed + 1)
    start = np.array([50, 50, 50, 0, 0, 0.0])
    fixed = search(np.array([1, 1, 1, 0, 0, 0]), fit, seed, start)
    rule = search(np.array([0, 1, 0, 0, 1, 1]), fit, seed, fixed)
    full = search(np.ones(6), fit, seed, fixed)
    x, y = logged(500, seed)
    print("fixed", fixed.round(), "rule", rule.round(), "line", full.round(), flush=True)
    return {"fixed": bill(line(fixed), check, 1), "simple rule": bill(line(rule), check, 1),
            "no-brain: line in the load": bill(line(full), check, 1),
            f"no-brain: trees, {len(y) * 20:,} steps": bill(learner(x, y), check, 1),
            "perfect": foresight(check, 1)}


def same() -> None:
    """Both machines, moved alike at random: the same averages, or this copy is wrong."""
    ids, n, steps = _siemens(), 60, 200
    rng = np.random.default_rng(0)
    for p in (10.0, 50.0, 90.0):
        moves = rng.uniform(-1, 1, (steps // 10, 3)).repeat(10, 0)
        ours, mine = Machines(np.full((n, steps + 2), p), 0), []
        for move in moves:
            ours.step(np.tile(move, (n, 1)))
            mine.append([ours.fatigue.mean(), ours.used.mean(), ours.penalty.mean()])
        theirs = np.zeros((steps, 3))
        for k in range(n):
            it = ids(p=p, inital_seed=k)
            for t, move in enumerate(moves):
                it.step(move)
                theirs[t] += [it.state["f"], it.state["c"], -it.state["MC"]]
        theirs /= n
        gap = np.abs(np.array(mine) - theirs)
        print(f"load {p:.0f}: mean fatigue, consumption, penalty", theirs.mean(0).round(3),
              "ours", np.array(mine).mean(0).round(3), "| worst penalty gap", gap[:, 2].max())


if __name__ == "__main__":
    if sys.argv[1] == "same":
        same()
    else:
        for who, cost in gate().items():
            print(f"{who:34s} {cost.mean():7.1f}  ±{2 * cost.std() / len(cost) ** 0.5:.1f}")
