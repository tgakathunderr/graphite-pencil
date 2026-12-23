"""Give a job to Graphite Pencil, a DQN, or nobody (no-brain trees with the same experience),
on practice data. Every learner is paid only for the choice it made.

    python scripts/next_jobs/brain.py food-one pencil 0 40000"""
from __future__ import annotations

import json
import sys
import time
from typing import Callable, Optional, Tuple

import numpy as np

sys.path.insert(0, __file__.rsplit("brain.py", 1)[0])
import food
from graphite_pencil.jobs import nudges
import trucks
from graphite_pencil.jobs.machine import HOLD, LENGTH, Machines, loads
from graphite_pencil.jobs.nudges import NUDGES, Eyes, held

STRETCH, READ = 60, 24  # days in a stretch of the food stream; truck readings kept
Learner = object


def hired(who: str, readings: int, settings: int, seed: int, budget: int = 0) -> Learner:
    if who == "pencil":
        from graphite_pencil import Pencil
        return Pencil(seed, engine="rust").job("job", readings, settings)
    from graphite_pencil.bench.dqn import DQN, Settings
    if who == "dqn-paced":  # settled after a third of the budget, and learning at every step
        return DQN(readings, settings, seed, Settings(
            lr=1e-3, gamma=0.85, wait=200, every=1, copy=200, settle=max(budget // 3, 500)))
    return DQN(readings, settings, seed, Settings(gamma=0.85))


def one_by_one(hand: Learner, x: np.ndarray, pay: np.ndarray, rows: np.ndarray, learn: bool
               ) -> np.ndarray:
    """Every row is a case of its own: one choice, one bill, over."""
    did = np.empty(len(rows), int)
    for i, row in enumerate(rows):
        did[i] = hand.act(x[row], 0.0, learn)
        hand.end(x[row], pay[row, did[i]], True, learn)
    return did


def in_order(hand: Learner, x: np.ndarray, pay: np.ndarray, rows: np.ndarray, learn: bool
             ) -> np.ndarray:
    """The rows follow each other, as days do."""
    did, reward = np.empty(len(rows), int), 0.0
    for i, row in enumerate(rows):
        did[i] = hand.act(x[row], reward, learn)
        reward = pay[row, did[i]]
    hand.end(x[rows[-1]], reward, False, learn)
    return did


def tried_trees(x: np.ndarray, pay: np.ndarray, rows: np.ndarray, new: np.ndarray, seed: int
                ) -> np.ndarray:
    """No brain: a tree model of the pay of settings tried at random, once a row."""
    from sklearn.ensemble import HistGradientBoostingRegressor as Trees
    k = pay.shape[1]
    did = np.random.default_rng(seed).integers(0, k, len(rows))
    model = Trees(max_iter=300, learning_rate=0.06).fit(
        np.column_stack([x[rows], did]), pay[rows, did])
    return np.column_stack([model.predict(np.column_stack([x[new], np.full(len(new), c)]))
                            for c in range(k)]).argmax(1)


def do_food(way: str, who: str, seed: int, budget: int) -> Tuple[float, float]:
    day, rng = food.days(), np.random.default_rng(seed)
    old, new = np.flatnonzero(~day.late), np.flatnonzero(day.late)
    fixed = int(day.bills[old].mean(0).argmin())
    pay = (day.bills[:, [fixed]] - day.bills) / day.bills[old, fixed].std()
    if who == "trees":
        did = tried_trees(day.seen, pay, rng.choice(old, budget, False), new, seed)
    else:
        hand = hired(who, day.seen.shape[1], len(food.FACTORS), seed, budget)
        if way == "one":
            one_by_one(hand, day.seen, pay, rng.choice(old, budget, budget > len(old)), True)
            did = one_by_one(hand, day.seen, pay, new, False)
        else:
            starts = old[:-STRETCH][day.series[old[:-STRETCH]] == day.series[old[STRETCH:]]]
            for start in rng.choice(starts, budget // STRETCH):
                first = np.searchsorted(old, start)
                in_order(hand, day.seen, pay, old[first:first + STRETCH], True)
            did = np.concatenate([in_order(hand, day.seen, pay, new[day.series[new] == s], False)
                                  for s in np.unique(day.series)])
            new = np.concatenate([new[day.series[new] == s] for s in np.unique(day.series)])
    return float(day.bills[new, did].mean()), float(day.bills[new, fixed].mean())


def do_trucks(who: str, seed: int, budget: int) -> Tuple[float, float]:
    """``seed`` is also the fold that is checked on."""
    x, _, bills, label = trucks.trucks("validation")
    order, fold = np.random.default_rng(0).permutation(len(x)), np.empty(len(x), int)
    for c in range(5):
        mine = order[label[order] == c]
        fold[mine] = np.arange(len(mine)) % 5
    old, new = np.flatnonzero(fold != seed), np.flatnonzero(fold == seed)
    x = (x - x[old].mean(0)) / (x[old].std(0) + 1e-6)
    link = np.abs(x[old].T @ (label[old] > 0)) / len(old)
    chosen: list = []
    for j in np.argsort(-link):  # the most telling readings that don't repeat each other
        if all(abs(np.corrcoef(x[old, j], x[old, i])[0, 1]) < 0.9 for i in chosen):
            chosen.append(j)
        if len(chosen) == READ:
            break
    x, pay = np.clip(x[:, chosen], -4, 4), -bills / 30.0
    rng = np.random.default_rng(seed)
    rows = np.concatenate([rng.permutation(old) for _ in range(budget // len(old) + 1)])[:budget]
    if who == "trees":
        from sklearn.linear_model import LogisticRegression
        chance = LogisticRegression(C=0.01, max_iter=500).fit(x[old], label[old])
        did = (chance.predict_proba(x[new]) @ trucks.BILL).argmin(1)
    else:
        hand = hired(who, READ, 5, seed, budget)
        one_by_one(hand, x, pay, rows, True)
        did = one_by_one(hand, x, pay, new, False)
    return float(bills[new, did].sum()), float(bills[new, bills[old].mean(0).argmin()].sum())


def usual_bill() -> Callable[[np.ndarray], np.ndarray]:
    """What the rule tends to cost at each load, from the site's own past bills."""
    m, at, cost = Machines(loads(40, 300), 300), [], []
    for _ in range(LENGTH // HOLD):
        cost.append(held(m, np.zeros(3)))
        at.append(m.now)
    fit = np.polyfit(np.concatenate(at) / 100, np.log(np.concatenate(cost)), 3)
    return lambda p: np.exp(np.polyval(fit, p / 100))


def do_machine(who: str, seed: int, budget: int) -> Tuple[float, float]:
    """Only real bills, from one machine that never goes back in time."""
    usual, check, turns = usual_bill(), loads(32, 101), LENGTH // HOLD
    rule = nudges.run(lambda m, s, t: np.zeros(len(s), int), check, 1).mean()
    if who in ("trees", "lines"):
        return float(logged(usual, check, seed, budget, who).mean()), float(rule)
    hand = hired(who, 6 + 9, len(NUDGES), seed, budget)
    for k in range(budget // turns):
        stretch(hand, loads(1, 10_000 * (seed + 1) + k), k, usual, True)
    costs = [stretch(hand, check[[i]], 1000 + i, usual, False) for i in range(len(check))]
    return float(np.mean(costs)), float(rule)


def stretch(hand: Learner, load: np.ndarray, seed: int, usual: Optional[Callable],
            learn: bool) -> float:
    m = Machines(load, seed)
    eyes, total, reward = Eyes(m), 0.0, 0.0
    for _ in range(LENGTH // HOLD):
        did = hand.act(eyes.look(m)[0], reward, learn)
        cost = held(m, NUDGES[[did]])[0]
        reward = (usual(m.now)[0] - cost) / 100.0 if learn else 0.0
        total += cost
    hand.end(eyes.look(m)[0], reward, False, learn)
    return total / LENGTH


def logged(usual: Callable, check: np.ndarray, seed: int, budget: int, who: str) -> np.ndarray:
    """No brain: what followed each nudge in a log of random ones, over the next few decisions."""
    from sklearn.ensemble import HistGradientBoostingRegressor as Trees
    turns, xs, dids = LENGTH // HOLD, [], []
    n, rng = budget // turns, np.random.default_rng(seed)
    m = Machines(loads(n, 500 + seed), seed)
    eyes, saved = Eyes(m), np.empty((turns, n))
    for t in range(turns):
        xs.append(eyes.look(m))
        dids.append(np.where(rng.random(n) < 0.3, 0, rng.integers(0, len(NUDGES), n)))
        cost = held(m, NUDGES[dids[-1]])
        saved[t] = usual(m.now) - cost
    after, best = np.zeros(n), np.empty_like(saved)
    for t in range(turns - 1, -1, -1):
        after = best[t] = saved[t] + 0.7 * after
    seen, did = np.concatenate(xs), np.concatenate(dids)
    if who == "lines":
        return nudges.run(_lines(seen, did, best.ravel()), check, 1)
    model = Trees(max_iter=200, learning_rate=0.06).fit(
        np.column_stack([seen, np.eye(len(NUDGES))[did]]), best.ravel())

    def choose(m: Machines, seen: np.ndarray, t: int) -> np.ndarray:
        return np.column_stack([model.predict(np.column_stack(
            [seen, np.tile(row, (len(seen), 1))])) for row in np.eye(len(NUDGES))]).argmax(1)

    return nudges.run(choose, check, 1)


def _lines(seen: np.ndarray, did: np.ndarray, paid: np.ndarray, ridge: float = 10.0) -> Callable:
    """No brain and little data: for each nudge, a straight line in the readings."""
    mean, spread = seen.mean(0), seen.std(0) + 1e-6
    wide = lambda x: np.column_stack([np.ones(len(x)), (x - mean) / spread])
    x = wide(seen)
    fits = np.column_stack([np.linalg.solve(
        x[did == k].T @ x[did == k] + ridge * np.eye(x.shape[1]), x[did == k].T @ paid[did == k])
        for k in range(len(NUDGES))])
    return lambda m, now, t: (wide(now) @ fits).argmax(1)


if __name__ == "__main__":
    job, who, seed, budget = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    began = time.time()
    if job.startswith("food"):
        cost, usual = do_food(job.split("-")[1], who, seed, budget)
    else:
        cost, usual = {"trucks": do_trucks, "machine": do_machine}[job](who, seed, budget)
    print(json.dumps({"job": job, "who": who, "seed": seed, "budget": budget, "cost": cost,
                      "usual": usual, "seconds": round(time.time() - began)}))
