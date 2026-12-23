"""How much of the room can nudges to the rule reach at all?

    python scripts/next_jobs/nudge_room.py"""
from __future__ import annotations

from typing import Tuple

import numpy as np

from graphite_pencil.jobs.machine import Machines, loads
from graphite_pencil.jobs.nudges import NUDGES, run, savings


def lessons(n: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Readings, and what every nudge would have saved, along stretches of random nudges."""
    rng, xs, ys = np.random.default_rng(seed), [], []

    def choose(m: Machines, seen: np.ndarray, t: int) -> np.ndarray:
        xs.append(seen)
        ys.append(savings(m, seed + t))
        return np.where(rng.random(n) < 0.5, 0, rng.integers(0, len(NUDGES), n))

    run(choose, loads(n, seed), seed)
    return np.concatenate(xs), np.concatenate(ys)


if __name__ == "__main__":
    from sklearn.ensemble import HistGradientBoostingRegressor as Trees
    check = loads(32, 101)
    x, y = lessons(300, 200)
    models = [Trees(max_iter=120, learning_rate=0.08).fit(x, y[:, k]) for k in range(1, len(NUDGES))]

    def trees(m: Machines, seen: np.ndarray, t: int) -> np.ndarray:
        return np.column_stack([np.zeros(len(seen))] + [f.predict(seen) for f in models]).argmax(1)

    ways = {"the rule": lambda m, s, t: np.zeros(len(s), int),
            f"no-brain: trees on savings, {len(x):,}": trees,
            "sees the hidden state": lambda m, s, t: savings(m, 9 * t).argmax(1)}
    print("nudge savings, mean of the best", y.max(1).mean().round(1), "best nudge",
          np.bincount(y.argmax(1), minlength=8))
    for name, way in ways.items():
        cost = np.concatenate([run(way, check, seed) for seed in (1, 2)])
        print(f"{name:40s} {cost.mean():7.1f}", flush=True)
