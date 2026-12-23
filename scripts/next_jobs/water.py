"""Dosing a water works: turbidity after settling, for 36 kinds of river water at every
coagulant dose tried (NAIADES, made with the Stimela simulator). Pick the dose that costs
least: the coagulant itself, plus a charge for each NTU over the target.

    python scripts/next_jobs/water.py"""
from __future__ import annotations

import re
import zipfile
from typing import Dict

import numpy as np

from graphite_pencil.jobs.data import cache_dir

TARGET, OVER = 1.0, 1.0  # NTU wanted after settling; charge per NTU over it


def sheet() -> np.ndarray:
    """Water (turbidity, pH, conductivity), dose, and turbidity after settling."""
    path = next((cache_dir() / "next-jobs" / "water" / "open").rglob("CoagulationOptimization.xlsx"))
    text = zipfile.ZipFile(path).read("xl/worksheets/sheet1.xml").decode()
    rows = re.findall(r"<row .*?</row>", text, re.S)[1:]
    return np.array([[float(v) for v in re.findall(r"<v>(.*?)</v>", row)][:5] for row in rows])


def gate() -> Dict[str, np.ndarray]:
    rows = sheet()
    waters, which = np.unique(rows[:, :3], axis=0, return_inverse=True)
    doses = np.unique(rows[:, 3])
    grid = np.full((len(waters), len(doses)), np.nan)
    grid[which.ravel(), np.searchsorted(doses, rows[:, 3])] = rows[:, 4]
    full = np.isfinite(grid).all(0)
    grid, doses = grid[:, full], doses[full]
    print(len(waters), "waters", len(doses), "doses", doses.min(), "to", doses.max())
    bills = doses / doses.max() + OVER * np.maximum(0, grid - TARGET)
    rng = np.random.default_rng(0)
    fold = rng.permutation(len(waters)) % 5
    out = {name: np.zeros(len(waters)) for name in (
        "fixed", "simple rule", "no-brain: nearest waters", "perfect")}
    x = np.column_stack([np.log(waters[:, 0]), waters[:, 1], waters[:, 2] / 50])
    x = (x - x.mean(0)) / x.std(0)
    for k in range(5):
        old, new = fold != k, fold == k
        out["fixed"][new] = bills[new, bills[old].mean(0).argmin()]
        cuts = np.quantile(waters[old, 0], [0.33, 0.67])
        case = np.digitize(waters[:, 0], cuts)
        best = np.array([bills[old & (case == c)].mean(0).argmin() for c in range(3)])
        out["simple rule"][new] = bills[new, best[case[new]]]
        far = ((x[new, None] - x[None, old]) ** 2).sum(-1)
        pull = np.exp(-far / (2 * 0.4 ** 2)) + 1e-12
        guess = (pull / pull.sum(1, keepdims=True)) @ bills[old]
        out["no-brain: nearest waters"][new] = bills[new, guess.argmin(1)]
    return {**out, "perfect": bills.min(1)}


if __name__ == "__main__":
    for who, cost in gate().items():
        print(f"{who:34s} {cost.mean():7.3f}")
