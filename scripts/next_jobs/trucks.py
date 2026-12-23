"""When to service a truck: 5,046 real Scania trucks, each seen at one moment of its life, and
five answers from "leave it" to "bring it in now", billed by Scania's own cost table.

Five-fold checks inside the validation trucks; the 5,045 test trucks stay shut.

    python scripts/next_jobs/trucks.py"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from graphite_pencil.jobs.data import cache_dir

BILL = np.array([[0, 7, 8, 9, 10], [200, 0, 7, 8, 9], [300, 200, 0, 7, 8],
                 [400, 300, 200, 0, 7], [500, 400, 300, 200, 0]], float)


def trucks(part: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Readings, hours run, and what each answer would have cost."""
    with np.load(cache_dir() / "next-jobs" / f"trucks_{part}.npz") as file:
        kept = {name: file[name] for name in file.files}
    hours = kept["last"][:, 0]
    per = lambda x: np.log1p(np.maximum(np.nan_to_num(x), 0))
    make = np.column_stack([kept["make"] == c for c in range(kept["make"].max() + 1)])
    x = np.column_stack([per(kept["last"]), per(kept["rate"][:, 1:]), per(kept["lately"][:, 1:]),
                         np.log1p(kept["count"]), kept["make"] / 5.0]).astype(float)
    return x, hours, BILL[kept["label"]], kept["label"]


def gate(seed: int = 0) -> Dict[str, np.ndarray]:
    from sklearn.ensemble import HistGradientBoostingClassifier as Trees
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    x, hours, bills, label = trucks("validation")
    order = np.random.default_rng(seed).permutation(len(x))
    fold = np.empty(len(x), int)
    for c in range(5):  # as many failing trucks in every fold
        mine = order[label[order] == c]
        fold[mine] = np.arange(len(mine)) % 5
    out = {name: np.zeros(len(x)) for name in (
        "fixed", "simple rule: age", "simple rule: best counter", "no-brain: straight lines",
        "no-brain: trees")}
    for k in range(5):
        old, new = fold != k, fold == k
        out["fixed"][new] = bills[new, bills[old].mean(0).argmin()]
        out["simple rule: age"][new] = split(hours[:, None], bills, old, new)
        out["simple rule: best counter"][new] = split(x, bills, old, new)
        plain = make_pipeline(StandardScaler(), LogisticRegression(C=0.002, max_iter=300))
        trees = Trees(max_iter=60, learning_rate=0.05, max_leaf_nodes=6, l2_regularization=5.0)
        for name, model in (("straight lines", plain), ("trees", trees)):
            chance = model.fit(x[old], label[old]).predict_proba(x[new])
            out[f"no-brain: {name}"][new] = bills[new, (chance @ BILL).argmin(1)]
    return {**out, "perfect": bills.min(1)}


def split(x: np.ndarray, bills: np.ndarray, old: np.ndarray, new: np.ndarray) -> np.ndarray:
    """The best single cut on a single reading, and the best answer on either side of it."""
    best = (np.inf, 0, 0.0, 0, 0)
    for j in range(x.shape[1]):
        for cut in np.unique(np.quantile(x[old, j], np.linspace(0.05, 0.95, 19))):
            high = x[old, j] > cut
            low_bill, high_bill = bills[old][~high].sum(0), bills[old][high].sum(0)
            total = low_bill.min() + high_bill.min()
            if total < best[0]:
                best = (total, j, cut, low_bill.argmin(), high_bill.argmin())
    _, j, cut, low, high = best
    return bills[new, np.where(x[new, j] > cut, high, low)]


if __name__ == "__main__":
    for who, cost in gate().items():
        print(f"{who:34s} {cost.sum():8.0f}")
