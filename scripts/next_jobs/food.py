"""Ordering fresh bread: real sales of 3 products in 35 bakeries over 1,215 days (Buttler et
al. 2022). Each day the shop orders its usual amount times one of eight factors. An item too
few costs 3, an item left over costs 1; bills are per 100 items usually sold.

Practice is 23 shops: learn on the days up to April 2018, check on the year after. The other
12 shops stay shut.

    python scripts/next_jobs/food.py"""
from __future__ import annotations

from typing import Dict, NamedTuple

import numpy as np
import pandas as pd

from graphite_pencil.jobs.data import cache_dir

FACTORS = np.array([0.0, 0.7, 0.9, 1.05, 1.2, 1.4, 1.7, 2.2])
SHORT, LEFT = 3.0, 1.0
SPLIT, SHUT = "2018-05-01", 12


class Days(NamedTuple):
    seen: np.ndarray  # readings on the morning of the day
    bills: np.ndarray  # what each factor would have cost
    promo: np.ndarray
    holiday: np.ndarray
    ratio: np.ndarray  # sold over usual
    late: np.ndarray
    series: np.ndarray


def table() -> pd.DataFrame:
    room = cache_dir() / "next-jobs" / "food"
    rows = pd.read_csv(room / "bakery_data.csv")
    rows["sold"] = pd.read_csv(room / "bakery_target.csv")["demand"].to_numpy()
    return rows.sort_values(["store", "product", "date"], ignore_index=True)


def shops(final: bool) -> np.ndarray:
    every = np.unique(table()["store"])
    shut = np.random.default_rng(2018).permutation(every)[:SHUT]
    return np.sort(shut) if final else np.setdiff1d(every, shut)


def days(final: bool = False) -> Days:
    rows = table()
    rows = rows[rows["store"].isin(shops(final))].reset_index(drop=True)
    sold = rows.groupby(["store", "product"])["sold"]
    lag = {k: sold.shift(k) for k in (1, 2, 7, 14, 21, 28)}
    week = sum(lag[k] for k in (7, 14, 21, 28)) / 4
    month = sold.transform(lambda s: s.shift(1).rolling(28).mean())
    spread = sold.transform(lambda s: s.shift(1).rolling(28).std())
    year = sold.transform(lambda s: s.shift(1).rolling(182, min_periods=28).mean())
    usual, size = np.maximum(week, 0.1 * month).clip(lower=1.0), month.clip(lower=1.0)
    dated = pd.to_datetime(rows["date"])
    turn = 2 * np.pi * dated.dt.dayofyear / 365.25
    names = ["is_schoolholiday", "is_holiday", "is_holiday_next2days", "promotion_currentweek",
             "promotion_lastweek"]
    seen = np.column_stack(
        [lag[1] / size, lag[2] / size, lag[7] / usual, lag[14] / usual, week / size,
         month / year.clip(lower=1.0), spread / size, np.log1p(size) / 5,
         rows["temperature"] / 20, rows["rain"].clip(upper=20) / 10, np.sin(turn), np.cos(turn)]
        + [rows[name] for name in names]
        + [dated.dt.dayofweek == d for d in range(7)]
        + [rows["product"] == p for p in np.unique(rows["product"])]).astype(float)
    known = np.isfinite(seen).all(1) & np.isfinite(usual)
    order = usual.to_numpy()[:, None] * FACTORS
    miss = rows["sold"].to_numpy()[:, None] - order
    bills = 100 * np.where(miss > 0, SHORT * miss, -LEFT * miss) / size.to_numpy()[:, None]
    late = (rows["date"] >= SPLIT).to_numpy()
    series = rows.groupby(["store", "product"]).ngroup().to_numpy()
    return Days(*(part[known] for part in (
        seen, bills, rows["promotion_currentweek"].to_numpy() > 0,
        (rows["is_holiday"] + rows["is_holiday_next2days"]).to_numpy() > 0,
        (rows["sold"] / usual).to_numpy(), late, series)))


def paid(day: Days, choice: np.ndarray, rows: np.ndarray) -> np.ndarray:
    return day.bills[rows, choice]


def gate() -> Dict[str, np.ndarray]:
    from sklearn.ensemble import HistGradientBoostingRegressor as Trees
    day = days()
    old, new = np.flatnonzero(~day.late), np.flatnonzero(day.late)
    fixed = int(day.bills[old].mean(0).argmin())
    case = np.where(day.promo, 1, np.where(day.holiday, 2, 0))
    best = np.array([day.bills[old][case[old] == k].mean(0).argmin() for k in range(3)])
    square = lambda x: np.column_stack([np.ones(len(x)), x])
    flat = np.linalg.lstsq(square(day.seen[old]), day.bills[old], rcond=None)[0]
    bought = Trees(loss="quantile", quantile=SHORT / (SHORT + LEFT), max_iter=300,
                   learning_rate=0.06).fit(day.seen[old], day.ratio[old]).predict(day.seen[new])
    near = np.abs(bought[:, None] - FACTORS).argmin(1)
    costs = np.column_stack([Trees(max_iter=150).fit(day.seen[old], day.bills[old, k]).predict(
        day.seen[new]) for k in range(len(FACTORS))])
    print("fixed", FACTORS[fixed], "| plain, promotion, holiday", FACTORS[best], flush=True)
    return {"fixed": paid(day, np.full(len(new), fixed), new),
            "simple rule": paid(day, best[case[new]], new),
            "no-brain: straight lines": paid(day, (square(day.seen[new]) @ flat).argmin(1), new),
            "no-brain: trees, amount": paid(day, near, new),
            "no-brain: trees, cost of each": paid(day, costs.argmin(1), new),
            "perfect (knows the sales)": day.bills[new].min(1)}


if __name__ == "__main__":
    for who, cost in gate().items():
        print(f"{who:34s} {cost.mean():7.2f}")
