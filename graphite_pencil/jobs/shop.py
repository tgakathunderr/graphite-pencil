"""Restocking: whether to order today, and how many days of sales to cover, when it
comes in four days.

The shop and its accounts are the public ``gym-invmgmt`` package's, with one shop and one
item (``shop.yaml``). A customer who finds the shelf empty leaves. Demand is random around
a level that follows a yearly season, or jumps.

    pip install graphite-pencil[shop]"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict

import numpy as np

from graphite_pencil.bib3.easy import Muscles, Nerves
from graphite_pencil.jobs.base import Job, Step

LOT = 20.0  # units in a case
COST = 1.0  # what the shop pays for a unit, as in shop.yaml
COVER = (0.0, 6.0, 8.0, 10.0, 12.0, 14.0)  # days of recent sales to order up to; 0: no order
WAIT = 4  # days
ROOM = 400.0  # units the storeroom takes, counting what is on the way
YEAR = 365.0
USUAL = 20.0  # customers a day
PROFIT = 10.0  # money a usual day makes; reward is how much better the day was
POSITION = 6  # where stock in hand and on the way sits among the readings
MEMORY = 14.0  # days the running average of demand looks back


class Shop(Job):
    """``days`` of trade. ``swing`` is the season's size, and demand is multiplied by
    ``jump`` from day ``when`` on."""

    name = "shop"
    nerves = Nerves(size=11)
    muscles = Muscles(size=len(COVER))

    def __init__(self, days: int, seed: int, swing: float = 0.4, jump: float = 1.0,
                 when: int = 0) -> None:
        if days < 1:
            raise ValueError("a shop needs at least one day")
        day = np.arange(days)
        level = USUAL * (1.0 + swing * np.sin(2.0 * math.pi * day / YEAR))
        self.level = np.where(day >= when, level * jump, level)
        self.days, self.seed = days, seed

    def start(self) -> np.ndarray:
        from gym_invmgmt import CoreEnv  # a heavy import, needed by this job alone
        self.shop = CoreEnv(scenario="custom", config_path=str(Path(__file__).with_name("shop.yaml")),
                            num_periods=self.days, backlog=False,
                            demand_config={"type": "stationary", "external_series": self.level})
        self.shop.reset(seed=self.seed)
        self.lately, self.orders = USUAL, 0
        return self._seen()

    def step(self, setting: int) -> Step:
        setting = int(setting)
        if not 0 <= setting < len(COVER):
            raise ValueError(f"there is no order setting {setting}")
        held = self._seen()[POSITION]
        short = min(COVER[setting] * self.lately, ROOM) - held
        lots = max(round(short / LOT), 0) if held + LOT <= ROOM else 0
        _, profit, _, over, _ = self.shop.step(np.array([lots * LOT]))
        sold = self.shop.D[self.shop.period - 1, 0] - self.shop.U[self.shop.period - 1, 0]
        self.lately += (sold - self.lately) / MEMORY
        self.orders += lots > 0
        # As in any shop's books, goods are charged when they sell, not when they are ordered.
        # Over time it is the same money, and the day's reward speaks of the day's trade.
        booked = profit + (lots * LOT - sold) * COST
        return Step(self._seen(), booked / PROFIT - 1.0, False, over)

    def _seen(self) -> np.ndarray:
        today, shop = self.shop.period, self.shop
        shelf = shop.X[today, shop.network.node_map[1]]
        coming = [shop.R[t, 0] if t >= 0 else 0.0 for t in range(today - WAIT, today)]
        sold = shop.D[today - 1, 0] - shop.U[today - 1, 0] if today else USUAL
        turn = 2.0 * math.pi * today / YEAR
        return np.array([sold, self.lately, *coming, shelf + sum(coming), shelf,
                         (shelf + sum(coming)) / self.lately, math.sin(turn), math.cos(turn)],
                        dtype=np.float64)

    def report(self) -> Dict[str, float]:
        days = self.shop.period
        wanted, lost = self.shop.D[:days].sum(), self.shop.U[:days].sum()
        return {"bill": -float(self.shop.P[:days].sum()) / days,
                "served": 1.0 - float(lost / max(wanted, 1.0)),
                "orders_per_day": self.orders / days,
                "stock": float(self.shop.X[:days, self.shop.network.node_map[1]].mean())}
