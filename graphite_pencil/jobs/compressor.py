"""Compressor faults: notice an air leak early, without crying wolf.

Fifteen sensors on a metro train's air compressor, February to August 2020 (MetroPT-3, UCI
data set 791), averaged over five minutes. The operator's reports name four air leaks, all
after the first two and a half months. Nothing is labelled for the brain: it only learns
what usually comes next, and what surprises it is suspicious."""
from __future__ import annotations

from datetime import datetime
from typing import Dict, NamedTuple, Tuple

import numpy as np

from graphite_pencil.jobs.data import load
from graphite_pencil.pencil import Hand

STEP = 5  # minutes in a row
HOUR, DAY = 60 // STEP, 1440 // STEP
WARM = 14 * DAY  # rows to get used to the machine; no alarm counts before
SETTLED = 60 * DAY  # alarm levels are set on the rows from ``WARM`` to here
NOTICE = 24 * 60  # minutes before a report at which an alarm is early and not false
AFTER = 24 * 60  # minutes after a leak in which repairs explain an alarm
LEAKS = (("2020-04-18 00:00", "2020-04-18 23:59"), ("2020-05-29 23:30", "2020-05-30 06:00"),
         ("2020-06-05 10:00", "2020-06-07 14:30"), ("2020-07-15 14:30", "2020-07-15 19:00"))


class Readings(NamedTuple):
    x: np.ndarray  # one row for each five minutes the machine was watched
    minute: np.ndarray  # since the start of 2020
    fresh: np.ndarray  # whether a row follows a gap


def _minute(stamp: str) -> int:
    return int((datetime.fromisoformat(stamp) - datetime(2020, 1, 1)).total_seconds() // 60)


SPANS: Tuple[Tuple[int, int], ...] = tuple((_minute(a), _minute(b)) for a, b in LEAKS)


def readings() -> Readings:
    held = load("compressor.npz", "get_sensors.py")
    good = np.isfinite(held["x"]).all(axis=1)
    x, minute = held["x"][good].astype(np.float64), held["minute"][good]
    return Readings(x, minute, np.diff(minute, prepend=minute[0] - 2 * STEP) > STEP)


def smooth(score: np.ndarray, rows: int = HOUR) -> np.ndarray:
    """Mean of the last ``rows`` scores: one odd reading is no leak."""
    total = np.cumsum(np.concatenate([np.zeros(rows), score]))
    return (total[rows:] - total[:-rows]) / np.minimum(np.arange(1, len(score) + 1), rows)


def level(score: np.ndarray, slack: float) -> float:
    """The alarm level: ``slack`` times the highest score of the quiet weeks. No leak and
    no later row is used to set it."""
    return slack * float(score[WARM:SETTLED].max())


def judge(score: np.ndarray, alarm: float, minute: np.ndarray,
          spans: Tuple[Tuple[int, int], ...] = SPANS) -> Dict[str, object]:
    """Leaks caught, how long each took to catch, and days with a false alarm per month."""
    rang = (score > alarm) & (np.arange(len(score)) >= SETTLED)
    excused, delays = np.zeros(len(score), bool), []
    for start, stop in spans:
        excused |= (minute >= start - NOTICE) & (minute <= stop + AFTER)
        hits = minute[rang & (minute >= start - NOTICE) & (minute <= stop)]
        delays.append(int(hits[0] - start) if len(hits) else None)
    false_days = len(np.unique(minute[rang & ~excused] // 1440))
    months = (np.arange(len(score)) >= SETTLED).sum() / DAY / 30.0
    return {"caught": sum(d is not None for d in delays), "delays": delays,
            "false_days_a_month": round(float(false_days / months), 2)}


def surprise(body, held: Readings, after: str = "learn") -> np.ndarray:
    """How far each row was from what ``body`` expected, in units of each sensor's usual
    spread in the quiet weeks. It learns through those weeks, and ``after`` them it may go
    on to "learn", stop ("fixed"), or learn only while nothing looks wrong ("calm")."""
    if after not in ("learn", "fixed", "calm"):
        raise ValueError(f"after must be learn, fixed or calm, not {after!r}")
    spread = held.x[WARM:SETTLED].std(axis=0) + 0.05
    score, alarm = np.zeros(len(held.x)), np.inf
    for i, (row, fresh) in enumerate(zip(held.x, held.fresh)):
        if fresh:
            body.rest()
        else:
            score[i] = np.minimum(np.abs(row - body.next()) / spread, 10.0).mean()
        if i == SETTLED:
            alarm = level(smooth(score[:SETTLED]), 1.0)
        calm = score[max(0, i - HOUR + 1):i + 1].mean() < alarm
        body.learn(row, learn=i < SETTLED or after == "learn" or (after == "calm" and calm))
    return score


class Watcher:
    """A pencil's hand as ``surprise`` wants it."""

    def __init__(self, hand: Hand) -> None:
        self.hand = hand

    def rest(self) -> None:
        self.hand.end(learn=False)

    def next(self) -> np.ndarray:
        return self.hand.expect()

    def learn(self, row: np.ndarray, learn: bool) -> None:
        self.hand.act(row, learn=learn)
