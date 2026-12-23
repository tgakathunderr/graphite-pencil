"""Give a trained pencil a fourth job, watching an air compressor for leaks, and see what
that does to the jobs it had.

    python scripts/watch.py dev weights/dev-v2-900.npz weights/dev-v2-900-four.npz

It learns the machine's quiet weeks, then stops learning, and is scored on how surprised it
is. The smoothing and the alarm levels were set with all four leaks in view, for the brain
and for the simple rule alike, so this shows that it can do the job, not how often it will."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from graphite_pencil import Pencil
from graphite_pencil.bench.book import Book
from graphite_pencil.bench.exam import score
from graphite_pencil.bench.plan import SPLITS, split
from graphite_pencil.jobs.compressor import (SETTLED, WARM, Watcher, judge, level, readings, smooth,
                                             surprise)

ROWS = 24  # two hours of five-minute rows
SLACK = {"pencil": 2.0, "distance from usual": 1.04}  # alarm over the quiet weeks' worst


def distance(x: np.ndarray) -> np.ndarray:
    """The simple rival: how far each sensor is from its mean in the quiet weeks."""
    quiet = x[WARM:SETTLED]
    return np.minimum(np.abs(x - quiet.mean(axis=0)) / (quiet.std(axis=0) + 0.05), 10.0).mean(axis=1)


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__)
    ask.add_argument("split", choices=SPLITS)
    ask.add_argument("file", type=Path)
    ask.add_argument("out", type=Path)
    a = ask.parse_args()
    held, pencil = readings(), Pencil.load(a.file)
    old = pencil.jobs
    book = Book(a.split, "pencil, four jobs", hashlib.sha256(a.file.read_bytes()).hexdigest()[:12])
    hand = pencil.job("compressor", readings=held.x.shape[1], settings=1)
    scores = {"pencil": surprise(Watcher(hand), held, "fixed"), "distance from usual": distance(held.x)}
    for who, found in scores.items():
        even = smooth(found, ROWS)
        book.keep("compressor", "leaks", who, judge(even, level(even, SLACK[who]), held.minute))
    pencil.save(a.out)
    for job in old:
        book.keep(job, "after a fourth job", "frozen",
                  score(pencil.job(job), split(a.split).test[job], False))


if __name__ == "__main__":
    main()
