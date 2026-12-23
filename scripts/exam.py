"""Examine a saved pencil and add the results to reports/exams.jsonl.

    python scripts/exam.py dev weights/dev-900.npz

The final split is opened once per brain: a second try is refused."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from graphite_pencil import Pencil
from graphite_pencil.bench.book import Book
from graphite_pencil.bench.exam import Crew, lifetime, sit
from graphite_pencil.bench.plan import SPLITS, split


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__)
    ask.add_argument("split", choices=SPLITS)
    ask.add_argument("file", type=Path)
    a = ask.parse_args()
    jobs = Pencil.load(a.file).jobs
    who = "pencil" if set(jobs) == set(split(a.split).test) else f"pencil, {' and '.join(jobs)} only"
    book = Book(a.split, who,
                hashlib.sha256(a.file.read_bytes()).hexdigest()[:12])

    def wake() -> Crew:
        return Pencil.load(a.file).job

    sit(a.split, jobs, wake, book.keep)
    if len(jobs) > 1:
        lifetime(a.split, jobs, wake, book.keep)


if __name__ == "__main__":
    main()
