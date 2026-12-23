"""After a lifetime of changes, is the shop forgotten, or only its frozen best guess?

    python scripts/after_lifetime.py weights/final-0.npz

Written after the final exam, to explain the collapse it showed in one brain of three. The
answers are in reports/after_lifetime.txt."""
from __future__ import annotations

import argparse
from pathlib import Path

from graphite_pencil import Pencil
from graphite_pencil.bench.exam import score
from graphite_pencil.bench.plan import SPLITS, changes, split
from graphite_pencil.bench.run import work


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__)
    ask.add_argument("file", type=Path)
    ask.add_argument("--split", choices=SPLITS, default="final")
    a = ask.parse_args()
    tests, pencil = split(a.split).test, Pencil.load(a.file)
    for change in changes(a.split).values():
        work(change.live(), pencil.job(change.job), True)
    for make in tests["nose"]:
        work(make(), pencil.job("nose"), True)

    def say(job: str, how: str, stretches, learn: bool) -> None:
        found = score(pencil.job(job), stretches, learn)
        print(a.file.stem, job, how, found["bill"], found.get("served", ""), flush=True)

    say("pumps", "frozen", tests["pumps"], False)
    say("shop", "frozen", tests["shop"], False)
    for stretch in tests["shop"]:
        say("shop", "on the job", [stretch], True)
    say("shop", "frozen again", tests["shop"], False)


if __name__ == "__main__":
    main()
