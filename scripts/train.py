"""Train one pencil on the jobs and save it.

    python scripts/train.py dev --seed 900 --out weights/dev-900.npz
    python scripts/train.py dev --seed 900 --jobs pumps --out weights/pumps-900.npz"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from graphite_pencil import Pencil
from graphite_pencil.bench.crew import together
from graphite_pencil.bench.plan import posts


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__)
    ask.add_argument("split", choices=("dev", "final"))
    ask.add_argument("--jobs", nargs="+", default=["pumps", "shop", "nose"])
    ask.add_argument("--seed", type=int, required=True)
    ask.add_argument("--out", type=Path, required=True)
    a = ask.parse_args()
    begun, pencil = time.time(), Pencil(seed=a.seed * 100)

    def tell(name: str, bill: float) -> None:
        print(f"{time.time() - begun:6.0f} s  {name}: {bill:.2f}", flush=True)

    bills = together(posts(a.split, a.jobs), pencil, tell)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    pencil.save(a.out)
    note = {"split": a.split, "seed": a.seed, "jobs": a.jobs, "bills": bills,
            "seconds": round(time.time() - begun)}
    a.out.with_suffix(".json").write_text(json.dumps(note, indent=1), encoding="utf-8")
    print(f"saved {a.out} ({a.out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
