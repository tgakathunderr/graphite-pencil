"""Teach a pencil a job of your own: keep a room at 21 degrees with a three-speed heater.

    python examples/new_job.py

The brain is never told what the numbers mean. It gets two readings, picks one of three
settings, and hears one number back: how good the last ten minutes were."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from graphite_pencil import Pencil

WANTED, DECISIONS, SEED = 21.0, 4_000, 0
HEAT = (0.0, 1.0, 2.0)  # degrees each setting adds in ten minutes


def main() -> None:
    rng, pencil = np.random.default_rng(SEED), Pencil(seed=SEED)
    heater = pencil.job("heater", readings=2, settings=len(HEAT))
    room, outside, reward, misses = 15.0, 5.0, 0.0, []
    for _ in range(DECISIONS):
        setting = heater.act([room, outside], reward)
        outside += rng.normal(0.0, 0.3) + (5.0 - outside) * 0.05
        room += HEAT[setting] + (outside - room) * 0.06
        misses.append(abs(room - WANTED))
        reward = 1.0 - misses[-1] / 3.0
    first, last = np.mean(misses[:200]), np.mean(misses[-200:])
    print(f"off by {first:.1f} degrees at first, {last:.1f} at the end")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "house.npz"
        pencil.save(path)
        print("after a restart it still knows:", ", ".join(Pencil.load(path).jobs))


if __name__ == "__main__":
    main()
