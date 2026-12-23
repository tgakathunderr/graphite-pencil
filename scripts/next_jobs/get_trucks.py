"""Boil Scania's readouts (one part, "validation" or "test") down to one row a truck: its last
readout, how fast each counter grew lately and over its life, and its make.

    python scripts/next_jobs/get_trucks.py test"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from graphite_pencil.jobs.data import cache_dir

ROOM = cache_dir() / "next-jobs"
LATELY = 5  # readouts


def boiled(part: str) -> None:
    kept = [rows.astype("float32") for rows in pd.read_csv(
        ROOM / "trucks" / f"{part}_operational_readouts.csv", chunksize=50_000)]
    rows = pd.concat(kept).sort_values(["vehicle_id", "time_step"])
    names = [name for name in rows.columns if name != "vehicle_id"]
    trucks, starts = np.unique(rows["vehicle_id"].to_numpy(), return_index=True)
    values = rows[names].to_numpy()
    ends = np.append(starts[1:], len(rows)) - 1
    before = np.maximum(ends - LATELY, starts)
    last, first, lately = values[ends], values[starts], values[before]
    hours = names.index("time_step")
    life = np.maximum(last[:, [hours]] - first[:, [hours]], 1e-3)
    late = np.maximum(last[:, [hours]] - lately[:, [hours]], 1e-3)
    label = pd.read_csv(ROOM / "trucks" / f"{part}_labels.csv").set_index("vehicle_id")
    make = pd.read_csv(ROOM / "trucks" / f"{part}_specifications.csv").set_index("vehicle_id")
    order = trucks.astype(int)
    makes = make.loc[order].apply(lambda col: col.str[3:].astype(int)).to_numpy()
    np.savez_compressed(ROOM / f"trucks_{part}.npz", names=np.array(names), last=last,
                        rate=(last - first) / life, lately=(last - lately) / late,
                        count=ends - starts + 1, make=makes,
                        label=label.loc[order, "class_label"].to_numpy())
    print(part, last.shape, np.bincount(label["class_label"]), "missing", np.isnan(last).mean())


if __name__ == "__main__":
    boiled(sys.argv[1])
