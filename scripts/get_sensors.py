"""Fetch the two public sensor logs and keep each as one small file.

Gas Sensor Array Drift (Vergara et al. 2012, UCI 224): 13,910 sniffs of six gases by sixteen
sensors over three years. MetroPT-3 (Davari et al. 2021, UCI 791, CC BY 4.0): fifteen
sensors on a metro train's air compressor, February to August 2020.

    python scripts/get_sensors.py                     # downloads both
    python scripts/get_sensors.py gas.zip metro.zip   # or reads files you already have
"""
from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from typing import Optional

import numpy as np
import pandas as pd

from graphite_pencil.jobs.data import cache_dir

SITE = "https://archive.ics.uci.edu/static/public"
GAS, METRO = f"{SITE}/224/gas+sensor+array+drift+dataset.zip", f"{SITE}/791/metropt+3+dataset.zip"
BATCHES, FEATURES = 10, 128
MINUTES = 5  # of compressor readings averaged into one row


def archive(url: str, path: Optional[str]) -> zipfile.ZipFile:
    if path:
        return zipfile.ZipFile(path)
    request = urllib.request.Request(url, headers={"User-Agent": "graphite-pencil"})
    with urllib.request.urlopen(request, timeout=600) as answer:
        return zipfile.ZipFile(io.BytesIO(answer.read()))


def gas(held: zipfile.ZipFile) -> None:
    rows, labels, batches = [], [], []
    for batch in range(1, BATCHES + 1):
        for line in held.read(f"Dataset/batch{batch}.dat").decode().splitlines():
            parts = line.split()
            if not parts:
                continue
            labels.append(int(parts[0].split(";")[0]) - 1)
            rows.append([float(part.split(":")[1]) for part in parts[1:FEATURES + 1]])
            batches.append(batch)
    np.savez_compressed(cache_dir() / "gas.npz", x=np.array(rows, np.float32),
                        gas=np.array(labels, np.int8), batch=np.array(batches, np.int8))
    print(f"gas: {len(rows)} sniffs")


def metro(held: zipfile.ZipFile) -> None:
    with held.open("MetroPT3(AirCompressor).csv") as file:
        table = pd.read_csv(file, index_col=0, parse_dates=["timestamp"])
    mean = table.set_index("timestamp").resample(f"{MINUTES}min").mean()
    minute = (mean.index - pd.Timestamp(2020, 1, 1)).total_seconds() // 60
    np.savez_compressed(cache_dir() / "compressor.npz", x=mean.to_numpy(np.float32),
                        minute=np.asarray(minute, np.int64), names=np.array(mean.columns, "U20"))
    print(f"compressor: {len(mean)} rows, {float(mean.isna().any(axis=1).mean()):.1%} empty")


def main() -> None:
    given = sys.argv[1:] + [None, None]
    gas(archive(GAS, given[0]))
    metro(archive(METRO, given[1]))


if __name__ == "__main__":
    main()
