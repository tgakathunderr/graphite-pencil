"""Fetch the pump plant's public logs and keep them as one small file per year.

Source: Pump Scheduling testbed, Donancio et al., https://gitlab.com/hdonancio/pumpscheduling
(CC BY-SA 4.0). The archive is read once and dropped, so little disk is kept.

    python scripts/get_pumps.py
"""
from __future__ import annotations

import io
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from graphite_pencil.jobs.data import cache_dir

ARCHIVE = ("https://gitlab.com/hdonancio/pumpscheduling/-/archive/main/"
           "pumpscheduling-main.zip?path=Data")
MONTHS = ("Januar", "Februar", "Maerz", "April", "Mai", "Juni", "Juli", "August", "September",
          "Oktober", "November", "Dezember")
YEARS = (2012, 2013, 2014)
MINUTES_A_DAY = 1440


def sources() -> Dict[str, str]:
    """Name of each stream, and its folder within a year."""
    pumps = {f"{what}{n}": f"NP/NP{n}/{folder}" for n in range(1, 5)
             for what, folder in (("flow", "Q"), ("power", "KW"))}
    return {"demand": "WaterConsumption", "level": "Tank1", **pumps}


def fetch(target: Path) -> None:
    """The whole data folder in one request: hundreds of small ones trip the site's limit."""
    request = urllib.request.Request(ARCHIVE, headers={"User-Agent": "graphite-pencil"})
    with urllib.request.urlopen(request, timeout=600) as answer, target.open("wb") as file:
        shutil.copyfileobj(answer, file)


def minutes(raw: bytes, year: int) -> pd.Series:
    """The first measured value of a file, by minute of the year in local time."""
    table = pd.read_csv(io.BytesIO(raw), sep=";", decimal=",", low_memory=False)
    value = next(c for c in table.columns if c.endswith("_pval"))
    stamp = pd.to_datetime(table["Date"] + " " + table["Time"], format="%d.%m.%Y %H:%M:%S",
                           errors="coerce")
    minute = (stamp - pd.Timestamp(year, 1, 1)).dt.total_seconds() // 60
    series = pd.Series(pd.to_numeric(table[value], errors="coerce").to_numpy(), index=minute)
    series = series[series.index.notna()]
    return series[~series.index.duplicated()]  # the hour lived twice in October counts once


def year_of(archive: zipfile.ZipFile, year: int) -> Dict[str, np.ndarray]:
    days = 366 if year % 4 == 0 else 365
    grid = np.arange(days * MINUTES_A_DAY)
    names = archive.namelist()
    out = {}
    for stream, folder in sources().items():
        found = [name for month in MONTHS for name in names
                 if name.endswith(f"Data/{year}/{folder}/{month}.csv")]
        whole = pd.concat([minutes(archive.read(name), year) for name in found])
        out[stream] = whole[~whole.index.duplicated()].reindex(grid).to_numpy(np.float32)
    return out


def main() -> None:
    wanted = {year: cache_dir() / f"pumps_{year}.npz" for year in YEARS}
    if all(path.exists() for path in wanted.values()):
        print("the pump data is already here")
        return
    with tempfile.TemporaryDirectory() as room:
        target = Path(room) / "pumps.zip"
        fetch(target)
        with zipfile.ZipFile(target) as archive:
            for year, path in wanted.items():
                streams = year_of(archive, year)
                np.savez_compressed(path, **streams)
                gaps = {name: f"{np.isnan(x).mean():.1%}" for name, x in streams.items()}
                print(f"{path}: {path.stat().st_size / 1e6:.1f} MB, missing {gaps}", flush=True)


if __name__ == "__main__":
    main()
