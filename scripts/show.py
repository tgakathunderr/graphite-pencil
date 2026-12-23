"""Turn reports/exams.jsonl into the tables of reports/RESULTS.md.

    python scripts/show.py final"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from graphite_pencil.bench.book import BOOK, entries
from graphite_pencil.bench.plan import SPLITS

UNITS = {"pumps": "money a day", "shop": "loss a day (below zero is profit)",
         "nose": "% named wrong", "compressor": ""}
Row = Tuple[str, str]


def spread(bills: List[float]) -> str:
    mean = f"{np.mean(bills):.1f}"
    return f"{mean} ({min(bills):.1f} to {max(bills):.1f})" if len(bills) > 1 else mean


def table(lines: List[Dict], job: str, test: str) -> List[str]:
    found: Dict[Row, List[float]] = defaultdict(list)
    for line in lines:
        if line["job"] == job and line["test"] == test and "bill" in line:
            found[(line["who"], line["mode"])].append(line["bill"])
    if not found:
        return []
    ranked = sorted(found.items(), key=lambda item: np.mean(item[1]))
    return [f"### {job}: {test}", "", f"| Who | How | {UNITS[job]} | Runs |", "|---|---|---|---|",
            *(f"| {who} | {mode} | {spread(bills)} | {len(bills)} |"
              for (who, mode), bills in ranked), ""]


def leaks(lines: List[Dict]) -> List[str]:
    found = [line for line in lines if line["test"] == "leaks"]
    if not found:
        return []
    return ["### compressor: four air leaks", "",
            "| Who | Caught | Minutes from the reported start | False-alarm days a month |",
            "|---|---|---|---|",
            *(f"| {r['mode']} | {r['caught']} of 4 | {', '.join(map(str, r['delays']))} | "
              f"{r['false_days_a_month']} |" for r in found), ""]


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__)
    ask.add_argument("split", choices=SPLITS)
    a = ask.parse_args()
    lines = [line for line in entries() if line["split"] == a.split]
    kinds = dict.fromkeys((line["job"], line["test"]) for line in lines)
    text = [f"# Results on the {a.split} split", "", "Lower is better throughout. Brackets give "
            "the best and worst seed. Written by `scripts/show.py` from `exams.jsonl`.", ""]
    for job, test in sorted(kinds, key=lambda kind: (list(UNITS).index(kind[0]), kind[1] != "held out")):
        text += table(lines, job, test)
    out = Path(BOOK).with_name("RESULTS.md" if a.split == "final" else f"RESULTS_{a.split}.md")
    out.write_text("\n".join(text + leaks(lines)), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
