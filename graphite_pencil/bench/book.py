"""The results book: one JSON line per test, only ever added to."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

BOOK = Path(__file__).parents[2] / "reports" / "exams.jsonl"


def entries(path: Path = BOOK) -> List[Dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


class Book:
    """Where one examinee's results go. ``which`` it was is a seed or a file's fingerprint."""

    def __init__(self, split: str, who: str, which: str, job: Optional[str] = None,
                 path: Path = BOOK) -> None:
        """Name the ``job`` when it is the only one this examinee does."""
        self.head, self.path = {"split": split, "who": who, "which": which}, path
        asked = {**self.head, "job": job} if job else self.head
        if split == "final" and any(asked.items() <= line.items() for line in entries(path)):
            raise SystemExit(f"{who} {which} has already sat the final exam")

    def keep(self, job: str, test: str, mode: str, found: Dict[str, float]) -> None:
        line = {**self.head, "job": job, "test": test, "mode": mode, **found}
        self.path.parent.mkdir(exist_ok=True)
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(line) + "\n")
        print(json.dumps(line), flush=True)
