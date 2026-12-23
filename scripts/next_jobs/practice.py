"""Every learner on every job left, a few at a time; what is done already is skipped.

    python scripts/next_jobs/practice.py reports/next-jobs/practice/brain.jsonl"""
from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

AT_ONCE = 4  # a brain takes 350 MB
PLAN = ([("machine", who, seed, size) for size in (2_000, 8_000, 24_000) for seed in range(4)
         for who in ("trees", "pencil", "dqn")]
        + [("trucks", who, seed, 16_000) for seed in range(5) for who in ("trees", "pencil", "dqn")]
        + [("food-one", who, seed, 24_000) for seed in range(2) for who in ("trees", "pencil", "dqn")]
        + [("food-stream", who, seed, 24_000) for seed in range(2) for who in ("pencil", "dqn")])


def one(task) -> str:
    done = subprocess.run([sys.executable, "-W", "ignore", "scripts/next_jobs/brain.py",
                           *map(str, task)], capture_output=True, text=True, timeout=1500)
    lines = done.stdout.strip().splitlines()
    return lines[-1] if done.returncode == 0 else f"FAILED {task} {done.stderr[-300:]}"


if __name__ == "__main__":
    out = Path(sys.argv[1])
    past = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    had = {(p["job"], p["who"], p["seed"], p["budget"]) for p in past}
    with ThreadPoolExecutor(AT_ONCE) as crew, out.open("a") as file:
        for line in crew.map(one, [task for task in PLAN if task not in had]):
            if line.startswith("FAILED"):
                print(line, flush=True)
            else:
                file.write(line + "\n")
                file.flush()
