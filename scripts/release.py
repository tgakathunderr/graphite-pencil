"""Put the launch together in ``release/``: one weights file with every job, the library as a
wheel, the model card, the licences and a list of hashes. Nothing is uploaded.

    python scripts/release.py weights/kaggle-2/graphite-pencil-0.npz weights/machine/machine-10.npz
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, Sequence, Set

import numpy as np

from graphite_pencil.pencil import ABOUT, Pencil

ROOT = Path(__file__).resolve().parents[1]
OUT, NAME = ROOT / "release", "graphite-pencil.npz"
CARD = """---
license: cc-by-sa-4.0
library_name: graphite-pencil
pipeline_tag: reinforcement-learning
tags: [reinforcement-learning, control, industrial, energy, water, continual-learning, no-backprop]
---

"""


def merged(paths: Sequence[Path], out: Path) -> None:
    """One brain that holds the jobs of several. Jobs share nothing, so each stays as it was."""
    kept: Dict[str, np.ndarray] = {}
    about = None
    for path in paths:
        with np.load(path, allow_pickle=False) as file:
            theirs = json.loads(str(file[ABOUT]))
            if about is None:
                about = theirs
            elif (theirs["format"], theirs["settings"]) != (about["format"], about["settings"]):
                raise ValueError(f"{path} was grown with other settings")
            elif set(theirs["jobs"]) & set(about["jobs"]):
                raise ValueError(f"{path} holds a job that is there already")
            else:
                about = {**about, "jobs": {**about["jobs"], **theirs["jobs"]}}
            kept.update({key: file[key] for key in file.files if key != ABOUT})
    np.savez_compressed(out, **{ABOUT: np.array(json.dumps(about)), **kept})


def wheels(out: Path) -> None:
    """One with the Rust brain, for this kind of machine, and a plain Python one for the rest."""
    for old in out.glob("*.whl"):
        old.unlink()
    for skipped in ((), ("*.pyd", "*.so")):
        with tempfile.TemporaryDirectory() as room:  # a clean copy: no stale files are packed
            shutil.copytree(ROOT / "graphite_pencil", Path(room) / "graphite_pencil",
                            ignore=shutil.ignore_patterns("__pycache__", *skipped))
            for name in ("pyproject.toml", "setup.py", "README.md", "LICENSE", "NOTICE"):
                shutil.copyfile(ROOT / name, Path(room) / name)
            subprocess.run(["uv", "build", "-q", "--wheel", "--out-dir", str(out)], cwd=room,
                           check=True)
    (out / ".gitignore").unlink(missing_ok=True)  # uv's, and it would hide the whole folder


def linked(page: Path, found: Set[Path]) -> Set[Path]:
    """Every file of ours that ``page`` links to, and that those link to."""
    for link in re.findall(r"\]\((?!https?:|#)([^)#]+)\)", page.read_text(encoding="utf-8")):
        to = (page.parent / link).resolve()
        if not to.is_file() or ROOT not in to.parents:
            raise FileNotFoundError(f"{page.name} links to {link}, which is not there")
        if to not in found:
            found = found | {to}
            found = linked(to, found) if to.suffix == ".md" else found
    return found


def main() -> None:
    paths = [Path(arg) for arg in sys.argv[1:]]
    if not paths:
        raise SystemExit(__doc__)
    OUT.mkdir(exist_ok=True)
    merged(paths, OUT / NAME)
    print("jobs:", ", ".join(Pencil.load(OUT / NAME).jobs))
    wheels(OUT)
    (OUT / "README.md").write_text(CARD + (ROOT / "README.md").read_text(encoding="utf-8"),
                                   encoding="utf-8", newline="\n")
    for path in linked(ROOT / "README.md", {ROOT / "LICENSE", ROOT / "NOTICE"}):
        to = OUT / path.relative_to(ROOT)
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, to)
    files = sorted(p for p in OUT.iterdir() if p.suffix in (".npz", ".whl"))
    sums = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files)
    (OUT / "SHA256SUMS").write_text(sums, encoding="utf-8", newline="\n")
    print(sums)


if __name__ == "__main__":
    main()
