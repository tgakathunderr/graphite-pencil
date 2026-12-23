"""Build the Kaggle notebook that makes the model. It carries all the code inside it.

    python kaggle/pack.py             # pumps and shop: make_graphite_pencil.ipynb
    python kaggle/pack.py machine     # the machine job:  make_machine.ipynb

One file to upload, nothing to attach. The code travels as a zip with its hash, so a model
can always be traced back to what made it."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import sys
import textwrap
import zipfile
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parents[1]
CARRIED = ("graphite_pencil", "rust", "scripts", "tests", "kaggle/requirements.txt",
           "pyproject.toml", "README.md", "LICENSE", "NOTICE")
KINDS = {".py", ".rs", ".toml", ".lock", ".txt", ".yaml", ".md", ""}
LEFT_OUT = {"__pycache__", "target", "build"}
EPOCH = (2026, 1, 1, 0, 0, 0)  # one fixed date, so the same code packs to the same bytes

ABOUT = """
# Graphite Pencil: make the model

Chooses the settings on practice plants, teaches three brains, then sets them and every rival
an exam on plants and shops they have never seen.

**Before running:** Internet **on**, Accelerator **None**. Then **Save Version > Save & Run All**
and close the tab: it runs by itself.

The first few minutes build the brain, run the tests and try everything in miniature, so
anything wrong shows up early.

**Bring back** from the Output tab: `REPORT.md`, `exam.jsonl`, `chosen.json` and
`graphite-pencil-0.npz` (the model).
"""

UNPACK = '''
import base64, hashlib, io, pathlib, zipfile
code = base64.b64decode("".join(CODE.split()))
assert hashlib.sha256(code).hexdigest() == "{digest}", "the code in this notebook is damaged"
HOME = pathlib.Path("/tmp/pencil")
zipfile.ZipFile(io.BytesIO(code)).extractall(HOME)
print("Unpacked", sum(p.is_file() for p in HOME.rglob("*")), "files, code {short}")
'''

SHELL = '''
%%bash
set -euo pipefail
cd /tmp/pencil
export PATH="$HOME/.cargo/bin:$PATH" PYTHONPATH=. PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
{command}
'''

BUILD = '''
pip install -q uv
uv venv -q --clear --python 3.12 /tmp/env
uv pip install -q --python /tmp/env/bin/python -r kaggle/requirements.txt \\
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
command -v cargo || curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
/tmp/env/bin/python rust/build.py
/tmp/env/bin/python -c "from graphite_pencil.bib3_rs import BIB; print('the Rust brain runs')"
'''

DATA = '''
for n in 1 2 3; do /tmp/env/bin/python scripts/get_pumps.py && break; echo "again in a minute"; sleep 60; done
/tmp/env/bin/python scripts/check_data.py
'''

TRY = '''
/tmp/env/bin/python -m pytest -q -p no:cacheprovider tests/test_site.py tests/test_pumps.py \\
  tests/test_pencil.py tests/test_school.py tests/test_compared.py
/tmp/env/bin/python scripts/make_model.py --out /tmp/trial --quick
'''

MAKE = '''
/tmp/env/bin/python scripts/make_model.py --out /kaggle/working
ls -la /kaggle/working
'''

MACHINE_ABOUT = """
# Graphite Pencil: teach it to tune a machine

Three brains learn from their own bills alone, then each saved file and every rival sit one exam
on loads never used before.
"""

MACHINE_TRY = '''
/tmp/env/bin/python scripts/get_machine.py
/tmp/env/bin/python -m pytest -q -p no:cacheprovider tests/test_machine.py tests/test_pencil.py
/tmp/env/bin/python scripts/make_machine.py --out /tmp/trial --quick
'''

MACHINE_MAKE = '''
/tmp/env/bin/python scripts/make_machine.py --out /kaggle/working
ls -la /kaggle/working
'''

NOTEBOOKS = {"model": ("make_graphite_pencil.ipynb", ABOUT, (BUILD, DATA, TRY, MAKE)),
             "machine": ("make_machine.ipynb", MACHINE_ABOUT, (BUILD, MACHINE_TRY, MACHINE_MAKE))}


def code_zip() -> bytes:
    paths: List[Path] = []
    for name in CARRIED:
        at = ROOT / name
        paths += [at] if at.is_file() else sorted(p for p in at.rglob("*") if p.is_file())
    body = io.BytesIO()
    with zipfile.ZipFile(body, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as packed:
        for path in paths:
            inside = path.relative_to(ROOT)
            if path.suffix in KINDS and not LEFT_OUT & set(inside.parts[:-1]):
                packed.writestr(zipfile.ZipInfo(inside.as_posix(), EPOCH), path.read_bytes(),
                                zipfile.ZIP_DEFLATED)
    return body.getvalue()


def _cell(kind: str, text: str) -> dict:
    cell = {"cell_type": kind, "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}
    return cell if kind == "markdown" else {**cell, "execution_count": None, "outputs": []}


def notebook(about: str, steps: Tuple[str, ...]) -> dict:
    code = code_zip()
    digest = hashlib.sha256(code).hexdigest()
    body = "\n".join(textwrap.wrap(base64.b64encode(code).decode(), 120))
    cells = [_cell("markdown", about), _cell("code", f'CODE = """\n{body}\n"""'),
             _cell("code", UNPACK.format(digest=digest, short=digest[:12]))]
    cells += [_cell("code", SHELL.replace("{command}", step.strip()))
              for step in steps]
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 4, "metadata": {
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "none", "isGpuEnabled": False, "isInternetEnabled": True,
                   "language": "python", "sourceType": "notebook", "dataSources": []}}}


def main() -> None:
    name, about, steps = NOTEBOOKS[sys.argv[1] if len(sys.argv) > 1 else "model"]
    where = ROOT / "kaggle" / name
    where.write_text(json.dumps(notebook(about, steps), indent=1), encoding="utf-8", newline="\n")
    print(f"{where} ({where.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
