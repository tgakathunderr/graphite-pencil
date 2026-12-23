"""Build the Rust brain and place it beside its Python shim.

    python rust/build.py            # release build, copied to graphite_pencil/bib3_rs/
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGET = HERE.parent / "graphite_pencil" / "bib3_rs"
BUILT = {"win32": ("bib3_rs.dll", "bib3_rs.pyd"), "darwin": ("libbib3_rs.dylib", "bib3_rs.so")}


def flags() -> str:
    """Keep the builder's own folders, and so their name, out of the file that is shipped."""
    hidden = [f"--remap-path-prefix={path}={name}" for path, name in (
        (Path.home(), "home"), (HERE, "rust"))]  # where two fit, the later one counts
    pdb = ["-Clink-arg=/PDBALTPATH:%_PDB%"] if sys.platform == "win32" else []
    return "\x1f".join([*os.environ.get("RUSTFLAGS", "").split(), *hidden, *pdb])


def main() -> None:
    env = dict(os.environ, PYO3_PYTHON=sys.executable, CARGO_ENCODED_RUSTFLAGS=flags())
    # On Linux a module must not be tied to one libpython: many Pythons there carry none.
    extra = ["--features", "pyo3/extension-module"] if sys.platform == "linux" else []
    subprocess.run(["cargo", "build", "--release", "--locked", *extra], cwd=HERE, env=env, check=True)
    built, placed = BUILT.get(sys.platform, ("libbib3_rs.so", "bib3_rs.so"))
    shutil.copyfile(HERE / "target" / "release" / built, TARGET / placed)
    print(f"built {TARGET / placed}")


if __name__ == "__main__":
    main()
