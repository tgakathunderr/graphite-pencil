"""The brain inside is BIB-3 unchanged, learns without backprop and depends on nothing else."""
import ast
from pathlib import Path

import numpy as np

import graphite_pencil
from graphite_pencil.bib3.brain import BIB
from graphite_pencil.bib3.easy import Muscles, Nerves

HOME = Path(graphite_pencil.__file__).parent / "bib3"
BANNED = {"torch", "jax", "tensorflow", "autograd", "scipy", "sklearn"}


def test_the_brain_imports_only_numpy_and_itself():
    for path in HOME.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import) else
                     [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            assert not {n.split(".")[0] for n in names} & BANNED, path
            assert not any(n.startswith("bib3") for n in names), path


def test_the_brain_has_no_backprop_words():
    words = ("backward(", "autograd", ".grad", "optim.")
    for path in HOME.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert not [w for w in words if w in text], path


def test_a_saved_brain_wakes_as_itself(tmp_path):
    def grown():
        return BIB().plug(Nerves(4), Muscles(3), 0)
    rng, first, second = np.random.default_rng(0), grown(), grown()
    for _ in range(50):
        first.act(rng.normal(size=4), 0.1, True)
    first.save(tmp_path / "b.npz")
    second.load(tmp_path / "b.npz")
    second.save(tmp_path / "c.npz")
    with np.load(tmp_path / "b.npz") as b, np.load(tmp_path / "c.npz") as c:
        lost = set(b.files) - set(c.files)
        assert all(name.startswith("/foresight/guess/") for name in lost)  # the unfinished thought
        assert len(c.files) > 100
        assert all(np.array_equal(b[name], c[name]) for name in c.files)
