"""BIB-3's brain in Rust, behind the same interface as ``bib3``.

Build it first with ``python rust/build.py``. The Python brain in ``bib3`` stays the
reference: this one is checked against it, setting for setting and draw for draw
(``tests/test_rust_parity.py``). Saved brains are interchangeable: each side writes the
same paths that ``bib3/lasting.py`` gives every number a brain holds.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Optional, Union

import numpy as np

from graphite_pencil.bib3.brain import BrainConfig
from graphite_pencil.bib3_rs.bib3_rs import Body, Cortex, Mind  # noqa: F401

__all__ = ["BIB", "Brain", "BrainConfig"]


class Brain:
    """One brain plugged into one body, with ``bib3.brain.Brain``'s interface."""

    def __init__(self, body: Body) -> None:
        self._body = body

    def tick(self, obs: Optional[np.ndarray], reward: float = 0.0, learn: bool = True,
             pause: bool = False, final: bool = False):
        return self._body.tick(obs, reward, learn, pause, final)

    def act(self, obs: np.ndarray, reward: float, learn: bool):
        return self._body.act(obs, float(reward), learn)

    def end(self, obs: Optional[np.ndarray], reward: float, terminal: bool, learn: bool) -> None:
        self._body.end(obs, float(reward), bool(terminal), learn)

    def predict(self) -> np.ndarray:
        return self._body.predict()

    def sleep(self) -> None:
        self._body.sleep()

    @property
    def slept(self) -> int:
        return self._body.slept

    def state(self) -> dict:
        """Everything this brain has become, under the paths ``bib3/lasting.py`` uses."""
        return self._body.state()

    def save(self, path: Union[str, Path]) -> None:
        kept = {name: np.array(value) for name, value in self.state().items()}
        with open(path, "wb") as file:
            np.savez_compressed(file, **kept)

    def load(self, path: Union[str, Path]) -> None:
        """Become the brain that was saved, by this one or by ``bib3``."""
        with np.load(path) as saved:
            self.become({name: saved[name] for name in saved.files})

    def become(self, saved: dict) -> None:
        """Become the brain whose ``state`` this was."""
        self._body.restore({name: _plain(np.asarray(value)) for name, value in saved.items()})


def _plain(value: np.ndarray):
    """Arrays as the Rust side reads them: a generator's state as text, numbers as they are."""
    if value.dtype.kind == "U":
        return str(value)
    if value.dtype.kind in "iu":
        return value.astype(np.int64)
    return value


class BIB:
    """One brain. Each ``plug`` grows nerves and muscles for that body and joins them to the
    same core, so learning in one body carries to the others."""

    name = "bib3_rs"

    def __init__(self, cfg: BrainConfig = BrainConfig()) -> None:
        self.cfg = cfg
        self._mind = Mind(asdict(cfg))

    def plug(self, nerves, motor, seed: int) -> Brain:
        return Brain(self._mind.plug(nerves.size, nerves.kind, nerves.intero, motor.size, motor.kind,
                                     int(seed)))
