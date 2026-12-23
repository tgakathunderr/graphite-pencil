"""Graphite Pencil: one small brain that holds many dull jobs, and keeps learning them.

    from graphite_pencil import Pencil

    pencil = Pencil()
    pump = pencil.job("pump", readings=9, settings=5)
    setting = pump.act(readings, reward)      # every decision, with the last one's reward
    pump.end(readings, reward)                # when a stretch of work ends
    pencil.save("plant.npz")                  # every job, in one file

    pencil = Pencil.load("plant.npz")
    pencil.job("pump").act(readings, reward)  # carries on where it left off
    pencil.job("fan", readings=4, settings=3) # and can take on a new job

Nothing is looked up online and nothing is sent anywhere. There is no text in it."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, is_dataclass, replace
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np

from graphite_pencil.bib3 import lasting
from graphite_pencil.bib3.basal_ganglia import GangliaConfig
from graphite_pencil.bib3.brain import BrainConfig
from graphite_pencil.bib3.easy import Muscles, Nerves

FORMAT = 1
ABOUT = "pencil"  # the entry of a saved file that lists the jobs
# Dull jobs are decided at a slow pace, so what matters lies a few decisions ahead, not a
# hundred. Everything else is BIB-3 as it was born.
SETTINGS = BrainConfig(ganglia=GangliaConfig(gamma=0.85))
# The same brain with a shorter memory, for a file a quarter of the size.
SMALL = replace(SETTINGS, lessons=32_768, forecast=replace(
    SETTINGS.forecast, episodes=replace(SETTINGS.forecast.episodes, slots=8_192)))


def _engine(name: str):
    """The Rust brain if it was built for this machine, or else the numpy one. They learn
    alike and read each other's files."""
    if name not in ("auto", "rust", "numpy"):
        raise ValueError(f"engine must be auto, rust or numpy, not {name!r}")
    if name != "numpy":
        try:
            from graphite_pencil.bib3_rs import BIB
            return BIB
        except ImportError:
            if name == "rust":
                raise
    from graphite_pencil.bib3.brain import BIB
    return BIB


@dataclass(frozen=True)
class JobSpec:
    readings: int
    settings: int
    vitals: int = 0  # trailing readings that say how well the plant is: 1 is well, 0 failing
    seed: int = 0


class Hand:
    """One job of a pencil."""

    def __init__(self, spec: JobSpec, body) -> None:
        self.spec, self.body = spec, body

    def act(self, readings: Sequence[float], reward: float = 0.0, learn: bool = True) -> int:
        """Feel the reward of the last decision, read the sensors and pick a setting."""
        return int(self.body.act(self._checked(readings), self._paid(reward), learn))

    def expect(self) -> np.ndarray:
        """The readings it expects next. How far off they turn out says how strange the
        machine has become: a job with one setting is there only for this."""
        return np.asarray(self.body.predict(), dtype=np.float64)

    def end(self, readings: Optional[Sequence[float]] = None, reward: float = 0.0,
            final: bool = False, learn: bool = True) -> None:
        """This stretch of work is over. ``final`` if nothing more could have followed.
        Leave ``readings`` out if none came, as after a gap in the log."""
        seen = None if readings is None else self._checked(readings)
        self.body.end(seen, self._paid(reward), final, learn)

    def _checked(self, readings: Sequence[float]) -> np.ndarray:
        x = np.asarray(readings, dtype=np.float64).reshape(-1)
        if x.size != self.spec.readings:
            raise ValueError(f"expected {self.spec.readings} readings, got {x.size}")
        if not np.all(np.isfinite(x)):
            raise ValueError("a reading is missing or infinite: a broken sensor would be "
                             "learned from, so fill it in or skip this decision")
        return x

    @staticmethod
    def _paid(reward: float) -> float:
        if not np.isfinite(reward):
            raise ValueError("the reward is not a number")
        return float(reward)


class Pencil:
    def __init__(self, seed: int = 0, engine: str = "auto",
                 settings: BrainConfig = SETTINGS) -> None:
        self.seed, self.settings = seed, settings
        self.mind = _engine(engine)(settings)
        self.hands: Dict[str, Hand] = {}

    def job(self, name: str, readings: Optional[int] = None, settings: Optional[int] = None,
            vitals: int = 0) -> Hand:
        """The job called ``name``. Say how many readings and settings it has to start it;
        one setting means there is nothing to decide, only something to watch."""
        if name in self.hands:
            spec = self.hands[name].spec
            asked = (readings or spec.readings, settings or spec.settings)
            if asked != (spec.readings, spec.settings):
                raise ValueError(f"{name!r} already has {spec.readings} readings and "
                                 f"{spec.settings} settings")
            return self.hands[name]
        if readings is None or settings is None:
            raise KeyError(f"no job called {name!r}; it knows {sorted(self.hands)}")
        if not name or "|" in name:
            raise ValueError("a job needs a name without '|'")
        if readings < 1 or settings < 1 or not 0 <= vitals <= readings:
            raise ValueError("a job needs a reading, a setting, and no more vitals than readings")
        return self._grow(name, JobSpec(readings, settings, vitals, self.seed + len(self.hands)))

    def _grow(self, name: str, spec: JobSpec) -> Hand:
        body = self.mind.plug(Nerves(spec.readings, intero=spec.vitals), Muscles(spec.settings),
                              spec.seed)
        self.hands = {**self.hands, name: Hand(spec, body)}
        return self.hands[name]

    @property
    def jobs(self) -> Tuple[str, ...]:
        return tuple(self.hands)

    def save(self, path: Union[str, Path], small: bool = True) -> None:
        """Everything it has become, in one file of plain numbers. A ``small`` file takes many
        times longer to write, so a brain at work should save with ``small=False``."""
        about = {"format": FORMAT, "seed": self.seed, "settings": _plain(self.settings),
                 "jobs": {name: asdict(hand.spec) for name, hand in self.hands.items()}}
        kept = {ABOUT: np.array(json.dumps(about))}
        for name, hand in self.hands.items():
            for where, value in _state(hand.body).items():
                kept[f"{name}|{where}"] = np.asarray(value)
        path = Path(path)
        part = path.with_name(path.name + ".part")
        with part.open("wb") as file:
            (np.savez_compressed if small else np.savez)(file, **kept)
        part.replace(path)  # a power cut while saving leaves the old file whole

    @classmethod
    def load(cls, path: Union[str, Path], engine: str = "auto",
             settings: Optional[BrainConfig] = None) -> "Pencil":
        """Wake a saved brain, with the settings it was grown with. Give ``settings`` only to
        insist on them."""
        with np.load(path, allow_pickle=False) as file:
            if ABOUT not in file.files:
                raise ValueError(f"{path} is not a saved pencil")
            about = json.loads(str(file[ABOUT]))
            if about["format"] != FORMAT:
                raise ValueError(f"{path} was saved in format {about['format']}, not {FORMAT}")
            grown = _rebuilt(SETTINGS, about["settings"]) if "settings" in about else SETTINGS
            if settings is not None and settings != grown:
                raise ValueError(f"{path} was grown with other settings than those asked for")
            pencil = cls(about["seed"], engine, grown)
            for name, spec in about["jobs"].items():
                pencil._grow(name, JobSpec(**spec))
            for name, hand in pencil.hands.items():
                head = f"{name}|"
                _wake(hand.body, {key[len(head):]: file[key] for key in file.files
                                  if key.startswith(head)})
        return pencil


def _plain(settings: BrainConfig) -> Dict:
    return json.loads(json.dumps(asdict(settings)))


def _rebuilt(like, raw: Dict):
    """The settings that ``_plain`` wrote down, as the same kind of objects as ``like``."""
    made = {}
    for name, value in raw.items():
        old = getattr(like, name)
        made[name] = (_rebuilt(old, value) if is_dataclass(old) else
                      tuple(value) if isinstance(old, tuple) else value)
    return replace(like, **made)


def _state(body) -> Dict[str, np.ndarray]:
    return body.state() if hasattr(body, "state") else lasting.kept(body)


def _wake(body, saved: Dict[str, np.ndarray]) -> None:
    if hasattr(body, "become"):
        body.become(saved)
    else:
        lasting.restore(body, saved)
