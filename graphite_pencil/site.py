"""Graphite Pencil at work on a real site.

The site keeps its own controller. That controller has a few presets the site is happy to
run, and the brain picks one of them at each decision. Around the brain stand three guards:

1. **Limits.** If a reading is missing, or outside the range the site gave, the default
   preset runs. The brain is not asked, and learns nothing from it.
2. **Proof.** A share of the time is given to the default preset, so what the brain saves is
   measured on this site against what was there before, not promised.
3. **Stepping back.** If the brain turns out clearly worse than the default, the default
   takes over for a while.

A trained brain goes on learning only where its choices can be marked fairly. Taught by the
plain bill it gets worse, since the bill follows the weather more than the choice. A pump site
that gives its ``tariff`` gets a twin of its plant (``jobs.twin``): the brain practises on that,
between decisions, and always makes its best guess on the plant itself."""
from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, Mapping, Optional, Tuple

import numpy as np

from graphite_pencil.careful import SHARE, Careful
from graphite_pencil.jobs.presets import pump_presets
from graphite_pencil.jobs.pumps import NEW, Pumps, Tariff
from graphite_pencil.jobs.twin import Practised, PumpTwin
from graphite_pencil.pencil import Pencil

BRAIN, DEFAULT, TRIPPED = "brain", "default", "limits"


@dataclass(frozen=True)
class SiteConfig:
    job: str
    readings: Dict[str, Tuple[float, float]]  # each reading's name and allowed range, in order
    presets: Tuple[str, ...]
    default: str  # what the site runs today
    brain: str  # the file it lives in
    start_from: Optional[str] = None  # a trained file, read only if ``brain`` does not exist yet
    vitals: int = 0  # trailing readings that say how well the plant is
    block: int = 12  # decisions between one change of hands and the next
    proof: float = 0.1  # share of blocks given to the default
    # Share of the brain's own blocks in which it tries things and learns. Left out, it is
    # none for a trained brain, and SHARE for a blank one. With a tariff, 0 stops the practice.
    learning: Optional[float] = None
    tariff: Optional[Tariff] = None  # a pump site's price of power: gives it a twin to practise on
    hold: int = 16  # quarters of an hour between decisions, for that twin
    advise_only: bool = False  # always run the default, and only say what the brain would do
    save_every: int = 100  # decisions
    seed: int = 0

    def __post_init__(self) -> None:
        if self.default not in self.presets or len(set(self.presets)) != len(self.presets):
            raise ValueError("the default must be one of the presets, each named once")
        if len(self.presets) < 2 or not self.readings:
            raise ValueError("a site needs a reading and at least two presets")
        for name, (low, high) in self.readings.items():
            if not low < high:
                raise ValueError(f"the range of {name!r} is empty")
        if not 0.0 < self.proof < 1.0 or not 0.0 <= self.share <= 1.0:
            raise ValueError("proof must lie between 0 and 1, and learning from 0 to 1")
        if self.block < 1 or self.save_every < 1:
            raise ValueError("block and save_every must be at least 1")
        if self.tariff is not None:
            self._check_twin()

    def _check_twin(self) -> None:
        readings = Pumps.nerves.size + len(NEW)
        if self.job != "pumps" or len(self.readings) != readings or self.hold < 1:
            raise ValueError(f"a tariff is for the job 'pumps' with its {readings} readings")
        pump_presets(len(self.presets), self.tariff)  # says so if their number is wrong

    @property
    def share(self) -> float:
        if self.learning is not None:
            return self.learning
        return 0.0 if self.start_from and self.tariff is None else SHARE

    @classmethod
    def read(cls, path: Path) -> "SiteConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"{path}: unknown entries {sorted(unknown)}")
        here = Path(path).parent
        files = {key: str(here / raw[key]) for key in ("brain", "start_from") if raw.get(key)}
        ranges = {name: (float(low), float(high)) for name, (low, high) in raw["readings"].items()}
        tariff = Tariff(**raw["tariff"]) if raw.get("tariff") else None
        return cls(**{**raw, **files, "readings": ranges, "presets": tuple(raw["presets"]),
                      "tariff": tariff})


@dataclass
class Scales:
    """Mean reward of recent blocks, under the brain and under the default."""

    KEPT = 60  # blocks of each
    ENOUGH = 8  # blocks of each before anything is said
    CLEAR = 2.0  # standard errors that make a difference clear

    blocks: Dict[str, Deque[float]] = field(default_factory=lambda: {
        BRAIN: deque(maxlen=Scales.KEPT), DEFAULT: deque(maxlen=Scales.KEPT)})

    def gain(self) -> Optional[Tuple[float, float]]:
        """How much more reward a decision the brain earns, and the standard error of that."""
        ours, theirs = (np.array(self.blocks[who]) for who in (BRAIN, DEFAULT))
        if min(len(ours), len(theirs)) < self.ENOUGH:
            return None
        error = math.sqrt(ours.var(ddof=1) / len(ours) + theirs.var(ddof=1) / len(theirs))
        return float(ours.mean() - theirs.mean()), error

    def losing(self) -> bool:
        found = self.gain()
        return found is not None and found[0] < -self.CLEAR * found[1]


class Site:
    REST = 20  # blocks the default runs for once the brain has stepped back

    def __init__(self, cfg: SiteConfig) -> None:
        self.cfg, self.scales = cfg, Scales()
        self.notes = Path(cfg.brain).with_suffix(".site.json")
        source = cfg.brain if Path(cfg.brain).exists() else cfg.start_from
        self.pencil = Pencil.load(source) if source else Pencil(seed=cfg.seed)
        hand = self.pencil.job(cfg.job, len(cfg.readings), len(cfg.presets), cfg.vitals)
        self.hand = Careful(hand, cfg.share, cfg.block, cfg.seed)
        self.practised: Optional[Practised] = None
        self.quiet: Optional[np.ndarray] = None  # the last good readings, until it has rested
        if cfg.tariff is not None:
            twin = PumpTwin(cfg.tariff, len(cfg.presets), cfg.hold,
                            cfg.presets.index(cfg.default))
            self.hand = self.practised = Practised(hand, twin, seed=cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)
        self.count = self.trips = self.resting = self.stepped_back = 0
        self.who, self.left, self.earned = DEFAULT, 0, []
        self.last: Optional[str] = None  # who made the last decision
        if self.notes.exists() and Path(cfg.brain).exists():
            self._recall()

    def decide(self, readings: Mapping[str, Optional[float]],
               reward: Optional[float] = None) -> Dict[str, object]:
        """The preset to run until the next decision. ``reward`` says how the last one went;
        leave it out if that is not known."""
        paid = self._paid(reward)
        x = self._read(readings)
        if paid is not None and self.last in (BRAIN, DEFAULT):
            self.earned.append(paid)
        if x is None:
            return self._trip()
        if self.left == 0:
            self._change_hands(x, paid)
        self.left -= 1
        choice = self.cfg.default
        would: Optional[str] = None
        if self.who == BRAIN:
            known = paid if self.last == BRAIN and paid is not None else 0.0
            learn = self._may_learn(paid is not None or self.last != BRAIN)
            would = self.cfg.presets[self.hand.act(x, known, learn)]
            choice = self.cfg.default if self.cfg.advise_only else would
        elif self.practised:
            self.practised.watch(x)
        self.quiet = x
        self.last = self.who
        self._tick()
        return {"preset": choice, "by": self.who, "brain_says": would}

    def rest(self) -> bool:
        """Call this once a decision has been passed on. If the brain has a twin and it is time
        to practise, it does so now, for about half a minute. Says whether it did."""
        seen, self.quiet = self.quiet, None
        if self.practised is None or seen is None or self.cfg.share <= 0:
            return False
        practised = self.practised.rest(seen)
        if practised:
            self.save()
        return practised

    def _may_learn(self, paid: bool) -> bool:
        """On the plant itself. A brain with a twin learns there instead, in ``rest``."""
        return paid and not self.cfg.advise_only and self.practised is None

    def _paid(self, reward: Optional[float]) -> Optional[float]:
        if reward is None:
            return None
        if not math.isfinite(float(reward)):
            raise ValueError("the reward is not a number")
        return float(reward)

    def _read(self, readings: Mapping[str, Optional[float]]) -> Optional[np.ndarray]:
        """The readings in order, or None if one is missing or out of range."""
        values = []
        for name, (low, high) in self.cfg.readings.items():
            value = readings.get(name)
            if value is None or isinstance(value, (str, bool)) or not low <= value <= high:
                return None  # a NaN fails this too
            values.append(float(value))
        return np.array(values)

    def _trip(self) -> Dict[str, object]:
        """Out of bounds: the site's own preset runs, and the brain is left out of it."""
        if self.last == BRAIN:
            self.hand.end(learn=False)
        self.trips += 1
        self.last, self.left, self.earned = TRIPPED, 0, []
        self._tick()
        return {"preset": self.cfg.default, "by": TRIPPED, "brain_says": None}

    def _change_hands(self, x: np.ndarray, paid: Optional[float]) -> None:
        if self.earned and self.last in (BRAIN, DEFAULT):
            self.scales.blocks[self.last].append(float(np.mean(self.earned)))
        if self.scales.losing() and not self.resting and not self.cfg.advise_only:
            self.resting, self.scales = self.REST, Scales()  # judged afresh when it returns
            self.stepped_back += 1
        if self.resting:
            self.resting -= 1
            after = DEFAULT
        else:
            after = DEFAULT if self.rng.random() < self.cfg.proof else BRAIN
        if self.last == BRAIN and after != BRAIN:
            self.hand.end(x, paid or 0.0, learn=self._may_learn(paid is not None))
        self.who, self.left, self.earned = after, self.cfg.block, []

    def _tick(self) -> None:
        self.count += 1
        if self.count % self.cfg.save_every == 0:
            self.save()

    def status(self) -> Dict[str, object]:
        gain, plant = self.scales.gain(), {}
        if self.practised:
            worn = self.practised.twin.worn
            plant = {"pump_wear": [round(float(w), 3) for w in worn],
                     "practised": self.practised.sessions}
        return {**plant, "decisions": self.count, "limits_tripped": self.trips, "now": self.who,
                "stepped_back": self.stepped_back, "advise_only": self.cfg.advise_only,
                "gain_per_decision": None if gain is None else round(gain[0], 5),
                "give_or_take": None if gain is None else round(2 * gain[1], 5)}

    def save(self) -> None:
        self.pencil.save(self.cfg.brain, small=False)  # the plant is waiting
        note = {"count": self.count, "trips": self.trips, "resting": self.resting,
                "stepped_back": self.stepped_back,
                "blocks": {who: list(kept) for who, kept in self.scales.blocks.items()},
                "practised": self.practised.kept() if self.practised else None}
        part = self.notes.with_name(self.notes.name + ".part")
        part.write_text(json.dumps(note), encoding="utf-8")
        part.replace(self.notes)

    def _recall(self) -> None:
        note = json.loads(self.notes.read_text(encoding="utf-8"))
        self.count, self.trips = note["count"], note["trips"]
        self.resting, self.stepped_back = note["resting"], note["stepped_back"]
        for who, kept in note["blocks"].items():
            self.scales.blocks[who].extend(kept)
        if self.practised and note.get("practised"):
            self.practised.recall(note["practised"])
        self.rng = np.random.default_rng((self.cfg.seed, self.count))
