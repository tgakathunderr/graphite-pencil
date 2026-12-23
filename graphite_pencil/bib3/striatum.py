"""Striatum: what each open action is worth, learned in sleep.

Striatal neurons carry the worth of single actions (Samejima et al. 2005). The
critic can only say how a moment turned out for the self that was living it. What an
action is worth can be learned from any life, whatever the body meant to do, because
it depends only on what the action led to and on the best that could be done from
there. So every remembered moment can teach it, again and again, and experience goes
much further.

It learns only in sleep, from batches of remembered moments. What came next is judged
by the self that fell asleep, so the judge holds still all night while the values move,
and each night sees one step further than the last. Synapses learn at two speeds (Benna
& Fusi 2016): quick ones change with every batch, and settled ones slowly take on what
the quick ones keep saying. Waking life hears the settled ones, so no one restless batch
sways it. They speak as far as dopamine has borne them out (``Standing``), for in a
world where what matters is out of sight, what an action is worth cannot be told from
what is sensed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np

from graphite_pencil.bib3.cortex.gain import Replay
from graphite_pencil.bib3.cortex.pc import Core, PredictiveCortex
from graphite_pencil.bib3.hippocampus import Hippocampus
from graphite_pencil.bib3.standing import Standing

SEED_OFFSET = 7207
LIMIT = 1.0  # no one moment surprises by more than this


def _as_kept(senses: np.ndarray) -> np.ndarray:
    return senses


@dataclass(frozen=True)
class StriatumConfig:
    hidden: Tuple[int, ...] = (128, 128)
    rate: float = 0.001
    batch: int = 32  # moments relived at once
    replays: float = 32.0  # moments relived for each one lived
    settling: float = 0.005  # how much of what is quick becomes settled with each batch
    say: float = 10.0  # how strongly worth speaks to action; lesion: 0
    doubt: float = 0.9995  # how slowly its standing follows its recent record


class Striatum:
    def __init__(self, senses: int, actions: int, held: int, seed: int, cfg: StriatumConfig,
                 gamma: float, core: Optional[Core] = None, skip: int = 0) -> None:
        # ``skip``: the senses ahead of the world's that worth does not hear (the commands last
        # sent): what an action is worth depends on where the body is, not on what it just did.
        self.senses, self.held, self.cfg, self.gamma, self.skip = senses, held, cfg, gamma, skip
        self.rng = np.random.default_rng(seed + SEED_OFFSET)
        self.cortex = PredictiveCortex(senses, cfg.hidden, actions, self.rng, empty_input=True,
                                       core=core, aside=held)
        self.settled = self.cortex.still()
        self.replay = Replay(self.cortex, cfg.rate)
        self.standing = Standing(cfg.doubt)

    def worth(self, x: np.ndarray, held: np.ndarray) -> np.ndarray:
        """What each action is worth from here."""
        return self.settled.sweep(x, held).output

    def advice(self, x: np.ndarray, held: np.ndarray) -> np.ndarray:
        """How worth would shift what the brain wants."""
        worth = self.worth(x, held)
        self.standing.advice = worth - worth.mean()
        return self.cfg.say * self.standing.skill * self.standing.advice

    def sleep(self, memory: Hippocampus, awake: int,
              seeing: Callable[[np.ndarray], np.ndarray] = _as_kept) -> None:
        """Go over what is remembered, as much as ``awake`` ticks of life call for. Memories
        keep the senses as they came in, and ``seeing`` is how they look to the senses now."""
        judge = self.cortex.still()
        for _ in range(int(self.cfg.replays * awake / self.cfg.batch)):
            slots = memory.followed(self.rng, self.cfg.batch)
            if len(slots):
                self._relive(memory.moments(slots),
                             memory.moments((slots + 1) % memory.lasting.slots), judge, seeing)
                self._settle()

    def _settle(self) -> None:
        for settled, quick in zip(self.settled.weights + self.settled.biases,
                                  self.cortex.weights + self.cortex.biases):
            settled += self.cfg.settling * (quick - settled)

    def _scene(self, moments: np.ndarray,
               seeing: Callable[[np.ndarray], np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """What was sensed, as it looks now, and what was held in mind. Between them lies the
        constant that every cue carries."""
        start = self.skip + self.senses + 1
        seen = seeing(moments[:, :self.skip + self.senses])[:, self.skip:]
        return seen, moments[:, start:start + self.held]

    def _relive(self, moments: np.ndarray, after: np.ndarray, judge: PredictiveCortex,
                seeing: Callable[[np.ndarray], np.ndarray]) -> None:
        """One batch of remembered moments, and what came after each."""
        terminal, over = moments[:, -3] > 0, moments[:, -2] > 0
        known = terminal | ~over  # time ran out on the rest, so their sequel was never lived
        if not known.any():
            return
        moments, after, terminal = moments[known], after[known], terminal[known]
        rows = np.arange(len(moments))
        sequel = self._scene(after, seeing)
        best = self.cortex.sweeps(*sequel).output.argmax(axis=1)
        future = judge.sweeps(*sequel).output[rows, best]
        aim = moments[:, -4] + self.gamma * ~terminal * future
        seen = self.cortex.sweeps(*self._scene(moments, seeing))
        did = moments[:, -5].astype(int)
        signals = np.zeros_like(seen.output)
        signals[rows, did] = np.clip(aim - seen.output[rows, did], -LIMIT, LIMIT)
        self.replay.learn(seen, signals)
