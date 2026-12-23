"""Forecast: guessing what the senses will report next.

Prediction is what a predictive cortex is for, so this pathway needs no reward:
the next input is its own teacher, and the error of each guess is the only
signal. A short window of recent inputs, like signals still travelling along
nerves of different lengths, lets the guess depend on what came before, and
working memory reaches further back. Categorical senses are guessed as a
probability for each symbol, and real senses as values.

Steps here shrink with age and are not bounded the way dopamine steps are. That
bound keeps each update about the same size however small the error, which
protects against noisy reward but stops a predictor from ever settling.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional, Tuple

import numpy as np

from graphite_pencil.bib3.basal_ganglia import FORGETTING, policy
from graphite_pencil.bib3.context import Bound, Context, ContextConfig
from graphite_pencil.bib3.cortex.gain import WIDE, Replay
from graphite_pencil.bib3.cortex.pc import FAN_IN, Activity, Core, PredictiveCortex
from graphite_pencil.bib3.hippocampus import Hippocampus, HippocampusConfig

WIDE_STEP = 0.3  # steps on wide real senses, as a share of those taken one moment at a time
WIDE_KEPT = 16_384  # of wide moments, the most that a memory keeps, since each takes so much room
SEED_OFFSET = 1303  # own stream, so the forecast never disturbs the brain's choices


@dataclass(frozen=True)
class ForecastConfig:
    hidden: Tuple[int, ...] = (512,)
    rate: float = 0.003  # step size at birth
    settling: float = 50_000.0  # age at which the step has halved
    episodes: HippocampusConfig = field(default_factory=HippocampusConfig)
    spans: Tuple[int, ...] = (1, 2, 4, 8, 16)  # how far back each memory looks to recognise a moment
    context: ContextConfig = field(default_factory=ContextConfig)


class Forecast:
    def __init__(self, size: int, memory: int, seed: int, cfg: ForecastConfig,
                 categorical: bool = True, held: int = 0, core: Optional[Core] = None) -> None:
        self.size = size
        self.categorical = categorical
        self.read = policy if categorical else (lambda output: output)
        self.cfg = cfg
        rng = np.random.default_rng(seed + SEED_OFFSET)
        # A neuron hears only so many synapses, so very wide senses are seen and recalled
        # over a shorter past: fewer moments in the window, and only the shortest memories.
        memory = max(1, min(memory, FAN_IN // size))
        self.spans = cfg.spans[:max(1, min(len(cfg.spans), FAN_IN // (2 * (size + 1))))]
        # Each memory answers twice (recent and lasting): what it recalls and how familiar.
        recalled = len(self.spans) * 2 * (size + 1)
        # What was last expected in this context and how familiar it feels reach the output
        # directly, with a copy for each symbol, so that what is recalled can mean different
        # things after different inputs. Only streams of symbols have a context so far:
        # with real senses it only added noise.
        self.placed = categorical and cfg.context.width > 0
        returned = size + 1 + size * size if self.placed else 0
        self.cortex = PredictiveCortex(size * memory + held + recalled, cfg.hidden, size, rng,
                                       core=core, aside=returned)
        self.together = Replay(self.cortex, cfg.rate) if size > WIDE and not categorical else None
        # A short look back is often matched but vague; a long one is rarely matched but exact.
        kept = cfg.episodes if size <= WIDE else replace(
            cfg.episodes, slots=min(cfg.episodes.slots, WIDE_KEPT))
        self.episodes = [Hippocampus(size * span, size, seed + i, kept)
                         for i, span in enumerate(self.spans)]
        self.context = Context(size, seed, cfg.context)
        self.bound = Bound(size, cfg.context)
        self.seen = size * memory  # how much of the past the cortex itself is shown
        self.past = np.zeros(size * max(memory, *self.spans))
        self.ticks = 0  # the forecast's age; an episode ending does not reset it
        self.guess: Optional[Activity] = None

    def step_size(self) -> float:
        return self.cfg.rate / (1.0 + self.ticks / self.cfg.settling)

    def _learn(self, x: np.ndarray) -> None:
        self.ticks += 1
        step = self.step_size()
        miss = x - self.read(self.guess.output)
        if self.together:
            self.together.rate = step * WIDE_STEP
            self.together.live(self.guess, miss)
        else:
            self.cortex.learn(self.guess, miss, step, FORGETTING * step)

    def miss(self, x: np.ndarray) -> float:
        """How wrong the last guess was about this input."""
        if self.guess is None:
            return 0.0
        guess = self.read(self.guess.output)
        if self.categorical:
            return -float(np.log(max(float(guess @ x), 1e-12)))
        return float(np.mean((x - guess) ** 2))

    def sense(self, x: np.ndarray, learn: bool, held: np.ndarray = np.zeros(0)) -> None:
        """Learn from how the last guess turned out, then guess again."""
        if self.guess is not None:
            for span, memory in zip(self.spans, self.episodes):
                memory.store(self.past[:self.size * span], x, lasting=learn)
            if learn:
                self._learn(x)
        self.past = np.concatenate([x, self.past[:-self.size]])
        remembered = [memory.recall(self.past[:self.size * span])
                      for span, memory in zip(self.spans, self.episodes)]
        self.guess = self.cortex.sweep(np.concatenate([self.window, held, *remembered]),
                                       self._returned(x, learn))
        if self.placed:
            self.bound.bind(self.context.place, self.guess.output - self.guess.output.mean())

    def _returned(self, x: np.ndarray, learn: bool) -> np.ndarray:
        """What was last expected in the context this input leads to."""
        if not self.placed:
            return np.zeros(0)
        returned, familiar = self.bound.recall(self.context.sense(x, learn))
        return np.concatenate([returned, [familiar], np.outer(x, returned).ravel()])

    @property
    def window(self) -> np.ndarray:
        return self.past[:self.seen]

    def expected(self) -> np.ndarray:
        return self.read(self.guess.output)

    def wake(self) -> None:
        """Let go of moments lived but not yet learned: they belong to another self."""
        if self.together:
            self.together.waiting = []

    def rest(self) -> None:
        self.past = np.zeros_like(self.past)
        self.guess = None
        for memory in self.episodes:
            memory.rest()
