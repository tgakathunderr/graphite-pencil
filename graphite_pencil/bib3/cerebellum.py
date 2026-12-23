"""Cerebellum: a forward model of what the body's own actions lead to.

Given what is sensed and a copy of the motor command, it guesses how the senses
will change. A second pathway then judges that change: what reward it brings,
and whether it ends the episode. Reward is judged from where an action leads,
not from the action, because that is where reward lives in most worlds. What
really happens is the only teacher, so the cerebellum needs no reward to learn
and learns from every tick. Each action gates its own view of the senses, so
the same scene can lead to different places under different actions.

It also rehearses. A few remembered moments are gone over again on every tick,
which lets it learn a world from far less experience than living each moment
once would take. When the senses are few, each moment is learned as it is lived,
with one strong step. When they are very many, moments are gathered and learned
together with those rehearsed, under gain control, which is both quicker and, with
so many synapses to share what one moment says, surer.

The brain uses it to imagine: to try actions in its head before the body
commits to one.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from graphite_pencil.bib3.basal_ganglia import FORGETTING
from graphite_pencil.bib3.cortex.gain import GATHER, WIDE, Replay
from graphite_pencil.bib3.cortex.pc import FAN_IN, PredictiveCortex

SEED_OFFSET = 4409
OUTCOMES = 2  # reward and ending


@dataclass(frozen=True)
class CerebellumConfig:
    hidden: Tuple[int, ...] = (256,)
    rate: float = 0.3  # share of each miss corrected at birth
    settling: float = 250_000.0  # lessons, lived or rehearsed, before the step has halved
    doubt: float = 0.999  # how slowly trust in the model follows its recent errors
    kept: int = 20_000  # moments remembered for rehearsal, oldest forgotten first
    rehearsals: int = 4  # remembered moments gone over again on each tick; lesion: 0
    batch_rate: float = 0.003  # step of one batch at birth
    batch_settling: float = 2_000.0  # batches before that step has halved
    adaptive: float = 1_000.0  # ticks for which a large reward sets the scale rewards are judged on; 0: none


class Range:
    """The size of the largest rewards met lately, fading as they pass from memory.
    Rewards are judged against it, so faint rewards are learned as well as strong ones.
    Judging against their usual size instead would turn each rare reward into a
    surprise many times too large."""

    def __init__(self, life: float) -> None:
        self.life = life  # ticks for which a reward is remembered as the largest; 0: none
        self.peak = 0.0

    def __call__(self, reward: float) -> float:
        """A reward on a scale that it also adjusts."""
        if self.life:
            self.peak = max(abs(reward), self.peak * (1.0 - 1.0 / self.life))
        return self.read(reward)

    def read(self, reward: float) -> float:
        return reward / self.peak if self.life and self.peak > 0 else reward

    def felt(self, judged):
        """A judged reward back on the scale it was felt."""
        return judged * self.peak if self.life and self.peak > 0 else judged


@dataclass
class Imagined:
    """What the cerebellum expects an action to lead to."""

    senses: np.ndarray
    reward: float
    ending: float  # how likely the episode is to end, 0 to 1


class Rehearsal:
    """A ring of recent moments: the scene, the command, and how it turned out."""

    def __init__(self, slots: int, width: int) -> None:
        self.moments = np.zeros((slots, width), dtype=np.float32)
        self.count = 0

    def keep(self, moment: np.ndarray) -> None:
        self.moments[self.count % len(self.moments)] = moment
        self.count += 1

    def recall(self, rng: np.random.Generator) -> np.ndarray:
        return self.moments[int(rng.integers(min(self.count, len(self.moments))))].astype(
            np.float64)


    def latest(self, rng: np.random.Generator, fresh: int, others: int) -> np.ndarray:
        """The latest moments, then others remembered at random, one per row."""
        slots = np.concatenate([self.count - 1 - np.arange(fresh),
                                rng.integers(min(self.count, len(self.moments)), size=others)])
        return self.moments[slots % len(self.moments)].astype(np.float64)


class Cerebellum:
    def __init__(self, size: int, command: int, seed: int, cfg: CerebellumConfig) -> None:
        self.size, self.command, self.cfg = size, command, cfg
        rng = np.random.default_rng(seed + SEED_OFFSET)
        # Each action gets its own copy of the senses, so what follows can depend on both,
        # unless the senses are too wide for a neuron to hear that many copies.
        self.gated = size + command + size * command <= FAN_IN
        view = size + command + (size * command if self.gated else 0)
        self.cortex = PredictiveCortex(view, cfg.hidden, size, rng)
        self.judge = PredictiveCortex(2 * size, cfg.hidden, OUTCOMES, rng)
        self.memory = Rehearsal(cfg.kept, 2 * size + command + OUTCOMES)
        self.rng = rng
        self.wide = size > WIDE
        self.replays = [Replay(c, cfg.batch_rate) for c in (self.cortex, self.judge)] if self.wide else []
        # Rewards are judged on the scale of those met lately, so faint ones are learned too.
        self.scale = Range(cfg.adaptive)
        self.ticks = 0  # lessons taken, lived or rehearsed
        self.missed = 0.0  # recent size of its misses
        self.moved = 0.0  # recent size of the real changes it had to guess

    def _view(self, x: np.ndarray, command: np.ndarray) -> np.ndarray:
        if not self.gated:
            return np.concatenate([x, command])
        return np.concatenate([x, command, np.outer(command, x).ravel()])

    def imagine(self, x: np.ndarray, command: np.ndarray) -> Imagined:
        """The senses are guessed as a change from now, since most of a scene stays put."""
        change = self.cortex.sweep(self._view(x, command)).output
        reward, ending = self.judge.sweep(np.concatenate([x, change])).output
        return Imagined(x + change, self.scale.felt(reward), float(np.clip(ending, 0.0, 1.0)))

    def fan(self, xs: np.ndarray, commands: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Imagine many actions from many scenes in one go. ``xs`` holds one scene per row
        and ``commands`` the commands to try from each, as (scene, option, command).
        Returns the senses, reward and ending expected of every option."""
        n, m = self.size, self.command
        scenes, tried = commands.shape[:2]
        entry, bias = self.cortex.weights[0], self.cortex.biases[0]
        seen = xs @ entry[:, :n].T  # what every action sees of each scene
        drives = seen[:, None, :] + commands @ entry[:, n:n + m].T + bias
        if self.gated:
            gated = np.stack([xs @ entry[:, n + m + j * n:n + m + (j + 1) * n].T for j in range(m)])
            drives = drives + np.einsum("bkj,jbh->bkh", commands, gated)
        change = self.cortex.finish(drives.reshape(scenes * tried, -1))
        before = np.repeat(xs, tried, axis=0)
        outcome = self.judge.many(np.hstack([before, change]))
        return ((before + change).reshape(scenes, tried, n), self.scale.felt(outcome[:, 0]).reshape(scenes, tried),
                np.clip(outcome[:, 1], 0.0, 1.0).reshape(scenes, tried))

    def _step(self, reading: np.ndarray) -> float:
        """The step is shared out over the neurons that are firing, so a wide layer is as
        steady as a narrow one."""
        active = float(reading @ reading) + 1.0
        return self.cfg.rate / (active * (1.0 + self.ticks / self.cfg.settling))

    def _teach(self, x: np.ndarray, command: np.ndarray, change: np.ndarray,
               outcome: np.ndarray) -> np.ndarray:
        """One lesson for both pathways. Returns how the guess of the senses missed."""
        self.ticks += 1
        guess = self.cortex.sweep(self._view(x, command))
        miss = change - guess.output
        step = self._step(guess.reading)
        self.cortex.learn(guess, miss, step, FORGETTING * step)
        judged = self.judge.sweep(np.concatenate([x, change]))
        step = self._step(judged.reading)
        aim = np.array([self.scale.read(float(outcome[0])), outcome[1]])
        self.judge.learn(judged, aim - judged.output, step, FORGETTING * step)
        return miss

    def _rehearse(self) -> None:
        n, m = self.size, self.command
        moment = self.memory.recall(self.rng)
        self._teach(moment[:n], moment[n:n + m], moment[n + m:2 * n + m], moment[-OUTCOMES:])

    def learn(self, x: np.ndarray, command: np.ndarray, after: np.ndarray, reward: float,
              ended: bool) -> None:
        """Compare the guess for the last action with what really followed, then rehearse."""
        change, outcome = after - x, np.array([reward, float(ended)])
        self.scale(reward)
        if self.wide:
            self.memory.keep(np.concatenate([x, command, change, outcome]))
            if self.memory.count % GATHER == 0:
                self._learn_together()
            return
        self._weigh(self._teach(x, command, change, outcome), change)
        self.memory.keep(np.concatenate([x, command, change, outcome]))
        for _ in range(self.cfg.rehearsals):
            self._rehearse()

    def _weigh(self, miss: np.ndarray, change: np.ndarray) -> None:
        """Trust is earned on fresh experience only: rehearsed moments are already half known."""
        keep = self.cfg.doubt
        self.missed = keep * self.missed + (1.0 - keep) * float(miss @ miss)
        self.moved = keep * self.moved + (1.0 - keep) * float(change @ change)

    def _learn_together(self) -> None:
        """The moments just lived, and others rehearsed with them, are learned as one batch."""
        n, m = self.size, self.command
        moments = self.memory.latest(self.rng, GATHER, GATHER * self.cfg.rehearsals)
        xs, commands, changes = moments[:, :n], moments[:, n:n + m], moments[:, n + m:2 * n + m]
        self.ticks += len(moments)
        for replay in self.replays:
            replay.rate = self.cfg.batch_rate / (
                1.0 + self.memory.count / GATHER / self.cfg.batch_settling)
        views = np.hstack([xs, commands])
        if self.gated:
            gated = np.einsum("bj,bi->bji", commands, xs).reshape(len(xs), -1)
            views = np.hstack([views, gated])
        guess = self.cortex.sweeps(views)
        misses = changes - guess.output
        for miss, change in zip(misses[:GATHER], changes):
            self._weigh(miss, change)
        self.replays[0].learn(guess, misses)
        judged = self.judge.sweeps(np.hstack([xs, changes]))
        aims = np.column_stack([self.scale.read(moments[:, -2]), moments[:, -1]])
        self.replays[1].learn(judged, aims - judged.output)

    @property
    def trust(self) -> float:
        """How far imagination deserves a say: none while the model is no better than
        guessing that nothing changes."""
        if self.moved <= 0.0:  # nothing has yet been seen to change
            return 0.0
        return max(0.0, 1.0 - self.missed / self.moved)
