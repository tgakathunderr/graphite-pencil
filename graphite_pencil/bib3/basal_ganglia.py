"""Basal ganglia: learning what to do from one broadcast dopamine signal.

A three-factor rule. Relaxation in the cortex leaves a tag on each synapse
that took part in a choice; tags fade with time (eligibility traces); and a
single scalar, the temporal-difference error, turns the tags into weight
changes. The size of each step is bounded so that one surprise cannot
overshoot its own target (Elsayed, Vasan & Mahmood 2024). Learning happens at
every tick, on the current experience only.

A critic pathway learns how good the moment is; an actor pathway learns what
to do. Both hear the same dopamine. While dopamine fires, the actor also leaks
back towards indifference on the action it just took, which keeps preferences
self-limiting: without the leak, dopamine pushes it forever and it stalls on
worlds that need fine distinctions. A quiet world causes no leak, so nothing
is forgotten just because nothing is happening.

The cortex has a critical period. Its synapses grow less plastic with age,
while the final synapses stay fully plastic. A young cortex learns fast, and a
mature one can no longer be knocked out of a skill by a few surprising moments.
Curiosity fades on the same clock, so a solved world is not disturbed for ever.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from graphite_pencil.bib3.motor import Choice, Motor, Move, policy
from graphite_pencil.bib3.cortex.pc import Activity, PredictiveCortex, Tags


@dataclass(frozen=True)
class GangliaConfig:
    gamma: float = 0.99
    trace_decay: float = 0.8
    rate: float = 1.0
    critic_caution: float = 2.0  # larger = smaller bounded steps
    actor_caution: float = 3.0
    leak: float = 0.5
    settling: float = 20_000.0  # ticks for cortical plasticity to halve
    curiosity: float = 0.03  # strength of novelty as a reward, at birth
    dopamine_gain: float = 1.0  # lesion: 0 silences the broadcast
    frozen_cortex: bool = False  # lesion: only the final synapses stay plastic


class RewardScale:
    """Scales reward by the running spread of the discounted return, so that
    dopamine has a common size in every world."""

    def __init__(self, gamma: float) -> None:
        self.gamma = gamma
        self.ret = 0.0
        self.n = 0
        self.mean = 0.0
        self.m2 = 0.0

    def __call__(self, reward: float, over: bool) -> float:
        self.ret = self.gamma * self.ret + reward
        self.n += 1
        delta = self.ret - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (self.ret - self.mean)
        if over:
            self.ret = 0.0
        std = np.sqrt(self.m2 / (self.n - 1)) if self.n > 1 else 0.0
        return reward / std if std > 1e-8 else reward


FORGETTING = 0.01  # how fast synapses fade, relative to each step


def _change(step: float, dopamine: float, trace: np.ndarray, correction: float,
            tag: np.ndarray) -> np.ndarray:
    """step * (dopamine * trace + correction * tag), worked out in place."""
    change = dopamine * trace
    if correction:
        change += correction * tag
    change *= step
    return change


class Plasticity:
    """Eligibility traces and bounded dopamine-gated updates for one pathway."""

    def __init__(self, cortex: PredictiveCortex, fade: float, rate: float, caution: float,
                 frozen: bool, settling: float = 20_000.0) -> None:
        self.cortex = cortex
        self.fade = fade
        self.rate = rate
        self.caution = caution
        self.frozen = frozen
        self.settling = settling
        self.ticks = 0  # the brain's age; an episode ending does not reset it
        self.reset()

    def reset(self) -> None:
        self.w_traces = [np.zeros_like(w) for w in self.cortex.weights]
        self.b_traces = [np.zeros_like(b) for b in self.cortex.biases]

    def _plastic(self, tags: Tags) -> Tags:
        if not self.frozen:
            return tags
        silent = [np.zeros_like(w) for w in tags.weights[:-1]]
        return Tags(silent + tags.weights[-1:],
                    [np.zeros_like(b) for b in tags.biases[:-1]] + tags.biases[-1:])

    def apply(self, activity: Activity, signal: np.ndarray, dopamine: float,
              correction: float = 0.0) -> None:
        """Dopamine acts on the fading traces; ``correction`` acts on this
        tick's tags alone."""
        tags = self._plastic(self.cortex.tags(activity, signal))
        for trace, tag in zip(self.w_traces + self.b_traces, tags.weights + tags.biases):
            trace *= self.fade
            trace += tag
        spread = sum(float(np.abs(t).sum()) for t in self.w_traces + self.b_traces)
        surprise = max(abs(dopamine) + abs(correction), 1.0)
        step = self.rate / max(self.rate * self.caution * surprise * spread, 1.0)
        self.ticks += 1
        self.cortex.core.ticks += 1
        steps = self._layer_steps(step)
        self.cortex.adjust(
            [_change(s, dopamine, t, correction, g)
             for t, g, s in zip(self.w_traces, tags.weights, steps)],
            [_change(s, dopamine, t, correction, g)
             for t, g, s in zip(self.b_traces, tags.biases, steps)],
            self._forgetting(steps, min(abs(dopamine) + abs(correction), 1.0)))

    def _forgetting(self, steps: List[float], activity: float) -> List[float]:
        """Synapses fade only when plasticity is active, and never if frozen."""
        fades = [FORGETTING * s * activity for s in steps]
        return [0.0] * (len(fades) - 1) + fades[-1:] if self.frozen else fades

    def _layer_steps(self, step: float) -> List[float]:
        """Every layer but the last settles with age. New input wiring is
        young, however old the core it joins."""
        wiring = step / (1.0 + self.ticks / self.settling)
        core = step / (1.0 + self.cortex.core.ticks / self.settling)
        return [wiring] + [core] * (len(self.cortex.weights) - 2) + [step]


class BasalGanglia:
    def __init__(self, actor: PredictiveCortex, critic: PredictiveCortex,
                 cfg: GangliaConfig, motor: Motor = Choice()) -> None:
        self.cfg = cfg
        self.motor = motor
        self.scale = RewardScale(cfg.gamma)
        self.felt = 0.0  # the last reward as dopamine heard it
        fade = cfg.gamma * cfg.trace_decay
        self.actor = Plasticity(actor, fade, cfg.rate, cfg.actor_caution, cfg.frozen_cortex,
                                cfg.settling)
        self.critic = Plasticity(critic, fade, cfg.rate, cfg.critic_caution, cfg.frozen_cortex,
                                 cfg.settling)

    def wonder(self, novelty: float) -> float:
        """What novelty is worth as reward at this age."""
        return self.cfg.curiosity * novelty / (1.0 + self.actor.ticks / self.cfg.settling)

    def reinforce(self, before: Tuple[Activity, Activity], action: Move, reward: float,
                  after_value: float, terminal: bool, over: bool, novelty: float = 0.0) -> float:
        """One tick of learning. Returns the dopamine signal."""
        acted, valued = before
        self.felt = self.scale(reward, over) + self.wonder(novelty)
        dopamine = self._dopamine(valued, self.felt, after_value, terminal)
        self._teach(acted, valued, action, dopamine)
        if over:
            self.critic.reset()
            self.actor.reset()
        return dopamine

    def relive(self, before: Tuple[Activity, Activity], action: Move, felt: float,
               after_value: float, terminal: bool, kinship: float) -> float:
        """A remembered moment lived again in sleep. The reward is the one felt then; the
        surprise is today's, because the critic judging it has learned since. A dream stands
        alone, carries no trace of the past, and does not bring the critical period nearer
        its end. The actor learns from it only as far as it would still act that way
        (``kinship``): what a different self did says little about what this one should do."""
        acted, valued = before
        ages = [(p.ticks, p.cortex.core.ticks) for p in (self.actor, self.critic)]
        dopamine = self._dopamine(valued, felt, after_value, terminal)
        self._teach(acted, valued, action, dopamine, kinship)
        for pathway, (age, core) in zip((self.actor, self.critic), ages):
            pathway.reset()
            pathway.ticks, pathway.cortex.core.ticks = age, core
        return dopamine

    def _dopamine(self, valued: Activity, felt: float, after_value: float,
                  terminal: bool) -> float:
        future = 0.0 if terminal else self.cfg.gamma * after_value
        return self.cfg.dopamine_gain * (felt + future - float(valued.output[0]))

    def _teach(self, acted: Activity, valued: Activity, action: Move, dopamine: float,
               share: float = 1.0) -> None:
        self.critic.apply(valued, np.ones(1), dopamine)
        chosen = self.motor.credit(acted.output, action)
        leak = self.cfg.leak * min(abs(dopamine), 1.0) * self.motor.strength(acted.output, action)
        self.actor.apply(acted, chosen, share * dopamine, -share * leak)
