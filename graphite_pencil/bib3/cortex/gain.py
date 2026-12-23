"""Gain control: every neuron brings what reaches it to a common size.

A neuron cannot know in advance how large its teaching signal will be, or how
strongly the neurons it hears will fire. So it keeps track of what is usual and
answers to what is large *for it*, the way sensory neurons adapt to the light
they are in. A faint signal then teaches as well as a strong one, and an input
that rarely fires is heard when it does.

What is usual is kept by each neuron for itself. A synapse keeps nothing: its
change is still just the post-synaptic signal times the pre-synaptic rate.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from graphite_pencil.bib3.cortex.pc import Activity, PredictiveCortex

RENEW = 0.001  # how fast what is usual follows what is
FAINT = 1e-8  # a signal fainter than this teaches nothing
WIDE = 256  # senses beyond this many are learned a few moments at a time
GATHER = 8  # moments that wait to be learned together when there are very many synapses
LOUD = 10.0  # times its usual beyond which a neuron says no more: it saturates
HUSH = 1e-3  # an input that usually fires less than this is hardly heard


class Gain:
    """What is usual for each neuron of a layer, over the moments it has met."""

    def __init__(self, size: int, floor: float = FAINT) -> None:
        self.floor = floor
        self.power = np.zeros(size)
        self.met = 0

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """Values at their common size, one moment per row. What is usual learns from them."""
        self.met += 1
        self.power += RENEW * ((values ** 2).mean(axis=0) - self.power)
        usual = np.sqrt(self.power / (1.0 - (1.0 - RENEW) ** self.met))
        return np.clip(values / (usual + self.floor), -LOUD, LOUD)


class Replay:
    """Learning from many remembered moments at once. Replay runs through a whole batch
    of them in the time it takes to live one, and each synapse changes by what they say
    on average."""

    def __init__(self, cortex: PredictiveCortex, rate: float) -> None:
        self.cortex, self.rate = cortex, rate
        self.heard: List[Gain] = [Gain(w.shape[1], HUSH) for w in cortex.weights]
        self.taught: List[Gain] = [Gain(w.shape[0]) for w in cortex.weights]
        self.waiting: List[Tuple[Activity, np.ndarray]] = []  # moments lived but not yet learned

    def learn(self, seen: Activity, signals: np.ndarray) -> None:
        """``signals`` is which way each moment says its output should move. Nothing fades
        here as it does in waking: what a batch says is already an average."""
        share = self.rate / len(signals)
        errors = [gain(e) for gain, e in zip(self.taught, self.cortex.credits(seen, signals))]
        rates = [gain(r) for gain, r in zip(self.heard, [*seen.rates[:-1], seen.reading])]
        self.cortex.adjust([share * (e.T @ r) for e, r in zip(errors, rates)],
                           [share * e.sum(axis=0) for e in errors], [0.0] * len(errors))

    def live(self, activity: Activity, signal: np.ndarray) -> None:
        """One moment as it is lived. Visiting every synapse is what takes time when there
        are very many, so moments wait until there are a few and are learned together."""
        self.waiting.append((activity, signal))
        if len(self.waiting) < GATHER:
            return
        seen = [activity for activity, _ in self.waiting]
        signals = np.array([signal for _, signal in self.waiting])
        self.waiting = []
        self.learn(Activity([np.array(layer) for layer in zip(*(a.rates for a in seen))],
                            [np.array(layer) for layer in zip(*(a.drives for a in seen))],
                            np.array([a.output for a in seen]), np.array([a.reading for a in seen])),
                   signals)
