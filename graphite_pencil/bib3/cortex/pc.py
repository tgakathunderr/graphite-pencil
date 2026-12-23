"""Cortex: a deep stream of neurons that learns with local rules only.

Activity flows up a stream: each layer adds what it computes to what arrived
from below, so depth does not wash the signal out. Errors flow down through
separate feedback synapses, never through the forward weights. A synapse's tag
is just (post-synaptic error) x (pre-synaptic rate).

Feedback synapses are born random and learn in two local ways (Akrout et al.
2019). Each joins the same two neurons as a forward synapse and sees the same
activity, so it changes by the same amount. And in a brief burst of noise each
tick, it learns from how its own two neurons fire together: the weight mirror.
Feedback comes to resemble the forward weights without either reading the
other, so credit is an estimate that improves with experience, not backprop's
exact gradient. ``tests/test_oai.py`` holds that line.
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

FAN_IN = 2048  # most synapses one neuron receives; very wide senses are kept with less history
QUIET = 0.25  # below this share of inputs firing, only the synapses of those that fire are visited


@dataclass
class Activity:
    """Neural state after one bottom-up sweep."""

    rates: List[np.ndarray]  # stream after each layer, input first
    drives: List[np.ndarray]  # bottom-up input to each hidden layer
    output: np.ndarray
    reading: np.ndarray  # everything the output layer listens to


@dataclass
class Tags:
    """Per-synapse credit left behind by one downward pass."""

    weights: List[np.ndarray]
    biases: List[np.ndarray]


@dataclass
class Core:
    """The layers between senses and muscles. They belong to the brain, not to
    a body, so every body it is plugged into uses and changes the same ones."""

    weights: List[np.ndarray]
    biases: List[np.ndarray]
    feedback: List[np.ndarray]
    ticks: int = 0  # the core's age, across all bodies


class PredictiveCortex:
    NORM_EPS = 1e-5
    LEAK = 0.01
    MIRROR = 0.384  # share of feedback renewed by noise per tick, times the width below (0.003 at 128)
    BURST = 16  # ticks between noise bursts
    YOUTH = 300  # young feedback moves faster, but never by more than 1 / YOUTH

    def __init__(self, inputs: int, hidden: Sequence[int], outputs: int,
                 rng: np.random.Generator, sparsity: float = 0.9,
                 empty_input: bool = False, core: Optional[Core] = None,
                 aside: int = 0) -> None:
        """``empty_input`` starts with no synapses from the senses, so that
        wiring grows from experience. Layer normalisation magnifies tiny
        weights, which makes that layer very plastic at first and steadier as
        it grows. ``core`` joins this cortex to layers another body already
        uses. ``aside`` is a separate input that reaches only the output layer,
        with no synapses at birth, so that it cannot disturb the stream below
        and gains a voice only where it proves useful."""
        if len(set(hidden)) != 1:
            raise ValueError("every hidden layer of the stream must have the same width")
        sizes = [inputs, *hidden, outputs]
        weights = [self._sparse(n_out, n_in, sparsity, rng)
                   for n_in, n_out in zip(sizes, sizes[1:])]
        if empty_input:
            weights[0] = np.zeros_like(weights[0])
        biases = [np.zeros(n) for n in sizes[1:]]
        feedback = [self._wires(n_in, n_out, rng) for n_in, n_out in zip(sizes[1:], sizes[2:])]
        weights[-1] = np.hstack([weights[-1], np.zeros((outputs, aside))])
        self.core = core or Core(weights[1:-1], biases[1:-1], feedback[:-1])
        self._ends = [weights[0], weights[-1]]
        self._end_biases = [biases[0], biases[-1]]
        self._top_feedback = feedback[-1]
        self.gain = 1.0 / np.sqrt(len(hidden))  # keeps the stream's size steady with depth
        self.noise = np.random.default_rng(int(rng.integers(2**31)))
        self.ticks = 0
        self.fading = [1.0] * len(weights)

    @staticmethod
    def _sparse(n_out: int, n_in: int, sparsity: float, rng: np.random.Generator) -> np.ndarray:
        """Sparse start: each unit listens to a random few of its inputs."""
        bound = 1.0 / np.sqrt(n_in)
        w = rng.uniform(-bound, bound, (n_out, n_in))
        silent = min(int(round(sparsity * n_in)), n_in - 1)  # always keep one input
        for row in w:
            row[rng.permutation(n_in)[:silent]] = 0.0
        return w

    @staticmethod
    def _wires(n_below: int, n_above: int, rng: np.random.Generator) -> np.ndarray:
        """Feedback synapses start random, unrelated to the forward ones."""
        bound = 1.0 / np.sqrt(n_above)
        return rng.uniform(-bound, bound, (n_below, n_above))

    @property
    def weights(self) -> List[np.ndarray]:
        return [self._ends[0], *self.core.weights, self._ends[1]]

    @weights.setter
    def weights(self, layers: List[np.ndarray]) -> None:
        self._ends = [layers[0], layers[-1]]
        self.core.weights = layers[1:-1]

    @property
    def biases(self) -> List[np.ndarray]:
        return [self._end_biases[0], *self.core.biases, self._end_biases[1]]

    @biases.setter
    def biases(self, layers: List[np.ndarray]) -> None:
        self._end_biases = [layers[0], layers[-1]]
        self.core.biases = layers[1:-1]

    @property
    def feedback(self) -> List[np.ndarray]:
        """``feedback[i]`` carries errors from the layer above hidden layer ``i``."""
        return [*self.core.feedback, self._top_feedback]

    # --- neuron dynamics --------------------------------------------------
    def _rate(self, value: np.ndarray) -> np.ndarray:
        """Divisive normalisation across the layer, then a leaky threshold."""
        centred = value - value.mean()
        normed = centred / np.sqrt(centred.var() + self.NORM_EPS)
        return np.where(normed > 0, normed, self.LEAK * normed)

    def _rate_feedback(self, value: np.ndarray, signal: np.ndarray) -> np.ndarray:
        """How a top-down signal reaches ``value`` through ``_rate``. The mean
        and projection terms are lateral: they stay inside the layer."""
        centred = value - value.mean()
        scale = np.sqrt(centred.var() + self.NORM_EPS)
        normed = centred / scale
        through = signal * np.where(normed > 0, 1.0, self.LEAK)
        return (through - through.mean() - normed * (through * normed).mean()) / scale

    def sweep(self, x: np.ndarray, aside: np.ndarray = np.zeros(0)) -> Activity:
        weights, biases = self.weights, self.biases
        rates = [np.asarray(x, dtype=np.float64)]
        drives = [self._first(weights[0], rates[0]) + biases[0]]
        rates.append(self._rate(drives[0]))
        for w, b in zip(weights[1:-1], biases[1:-1]):
            drives.append(w @ rates[-1] + b)
            rates.append(rates[-1] + self.gain * self._rate(drives[-1]))
        reading = np.concatenate([rates[-1], aside])
        return Activity(rates, drives, weights[-1] @ reading + biases[-1], reading)

    @staticmethod
    def _firing(x: np.ndarray) -> Optional[np.ndarray]:
        """The inputs that fire, when few do; None when most do."""
        live = np.flatnonzero(x)
        return live if live.size < QUIET * x.size else None

    def _first(self, w: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Drive to the first layer. A silent input adds nothing, so it is skipped."""
        live = self._firing(x)
        return w @ x if live is None else w[:, live] @ x[live]

    def _rates(self, values: np.ndarray) -> np.ndarray:
        """``_rate`` for many moments at once, one per row."""
        centred = values - values.mean(axis=1, keepdims=True)
        normed = centred / np.sqrt(centred.var(axis=1, keepdims=True) + self.NORM_EPS)
        return np.where(normed > 0, normed, self.LEAK * normed)

    def _rates_feedback(self, values: np.ndarray, signals: np.ndarray) -> np.ndarray:
        """``_rate_feedback`` for many moments at once, one per row."""
        centred = values - values.mean(axis=1, keepdims=True)
        scale = np.sqrt(centred.var(axis=1, keepdims=True) + self.NORM_EPS)
        normed = centred / scale
        through = signals * np.where(normed > 0, 1.0, self.LEAK)
        return (through - through.mean(axis=1, keepdims=True)
                - normed * (through * normed).mean(axis=1, keepdims=True)) / scale

    def finish(self, drives: np.ndarray, aside: np.ndarray = np.zeros(0)) -> np.ndarray:
        """Outputs for many moments at once, given each one's drive to the first layer.
        The same sweep as ``sweep``, without the record that learning needs. ``aside`` is
        what every one of these moments also hears from outside the cortex."""
        weights, biases = self.weights, self.biases
        stream = self._rates(drives)
        for w, b in zip(weights[1:-1], biases[1:-1]):
            stream = stream + self.gain * self._rates(stream @ w.T + b)
        width = stream.shape[1]
        out = stream @ weights[-1][:, :width].T + biases[-1]
        return out + weights[-1][:, width:] @ aside if aside.size else out

    def many(self, xs: np.ndarray, aside: np.ndarray = np.zeros(0)) -> np.ndarray:
        """Outputs for many inputs at once, one per row."""
        return self.finish(xs @ self.weights[0].T + self.biases[0], aside)

    def sweeps(self, xs: np.ndarray, asides: np.ndarray = np.zeros((1, 0))) -> Activity:
        """``sweep`` for many moments at once, one per row."""
        weights, biases = self.weights, self.biases
        rates = [xs]
        drives = [xs @ weights[0].T + biases[0]]
        rates.append(self._rates(drives[0]))
        for w, b in zip(weights[1:-1], biases[1:-1]):
            drives.append(rates[-1] @ w.T + b)
            rates.append(rates[-1] + self.gain * self._rates(drives[-1]))
        reading = np.hstack([rates[-1], asides]) if asides.size else rates[-1]
        return Activity(rates, drives, reading @ weights[-1].T + biases[-1], reading)

    def credits(self, seen: Activity, signals: np.ndarray) -> List[np.ndarray]:
        """Each layer's error for many moments at once, one per row: the same errors that
        ``tags`` are made of, carried down by the same feedback synapses."""
        wires = self.feedback
        stream = signals @ wires[-1].T
        errors: List[np.ndarray] = [signals]
        for i in range(len(seen.drives) - 1, -1, -1):
            gain = self.gain if i else 1.0
            errors.insert(0, self._rates_feedback(seen.drives[i], gain * stream))
            if i:
                stream = stream + errors[0] @ wires[i - 1].T
        return errors

    def still(self) -> "PredictiveCortex":
        """This cortex as it stands now, to ask while the living one goes on changing. Good
        only for asking: it shares its feedback with the living one, so it must not learn."""
        now = copy(self)
        now.core = Core([w.copy() for w in self.core.weights], [b.copy() for b in self.core.biases],
                        self.core.feedback)
        now._ends = [w.copy() for w in self._ends]
        now._end_biases = [b.copy() for b in self._end_biases]
        return now

    def _errors(self, activity: Activity, signal: np.ndarray) -> List[np.ndarray]:
        """Each layer's error for a pattern of output nudges, carried down by
        the feedback synapses alone."""
        top = np.asarray(signal, dtype=np.float64)
        wires = self.feedback
        stream = wires[-1] @ top
        errors: List[np.ndarray] = [top]
        for i in range(len(activity.drives) - 1, -1, -1):
            gain = self.gain if i else 1.0
            errors.insert(0, self._rate_feedback(activity.drives[i], gain * stream))
            if i:
                stream = stream + wires[i - 1] @ errors[0]
        return errors

    def tags(self, activity: Activity, signal: np.ndarray) -> Tags:
        """Credit for a pattern of output nudges: each synapse is tagged with
        post-synaptic error x pre-synaptic rate."""
        errors = self._errors(activity, signal)
        rates = [*activity.rates[:-1], activity.reading]
        return Tags([np.outer(e, r) for e, r in zip(errors, rates)], errors)

    def learn(self, activity: Activity, signal: np.ndarray, step: float, forget: float) -> None:
        """One plain step along this moment's tags."""
        errors = [step * e for e in self._errors(activity, signal)]
        rates = [*activity.rates[:-1], activity.reading]
        live = self._firing(rates[0])
        first = None  # a synapse whose input was silent has a tag of zero, so it is left alone
        if live is not None:
            self.weights[0][:, live] += np.outer(errors[0], rates[0][live])
        else:
            first = np.outer(errors[0], rates[0])
        self.adjust([first, *(np.outer(e, r) for e, r in zip(errors[1:], rates[1:]))], errors,
                    [forget] * len(errors))

    def adjust(self, weights: List[Optional[np.ndarray]], biases: List[np.ndarray],
               forget: List[float]) -> None:
        """Apply synaptic changes. Each feedback synapse changes as its forward
        partner does. ``forget`` fades each layer's synapses a little, feedback
        with its forward partner; the fading builds up and is applied at the
        next noise burst. A first-layer change of None was already applied."""
        for i, (w, change) in enumerate(zip(self.weights, weights)):
            if change is not None:
                w += change
            self.fading[i] *= 1.0 - forget[i]
        for b, change in zip(self.biases, biases):
            b += change
        for wire, change in zip(self.feedback, weights[1:]):
            wire += change[:, :wire.shape[0]].T  # an aside input sends no errors back
        self.ticks += 1
        if self.ticks % self.BURST == 0:
            self._mirror()

    def _mirror(self) -> None:
        """A noise burst: neurons fire at random, and each feedback synapse moves
        towards how its two neurons fired together. A few bursts say little, and
        trusting them too much gives errors so large they wreck a deep stream.
        Each burst is a rough sample, and the wider the layer below the rougher it
        is, so a wide layer renews its feedback more slowly. That keeps feedback
        equally faithful at every width, and narrow feedback quick to follow."""
        youth = 1.0 / (self.ticks + self.YOUTH)
        for w, fade in zip(self.weights, self.fading):
            if fade != 1.0:
                w *= fade
        for wire, fade in zip(self.feedback, self.fading[1:]):
            if fade != 1.0:
                wire *= fade
        self.fading = [1.0] * len(self.fading)
        for wire, w in zip(self.feedback, self.weights[1:]):
            stream = wire.shape[0]
            share = 1.0 - (1.0 - max(self.MIRROR / stream, youth)) ** self.BURST
            below = self.noise.normal(size=(self.BURST, stream))
            fired = below @ w[:, :stream].T
            wire *= 1.0 - share
            wire += (share / self.BURST) * (below.T @ fired)
