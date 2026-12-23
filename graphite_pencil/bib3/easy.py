"""The brain on your own data, in a few lines.

    from graphite_pencil.bib3.easy import Symbols, Series, Agent

    reader = Symbols("abcdefghijklmnopqrstuvwxyz .")  # any alphabet, or a list of tokens
    reader.read("the cat sat on the mat. ")          # it learns as it reads
    reader.odds()                                     # {symbol: chance} for what comes next
    reader.write(40, start="the ")                    # it carries on in its own words

    series = Series(3)                                # vectors of three real values
    series.learn([0.1, 2.0, -1.0])
    series.next()                                     # what it expects to see next

    agent = Agent(senses=4, actions=2)                # or continuous=True for a vector
    action = agent.act(observation, reward)           # every moment, with the last reward
    agent.end(observation, reward, final=True)        # when an episode ends, if it ever does

Each of these grows its own brain. To give one brain several bodies, so that what
it learns in one carries to the others, make them from one ``Mind``:

    mind = Mind()
    reader, agent = mind.symbols("abc"), mind.agent(senses=4, actions=2)

The brain never stops learning unless told to (``learn=False``), it needs no
epochs or batches, and ``save`` and ``load`` keep everything it has become.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Union

import numpy as np

from graphite_pencil.bib3.brain import BIB, Brain, BrainConfig, Move

HEAT = 0.8  # when writing, below 1 prefers the likelier symbols


@dataclass(frozen=True)
class Nerves:
    size: int
    kind: str = "real"  # or "categorical"
    intero: int = 0  # trailing channels that carry the body's own state


@dataclass(frozen=True)
class Muscles:
    size: int
    kind: str = "discrete"  # or "continuous"


class Mind:
    """One brain that can be given any number of bodies."""

    def __init__(self, cfg: BrainConfig = BrainConfig(), seed: int = 0) -> None:
        self.brain = BIB(cfg)
        self.seed = seed

    def _grow(self, nerves: Nerves, muscles: Muscles) -> Brain:
        self.seed += 1
        return self.brain.plug(nerves, muscles, self.seed)

    def symbols(self, alphabet: Union[str, Sequence[str]]) -> "Symbols":
        return Symbols(alphabet, mind=self)

    def series(self, width: int) -> "Series":
        return Series(width, mind=self)

    def agent(self, senses: int, actions: int, continuous: bool = False) -> "Agent":
        return Agent(senses, actions, continuous, mind=self)


class _Body:
    def __init__(self, body: Brain) -> None:
        self.body = body

    def save(self, path: Union[str, Path]) -> None:
        self.body.save(path)

    def load(self, path: Union[str, Path]) -> None:
        self.body.load(path)

    def rest(self) -> None:
        """Say that what comes next does not follow from what came before."""
        self.body.tick(None, pause=True, learn=False)


class Symbols(_Body):
    """Reads a stream of symbols (letters, words, events) and guesses what comes next."""

    def __init__(self, alphabet: Union[str, Sequence[str]], mind: Optional[Mind] = None) -> None:
        self.alphabet: List[str] = list(alphabet)
        if len(set(self.alphabet)) != len(self.alphabet) or not self.alphabet:
            raise ValueError("the alphabet must be a non-empty list of different symbols")
        self.index: Dict[str, int] = {s: i for i, s in enumerate(self.alphabet)}
        super().__init__((mind or Mind())._grow(Nerves(len(self.alphabet), "categorical"),
                                                Muscles(1)))

    def _wire(self, symbol: str) -> np.ndarray:
        if symbol not in self.index:
            raise ValueError(f"{symbol!r} is not in the alphabet")
        return np.eye(len(self.alphabet))[self.index[symbol]]

    def read(self, symbols: Iterable[str], learn: bool = True) -> None:
        wires = [self._wire(s) for s in symbols]  # refuse a stray symbol before reading any
        for wire in wires:
            self.body.tick(wire, 0.0, learn)

    def odds(self) -> Dict[str, float]:
        chances = self.body.predict()
        return {s: float(chances[i]) for i, s in enumerate(self.alphabet)}

    def guess(self) -> str:
        return self.alphabet[int(np.argmax(self.body.predict()))]

    def write(self, length: int, start: Iterable[str] = (), heat: float = HEAT,
              seed: int = 0) -> List[str]:
        """Read ``start`` without learning, then carry on with its own guesses."""
        self.read(start, learn=False)
        rng, written = np.random.default_rng(seed), []
        for _ in range(length):
            odds = self.body.predict() ** (1.0 / heat)
            pick = int(rng.choice(len(odds), p=odds / odds.sum()))
            written.append(self.alphabet[pick])
            self.body.tick(np.eye(len(odds))[pick], 0.0, False)
        return "".join(written) if all(len(s) == 1 for s in written) else written


class Series(_Body):
    """Watches a stream of real-valued vectors and expects the next one."""

    def __init__(self, width: int, mind: Optional[Mind] = None) -> None:
        self.width = width
        super().__init__((mind or Mind())._grow(Nerves(width), Muscles(1)))

    def learn(self, values: Sequence[float], learn: bool = True) -> None:
        x = np.asarray(values, dtype=np.float64)
        if x.shape != (self.width,):
            raise ValueError(f"expected {self.width} values, got shape {x.shape}")
        self.body.tick(x, 0.0, learn)

    def next(self) -> np.ndarray:
        return np.asarray(self.body.predict(), dtype=np.float64)


class Agent(_Body):
    """Acts in any world that shows it numbers and pays it rewards. With ``continuous``
    it moves a vector of ``actions`` values, each meant to lie between -1 and 1 (while
    learning, a movement may stray past the limit: hold it there); scale them to the
    range your world uses."""

    def __init__(self, senses: int, actions: int, continuous: bool = False,
                 mind: Optional[Mind] = None) -> None:
        self.senses = senses
        muscles = Muscles(actions, "continuous" if continuous else "discrete")
        super().__init__((mind or Mind())._grow(Nerves(senses), muscles))

    def act(self, observation: Sequence[float], reward: float = 0.0, learn: bool = True) -> Move:
        """Sense this moment, feel the reward the last action earned, and choose."""
        return self.body.tick(self._checked(observation), float(reward), learn)

    def end(self, observation: Optional[Sequence[float]], reward: float = 0.0,
            final: bool = True, learn: bool = True) -> None:
        """Close an episode: ``final`` if nothing more could follow, False if time ran out."""
        seen = None if observation is None else self._checked(observation)
        self.body.tick(seen, float(reward), learn, pause=True, final=final)

    def _checked(self, observation: Sequence[float]) -> np.ndarray:
        x = np.asarray(observation, dtype=np.float64).reshape(-1)
        if x.shape != (self.senses,):
            raise ValueError(f"expected {self.senses} sensed values, got {x.size}")
        return x
