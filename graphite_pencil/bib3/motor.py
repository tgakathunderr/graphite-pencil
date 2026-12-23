"""Motor systems: turning cortical output into action, and action back into credit.

The basal ganglia reinforce whatever was just done, by the same rule for any
body. A motor system only says how output becomes an action, and which output
pattern to credit afterwards.
"""
from __future__ import annotations

from typing import List, Protocol, Union

import numpy as np

Move = Union[int, np.ndarray]
SPREAD = 0.3  # how widely continuous movements explore around the intended one
TRIED = 6  # movements imagined around the intended one


def policy(preferences: np.ndarray) -> np.ndarray:
    shifted = np.exp(preferences - preferences.max())
    return shifted / shifted.sum()


class Motor(Protocol):
    smooth: bool  # whether movements vary continuously, so that whole courses can be rehearsed

    def choose(self, output: np.ndarray, learn: bool, rng: np.random.Generator) -> Move:
        """The action for this output; exploring only while learning."""

    def credit(self, output: np.ndarray, action: Move) -> np.ndarray:
        """Which way to push the output to make this action more likely."""

    def strength(self, output: np.ndarray, action: Move) -> float:
        """How strongly the output favoured this action."""

    def likelihood(self, output: np.ndarray, action: Move) -> float:
        """How likely this output was to produce this action, as a logarithm."""

    def options(self, output: np.ndarray, rng: np.random.Generator) -> List[Move]:
        """Actions worth imagining from here."""

    def command(self, output: np.ndarray, action: Move) -> np.ndarray:
        """The copy of an action that is sent to the cerebellum."""

    def lean(self, output: np.ndarray, options: List[Move], worth: np.ndarray) -> np.ndarray:
        """The change in output that favours the options imagined to be worth most."""


class Choice:
    """One of a set of discrete actions."""

    smooth = False

    def choose(self, output: np.ndarray, learn: bool, rng: np.random.Generator) -> Move:
        return int(rng.choice(len(output), p=policy(output))) if learn else int(output.argmax())

    def credit(self, output: np.ndarray, action: Move) -> np.ndarray:
        return np.eye(len(output))[int(action)] - policy(output)

    def strength(self, output: np.ndarray, action: Move) -> float:
        return float(output[int(action)])

    def likelihood(self, output: np.ndarray, action: Move) -> float:
        return float(np.log(policy(output)[int(action)] + 1e-12))

    def options(self, output: np.ndarray, rng: np.random.Generator) -> List[Move]:
        return list(range(len(output)))

    def command(self, output: np.ndarray, action: Move) -> np.ndarray:
        return np.eye(len(output))[int(action)]

    def lean(self, output: np.ndarray, options: List[Move], worth: np.ndarray) -> np.ndarray:
        return worth - worth.mean()


class Movement:
    """A vector of continuous movements, each intended within reach (from -1 to 1). The
    cortex sends a drive, and a muscle turns it into a movement that saturates as the
    drive grows, so no drive, however strong, intends more than the body can do. While
    learning, the movement explores around the intended one, and the body holds what
    goes beyond its reach to its limit. Exploring is credited as it was sent, so the
    limit of reach biases no direction.

    Credit flows back to the drive only as far as the muscle still responds to it: a
    saturated drive can no longer change the movement, so it is hardly moved, and a
    drive cannot wander off where exploring makes no difference."""

    smooth = True
    REACH = 0.995  # the furthest a drive is asked to carry a movement towards the limit

    @staticmethod
    def _intended(output: np.ndarray) -> np.ndarray:
        return np.tanh(output)

    def intend(self, output: np.ndarray) -> np.ndarray:
        """The movement a drive intends."""
        return self._intended(output)

    def drive(self, movement: np.ndarray) -> np.ndarray:
        """The drive that intends a movement."""
        return np.arctanh(np.clip(movement, -self.REACH, self.REACH))

    def choose(self, output: np.ndarray, learn: bool, rng: np.random.Generator) -> Move:
        intended = self._intended(output)
        if not learn:
            return intended
        return intended + SPREAD * rng.normal(size=len(output))

    def _through(self, output: np.ndarray, push: np.ndarray) -> np.ndarray:
        """A push on the movement, as felt by the drive behind it."""
        return push * (1.0 - self._intended(output) ** 2)

    def credit(self, output: np.ndarray, action: Move) -> np.ndarray:
        return self._through(output, (np.asarray(action) - self._intended(output)) / SPREAD)

    def strength(self, output: np.ndarray, action: Move) -> float:
        return 0.0

    def likelihood(self, output: np.ndarray, action: Move) -> float:
        missed = np.asarray(action) - self._intended(output)
        return float(-np.sum(missed ** 2) / (2.0 * SPREAD ** 2))

    def options(self, output: np.ndarray, rng: np.random.Generator) -> List[Move]:
        intended = self._intended(output)
        return [intended] + [intended + SPREAD * rng.normal(size=len(output))
                             for _ in range(TRIED)]

    def command(self, output: np.ndarray, action: Move) -> np.ndarray:
        return np.asarray(action, dtype=np.float64)

    def lean(self, output: np.ndarray, options: List[Move], worth: np.ndarray) -> np.ndarray:
        """Towards each option by how much better than the rest it looks."""
        better = worth - worth.mean()
        intended = self._intended(output)
        push = sum(b * (np.asarray(o) - intended) for b, o in zip(better, options)) / SPREAD
        return self._through(output, push)


def motor_for(kind: str) -> Motor:
    return Movement() if kind == "continuous" else Choice()
