"""Drives: the brain's own source of motivation.

Interoceptive channels report body state, with 1.0 as the setpoint. Drive is
the squared distance from the setpoints; a fall in drive feels good and a rise
feels bad, whether or not the world pays any reward.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

GAIN = 10.0


def drive(vitals: np.ndarray) -> float:
    return float(np.sum((1.0 - np.clip(vitals, 0.0, 1.0)) ** 2))


class Drives:
    def __init__(self, intero: int) -> None:
        self.intero = intero
        self.last: Optional[float] = None

    def feel(self, obs: Optional[np.ndarray]) -> float:
        """Reward the body generates for itself at this tick."""
        if not self.intero or obs is None:
            return 0.0
        now = drive(np.asarray(obs, dtype=np.float64)[-self.intero:])
        relief = 0.0 if self.last is None else GAIN * (self.last - now)
        self.last = now
        return relief

    def rest(self) -> None:
        self.last = None


LINGER = 0.8  # how long a moment stays answerable for what life became after it


class Vitality:
    """A fast sense of how much life is left, worked out from the senses alone.

    Each further moment of life is worth a little in itself. Nothing says which
    senses are the body's own: a simple reading of all of them learns, moment by
    moment, how much life usually follows from here. What is felt is the surprise
    in that reading, so being restored feels good at once and the approach of the
    end feels bad long before it comes."""

    def __init__(self, size: int, will: float, gamma: float, rate: float) -> None:
        self.will, self.gamma, self.rate = will, gamma, rate
        self.reading = np.zeros(size + 1)
        self.trace = np.zeros(size + 1)
        self.left: Optional[float] = None  # life expected at the last moment

    def feel(self, x: Optional[np.ndarray], final: bool, learn: bool) -> float:
        """What this moment adds to how the brain feels. ``x`` is what is sensed now."""
        if not self.will or (x is None and not final):
            self.rest()
            return 0.0
        cue = None if final else np.append(x, 1.0)
        left = 0.0 if final else float(self.reading @ cue)
        if self.left is None or not self.rate:
            felt = 0.0 if final else self.will
        else:
            felt = (0.0 if final else self.will) + self.gamma * left - self.left
            if learn:
                self.reading += self.rate * felt * self.trace / (1.0 + self.trace @ self.trace)
        if final:
            self.rest()
        else:
            self.trace = self.gamma * LINGER * self.trace + cue
            self.left = left
        return felt

    def rest(self) -> None:
        self.trace[:] = 0.0
        self.left = None
