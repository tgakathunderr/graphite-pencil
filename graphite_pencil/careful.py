"""Learning on the job without paying for it all day long.

A brain learns by trying things, and trying costs money. Here it makes its best guess most
of the time and only tries things, and learns from them, in some blocks of decisions."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

SHARE, BLOCK = 0.25, 12  # of the blocks are spent learning; decisions in a block


class Careful:
    """A hand that learns in only a ``share`` of its blocks."""

    def __init__(self, hand, share: float = SHARE, block: int = BLOCK, seed: int = 0) -> None:
        if not 0.0 <= share <= 1.0 or block < 1:
            raise ValueError("share must lie between 0 and 1, and a block needs a decision")
        self.hand, self.share, self.block = hand, share, block
        self.rng, self.count, self.trying = np.random.default_rng(seed), 0, False

    def act(self, readings: Sequence[float], reward: float = 0.0, learn: bool = True) -> int:
        if self.count % self.block == 0:
            self.trying = bool(self.rng.random() < self.share)
        self.count += 1
        return self.hand.act(readings, reward, learn and self.trying)

    def end(self, readings: Optional[Sequence[float]] = None, reward: float = 0.0,
            final: bool = False, learn: bool = True) -> None:
        self.hand.end(readings, reward, final, learn and self.trying)
        self.count = 0
