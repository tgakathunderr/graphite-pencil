"""Standing: a voice inside the brain has to earn its say.

Several parts of the brain advise what to do, and any of them can be wrong about
the world it finds itself in. So advice is heard only as far as dopamine has borne
it out. Each time the body acts, the voice has already said whether that action was
better or worse than the rest, and dopamine then says how it really went. A voice's
standing is how much real surprise each unit of its promises has brought, so one
that promises at random is not heard at all.
"""
from __future__ import annotations

import numpy as np

DOUBT = 0.999  # how slowly standing follows the recent record


class Standing:
    def __init__(self, doubt: float = DOUBT) -> None:
        self.doubt = doubt
        self.advice = np.zeros(0)  # the latest advice, before any scaling
        self.promised = 0.0  # the advantage it gave the action the body then took
        self.kept = 0.0  # recent promise x the dopamine that followed
        self.said = 0.0  # recent size of the promises

    def wake(self) -> None:
        """Let go of advice given in another life."""
        self.advice, self.promised = np.zeros(0), 0.0

    def commit(self, credit: np.ndarray) -> None:
        """Note what was promised for the action the body is now taking. ``credit`` is the
        push on the output that makes that action more likely."""
        self.promised = float(self.advice @ credit) if self.advice.size else 0.0

    def check(self, dopamine: float) -> None:
        """Hold the last promise against the dopamine that really came."""
        self.kept = self.doubt * self.kept + (1.0 - self.doubt) * self.promised * dopamine
        self.said = self.doubt * self.said + (1.0 - self.doubt) * self.promised ** 2

    @property
    def skill(self) -> float:
        """Real surprise per unit of promised advantage, between none and all of it."""
        if self.said <= 0.0:
            return 0.0
        return float(np.clip(self.kept / self.said, 0.0, 1.0))
