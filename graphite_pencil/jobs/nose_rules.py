"""What the brain has to beat at the gas sensors. In training every rival is told the
true gas, which is more than the brain is told: it hears only right or wrong. On the job a
rival can be told the same, or no more than the brain is."""
from __future__ import annotations

from typing import Dict, Protocol, Tuple

import numpy as np

from graphite_pencil.jobs.nose import GASES, Nose

Batch = Tuple[np.ndarray, np.ndarray, np.ndarray]


class Student(Protocol):
    def name(self, x: np.ndarray) -> int:
        """The gas it takes ``x`` for."""

    def told(self, x: np.ndarray, gas: int) -> None:
        """The true answer."""


class Neighbours:
    """The commonest gas among the five most similar sniffs so far."""

    NEAR = 5

    def __init__(self, room: int) -> None:
        self.x, self.gas, self.n = np.zeros((room, Nose.nerves.size)), np.zeros(room, int), 0

    def name(self, x: np.ndarray) -> int:
        if not self.n:
            return 0
        seen = self.x[:self.n]
        far = (((seen - x) / (seen.std(axis=0) + 1e-6)) ** 2).sum(axis=1)
        return int(np.bincount(self.gas[np.argsort(far)[:self.NEAR]], minlength=GASES).argmax())

    def told(self, x: np.ndarray, gas: int) -> None:
        self.x[self.n], self.gas[self.n] = x, gas
        self.n += 1


class Forest:
    """River's adaptive random forest, the usual choice for streams that drift."""

    def __init__(self, seed: int = 0) -> None:
        from river.forest import ARFClassifier
        self.model = ARFClassifier(n_models=10, seed=seed)

    @staticmethod
    def _row(x: np.ndarray) -> Dict[int, float]:
        return dict(enumerate(x.tolist()))

    def name(self, x: np.ndarray) -> int:
        return int(self.model.predict_one(self._row(x)) or 0)

    def told(self, x: np.ndarray, gas: int) -> None:
        self.model.learn_one(self._row(x), gas)


def compare(student: Student, train: Batch, test: Batch, learn: bool,
            truth: bool = True) -> Dict[str, float]:
    """Teach on ``train``, then name every sniff of ``test``, learning on or not. Without
    ``truth`` it hears only right or wrong, so only what it got right can teach it."""
    for x, gas in zip(train[0], train[1]):
        student.told(x, int(gas))
    job, over = Nose(*test), False
    seen, turn = job.start(), 0
    while not over:
        guess, now = student.name(seen), seen
        seen, _, _, over = job.step(guess)
        if learn and (truth or guess == test[1][turn]):
            student.told(now, int(test[1][turn]))
        turn += 1
    return job.report()
