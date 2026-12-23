import numpy as np
import pytest

from graphite_pencil.bench.run import work
from graphite_pencil.jobs.nose import GASES, Nose

pytest.importorskip("torch")
from graphite_pencil.bench.dqn import DQN, Settings  # noqa: E402


def test_the_rival_learns_an_easy_job_and_stays_put_when_frozen():
    rng = np.random.default_rng(0)
    gas = rng.integers(GASES, size=4_000)
    x = rng.normal(size=(4_000, 128)) * 0.1
    x[np.arange(4_000), gas] += 3.0
    rival = DQN(128, GASES, 0, Settings(gamma=0.0, settle=1_500, wait=200))
    work(Nose(x, gas, np.ones(4_000, int)), rival, learn=True)
    before = [p.detach().clone() for p in rival.net.parameters()]
    report = work(Nose(x[:500], gas[:500], np.ones(500, int)), rival, learn=False)
    assert report["bill"] < 20
    assert all((a == b).all() for a, b in zip(before, rival.net.parameters()))
