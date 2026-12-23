"""The machine job. Needs `python scripts/get_machine.py` once; skipped without it."""
from __future__ import annotations

import numpy as np
import pytest

from graphite_pencil.jobs.data import cache_dir
from graphite_pencil.jobs.machine import HOLD, LENGTH, SHIFT, Machines, line, loads, toward
from graphite_pencil.jobs.nudges import NUDGES, RULE, Eyes, held, run, savings

pytestmark = pytest.mark.skipif(
    not (cache_dir() / "machine" / "industrial_benchmark_python" / "IDS.py").exists(),
    reason="run scripts/get_machine.py first")


def test_load_stays_in_range_and_is_settled_by_its_seed():
    load = loads(20, 3)
    assert load.shape == (20, LENGTH + 1) and load.min() >= 0 and load.max() <= 100
    assert np.array_equal(load, loads(20, 3)) and not np.array_equal(load, loads(20, 4))


def test_levers_move_no_faster_than_the_machine_allows():
    m = Machines(np.full((1, 10), 50.0), 0)
    m.step(np.array([[9.0, 9.0, 9.0]]))
    assert (m.v[0], m.g[0]) == (51.0, 60.0) and m.h[0] == pytest.approx(50 + SHIFT)


def test_toward_heads_for_the_goal():
    m = Machines(np.full((1, 60), 50.0), 0)
    for _ in range(40):
        m.step(toward(m, np.array([40.0, 65.0, 55.0])))
    assert np.allclose([m.v[0], m.g[0], m.h[0]], [40, 65, 55])


def test_a_copy_lives_on_by_itself():
    m = Machines(loads(2, 1), 1)
    twin = m.pick(np.array([0, 0, 1]), 5)
    held(twin, NUDGES[3])
    assert m.t == 1 and np.array_equal(m.v, [50.0, 50.0]) and twin.t == 1 + HOLD


def test_the_brain_sees_six_meters_and_three_decisions_back():
    m = Machines(loads(2, 1), 1)
    eyes = Eyes(m)
    first = eyes.look(m)
    before = np.column_stack([m.now, m.h, m.used]) / 100
    held(m, NUDGES[3])
    second = eyes.look(m)
    assert first.shape == (2, 15) and np.allclose(second[:, 6:9], before)


def test_the_bare_rule_saves_nothing_against_itself():
    assert np.array_equal(savings(Machines(loads(3, 1), 1), 0)[:, 0], np.zeros(3))


def test_run_bills_every_stretch():
    cost = run(lambda m, seen, t: np.zeros(len(seen), int), loads(4, 2), 0)
    assert cost.shape == (4,) and np.all((cost > 50) & (cost < 400))


def test_the_rule_follows_the_load():
    low, high = (Machines(np.full((1, 3), p), 0) for p in (10.0, 90.0))
    assert line(RULE)(low)[0, 1] > line(RULE)(high)[0, 1]
