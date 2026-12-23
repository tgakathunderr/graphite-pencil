from dataclasses import replace

import numpy as np
import pytest

from graphite_pencil import Pencil
from graphite_pencil.pencil import SETTINGS, SMALL, _state

ENGINES = ("rust", "numpy")
JOBS = {"pump": (5, 3), "shop": (4, 2)}


def practised(engine: str, ticks: int = 60) -> Pencil:
    pencil, rng = Pencil(seed=3, engine=engine), np.random.default_rng(0)
    for name, (readings, settings) in JOBS.items():
        pencil.job(name, readings, settings)
    for _ in range(ticks):
        for name, (readings, _) in JOBS.items():
            pencil.job(name).act(rng.normal(size=readings), rng.normal())
    for name, (readings, _) in JOBS.items():
        pencil.job(name).end(rng.normal(size=readings), 0.0)
    return pencil


@pytest.fixture(autouse=True)
def built(request):
    if "rust" in request.node.name:
        pytest.importorskip("graphite_pencil.bib3_rs")


@pytest.mark.parametrize("asleep", ENGINES)
@pytest.mark.parametrize("awake", ENGINES)
def test_every_job_comes_back_from_one_file_on_either_engine(tmp_path, asleep, awake):
    pencil = practised(asleep)
    pencil.save(tmp_path / "p.npz")
    woken = Pencil.load(tmp_path / "p.npz", engine=awake)
    assert woken.jobs == pencil.jobs == tuple(JOBS)
    for name in JOBS:
        before, after = _state(pencil.job(name).body), _state(woken.job(name).body)
        for where in set(before) & set(after):
            assert np.array_equal(np.asarray(before[where]), np.asarray(after[where])), where


@pytest.mark.parametrize("engine", ENGINES)
def test_a_woken_pencil_decides_as_it_would_have(tmp_path, engine):
    pencil = practised(engine)
    pencil.save(tmp_path / "p.npz")
    woken, rng = Pencil.load(tmp_path / "p.npz", engine=engine), np.random.default_rng(1)
    for _ in range(40):
        for name, (readings, _) in JOBS.items():
            x = rng.normal(size=readings)
            assert pencil.job(name).act(x, learn=False) == woken.job(name).act(x, learn=False)


@pytest.mark.parametrize("engine", ENGINES)
def test_the_jobs_share_one_core(engine):
    pencil = practised(engine)
    pump, shop = (_state(pencil.job(name).body) for name in JOBS)
    assert np.array_equal(pump["/actor/core/weights/0"], shop["/actor/core/weights/0"])


@pytest.mark.parametrize("engine", ENGINES)
def test_a_woken_pencil_takes_on_a_new_job(tmp_path, engine):
    practised(engine).save(tmp_path / "p.npz")
    pencil = Pencil.load(tmp_path / "p.npz")
    assert pencil.job("fan", readings=2, settings=4).act([0.0, 1.0]) in range(4)
    pencil.save(tmp_path / "p.npz")
    assert Pencil.load(tmp_path / "p.npz").jobs == ("pump", "shop", "fan")


def test_mistakes_are_refused_in_plain_words(tmp_path):
    pencil = Pencil()
    pump = pencil.job("pump", 3, 2)
    with pytest.raises(KeyError, match="no job called"):
        pencil.job("shop")
    with pytest.raises(ValueError, match="already has"):
        pencil.job("pump", 4, 2)
    with pytest.raises(ValueError, match="expected 3 readings"):
        pump.act([1.0])
    with pytest.raises(ValueError, match="broken sensor"):
        pump.act([1.0, float("nan"), 0.0])
    with pytest.raises(ValueError, match="not a number"):
        pump.act([1.0, 0.0, 0.0], float("nan"))
    with pytest.raises(ValueError):
        pencil.job("a|b", 3, 2)
    with pytest.raises(ValueError):
        pencil.job("still", 3, 0)
    with pytest.raises(ValueError):
        Pencil(engine="gpu")
    np.savez(tmp_path / "other.npz", x=np.zeros(3))
    with pytest.raises(ValueError, match="not a saved pencil"):
        Pencil.load(tmp_path / "other.npz")


@pytest.mark.parametrize("engine", ENGINES)
def test_it_comes_to_expect_a_steady_machine_and_can_skip_a_gap(engine):
    hand = Pencil(engine=engine).job("watch", readings=2, settings=1)
    row = np.array([1.0, -2.0])
    hand.act(row)
    first = np.abs(hand.expect() - row).sum()
    for _ in range(300):
        hand.act(row)
    hand.end()
    hand.act(row, learn=False)
    assert np.abs(hand.expect() - row).sum() < max(first, 0.2)


def test_a_brain_grown_with_other_settings_is_not_quietly_changed(tmp_path):
    other = replace(SETTINGS, ganglia=replace(SETTINGS.ganglia, gamma=0.5))
    pencil = Pencil(settings=other)
    pencil.job("pump", 3, 2)
    pencil.save(tmp_path / "p.npz")
    assert Pencil.load(tmp_path / "p.npz").settings == other
    with pytest.raises(ValueError, match="other settings"):
        Pencil.load(tmp_path / "p.npz", settings=SETTINGS)


def test_a_small_brain_remembers_that_it_is_small(tmp_path):
    pencil = Pencil(settings=SMALL)
    pencil.job("pump", 3, 2).act([0.0, 1.0, 2.0])
    pencil.save(tmp_path / "p.npz")
    assert Pencil.load(tmp_path / "p.npz").settings == SMALL != SETTINGS


def test_a_quick_save_holds_the_same_brain_as_a_small_one(tmp_path):
    pencil = Pencil(settings=SMALL)
    hand = pencil.job("pump", 3, 2)
    for _ in range(20):
        hand.act([0.0, 1.0, 2.0], 0.5)
    pencil.save(tmp_path / "small.npz")
    pencil.save(tmp_path / "quick.npz", small=False)
    small, quick = (_state(Pencil.load(tmp_path / f"{name}.npz").job("pump").body)
                    for name in ("small", "quick"))
    assert small.keys() == quick.keys()
    assert all(np.array_equal(small[key], quick[key]) for key in small)
    assert (tmp_path / "small.npz").stat().st_size < (tmp_path / "quick.npz").stat().st_size
