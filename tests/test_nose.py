import numpy as np
import pytest

from graphite_pencil.bench.run import Dice, Rule, work
from graphite_pencil.jobs.nose import GASES, Nose
from graphite_pencil.jobs.nose_rules import Neighbours, compare


def sniffs(n: int, seed: int):
    rng = np.random.default_rng(seed)
    gas = rng.integers(GASES, size=n)
    x = rng.normal(size=(n, 128)) * 0.1
    for sensor in range(120):  # each sensor answers to one gas
        x[gas == sensor % GASES, sensor] += 3.0
    return x, gas, np.repeat([1, 2], [n // 2, n - n // 2])


def test_naming_every_gas_right_leaves_no_errors():
    report = work(Nose(*sniffs(60, 0)), Rule(lambda seen: seen[:GASES].argmax()), learn=False)
    assert report["bill"] == 0 and report["batch_1"] == report["batch_2"] == 100


def test_guessing_is_wrong_five_times_in_six():
    report = work(Nose(*sniffs(6_000, 0)), Dice(GASES, 1), learn=False)
    assert report["bill"] == pytest.approx(500 / 6, abs=2)


def test_only_right_or_wrong_is_told():
    job = Nose(*sniffs(10, 0))
    seen = job.start()
    right, wrong = int(job.gas[0]), int((job.gas[1] + 1) % GASES)
    assert seen.shape == (128,)
    assert job.step(right).reward == pytest.approx(5 / 6)
    assert job.step(wrong).reward == pytest.approx(-1 / 6)


def test_each_batch_counts_the_same_however_large():
    x, gas, _ = sniffs(100, 0)
    job = Nose(x, gas, np.repeat([1, 2], [90, 10]))
    job.start()
    for turn in range(100):
        job.step(int(gas[turn]) if turn < 90 else int((gas[turn] + 1) % GASES))
    assert job.report()["bill"] == pytest.approx(50)


def test_neighbours_learn_from_the_true_answers():
    assert compare(Neighbours(400), sniffs(200, 0), sniffs(60, 1), learn=True)["bill"] < 5


def test_told_only_right_or_wrong_a_rival_keeps_only_what_it_got_right():
    rival = Neighbours(400)
    report = compare(rival, sniffs(60, 0), sniffs(60, 1), learn=True, truth=False)
    right = round(60 * (1 - report["bill"] / 100))
    assert rival.n == 60 + right
