import numpy as np
import pytest

from graphite_pencil.jobs import pumps
from graphite_pencil.jobs.compared import Compared
from graphite_pencil.jobs.presets import World, some_shop
from graphite_pencil.jobs.pumps import DAY

DAYS = 6


def town(days=DAYS):
    minute = np.arange(days * DAY)
    return 700.0 + 250.0 * np.sin(2 * np.pi * (minute / DAY - 0.3))


def plant(world=World(), days=DAYS):
    return world.job(town(days), 0, 8, 16)


def live(job, choices):
    job.start()
    rewards = []
    for choice in choices:
        step = job.step(choice)
        rewards.append(step.reward)
        if step.final or step.over:
            break
    return rewards, job.report()


def test_a_fork_lives_on_its_own():
    job = plant()
    job.start()
    job.step(0)
    fork, level, length = job.fork(), job.job.level, len(job.job.levels)
    fork.step(3)
    assert job.job.level == level and len(job.job.levels) == length
    assert fork.job.level != level


def test_the_usual_setting_saves_nothing_and_the_plant_is_not_touched():
    compared = Compared(plant(), usual=1)
    rewards, report = live(compared, [1] * 99)
    assert rewards == [0.0] * len(rewards)
    assert report == live(plant(), [1] * 99)[1]


def test_choices_are_judged_but_the_plant_runs_as_it_would():
    choices = list(np.random.default_rng(0).integers(8, size=99))
    judged, plain = live(Compared(plant(), usual=1), choices), live(plant(), choices)
    assert judged[1] == plain[1] and judged[0] != plain[0]


@pytest.mark.parametrize("same, within", [(0.0, 1e-6), (pumps.SAME, 1.5)])
def test_the_savings_add_up_to_what_was_really_saved(monkeypatch, same, within):
    """Choice by choice they sum to the difference between the two whole stretches, with the
    water left in the tank counted alike in both. It is exact if the two are followed to the
    end, and close if they are let go once their tanks are a millimetre apart."""
    monkeypatch.setattr(pumps, "SAME", same)
    days = 12
    choices = list(np.random.default_rng(1).integers(8, size=6 * 6)) + [1] * 99
    judged, ours, usual = plant(days=days), plant(days=days), plant(days=days)
    saved = sum(live(Compared(judged, usual=1, look=99), choices)[0])
    real = (sum(live(ours, choices)[0]) + ours.worth()) - (sum(live(usual, [1] * 99)[0]) + usual.worth())
    assert abs(real) > 10
    assert saved == pytest.approx(real, abs=within)


def test_it_hears_that_leaning_on_a_worn_pump_costs_money():
    worn = World((0.0, 0.15, 0.0, 0.0))
    rewards, _ = live(Compared(plant(worn), usual=1), [0] * 99)
    assert np.mean(rewards) > 0


def test_the_shop_can_be_compared_too():
    shop = lambda: some_shop(np.random.default_rng(3), 140, 5)
    rewards, report = live(Compared(shop(), usual=1), [1] * 99)
    assert rewards == [0.0] * len(rewards)
    lazy, _ = live(Compared(shop(), usual=1), [5] * 99)
    assert np.mean(lazy) < 0


def test_nonsense_is_refused():
    with pytest.raises(ValueError):
        Compared(plant(), usual=8)
    with pytest.raises(ValueError):
        Compared(plant(), usual=1, look=0)
