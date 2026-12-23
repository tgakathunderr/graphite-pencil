import numpy as np
import pytest

from graphite_pencil.bench.run import work
from graphite_pencil.jobs.compared import Compared
from graphite_pencil.jobs.presets import World, true_to_life
from graphite_pencil.jobs.pumps import DAY
from graphite_pencil.jobs.twin import Practised, PumpTwin

DAYS = 20


def town(days=DAYS):
    minute = np.arange(days * DAY)
    return 700.0 + 250.0 * np.sin(2 * np.pi * (minute / DAY - 0.3))


def judged(world, days=DAYS, seed=0):
    """What each random choice saved, truly and by the twin's reckoning."""
    rng, twin = np.random.default_rng(seed), PumpTwin(world.tariff)
    job = Compared(world.job(town(days), 0, 8, 16), 1, look=6)
    seen, over, rows = job.start(), False, []
    while not over:
        twin.watch(seen)
        choice = int(rng.integers(8))
        guess = twin.saved(seen, choice)
        seen, true, _, over = job.step(choice)
        rows.append((true, guess))
    return np.array(rows[30:]), twin


@pytest.mark.parametrize("off", [(0.0,) * 4, (0.05, -0.05, 0.04, -0.03)])
def test_the_twin_reckons_close_to_what_was_really_saved(off):
    rows, _ = judged(World(off=off))
    assert np.corrcoef(rows.T)[0, 1] > 0.8


def test_it_finds_the_worn_pump_from_the_meters():
    _, twin = judged(World(worn=(0.0, 0.12, 0.0, 0.0)))
    assert twin.worn[1] == pytest.approx(0.12, abs=0.03)
    assert max(twin.worn[[0, 2, 3]]) < 0.03


def test_it_notices_when_a_pump_wears_out_on_the_way():
    _, twin = judged(World(breaks=(8, 3, 0.2)))
    assert twin.worn[3] == pytest.approx(0.2, abs=0.05) and twin.worn[0] < 0.03


def test_the_usual_preset_saves_nothing():
    twin, job = PumpTwin(World().tariff), World().job(town(2), 0, 8, 16)
    assert twin.saved(job.start(), 1) == 0.0


def test_the_twin_does_not_touch_the_readings_it_is_shown():
    twin, seen = PumpTwin(World().tariff), World().job(town(2), 0, 8, 16).start()
    before = seen.copy()
    twin.watch(seen)
    twin.saved(seen, 6)
    assert np.array_equal(seen, before)


class Listener:
    """A hand that only writes down what it hears."""

    def __init__(self):
        self.heard = []

    def act(self, seen, reward, learn):
        self.heard.append((reward, learn))
        return 4

    def end(self, seen, reward, final, learn):
        self.heard.append((reward, learn))


def shift(world, days=20):
    """A practising hand works on ``world``. Returns it and what its hand heard."""
    hand = Practised(Listener(), PumpTwin(world.tariff), days=3, settle=12)
    work(world.job(town(days), 0, 8, 16), hand, True)
    return hand, hand.hand.heard


def test_on_the_plant_it_neither_learns_nor_hears_the_bill():
    hand, heard = shift(World())
    assert hand.sessions == 1
    assert sum(learn for _, learn in heard) == 3 * 6 + 1  # the practice, and its end
    assert all(reward == 0.0 for reward, learn in heard if not learn)
    assert any(reward != 0.0 for reward, learn in heard if learn)


def test_it_practises_again_when_a_pump_wears_out():
    assert shift(World(breaks=(8, 1, 0.25)))[0].sessions == 1  # preset 5 leans on pump 1
    assert shift(World(breaks=(8, 0, 0.12)))[0].sessions > 1


def test_what_it_practises_on_is_a_plant_like_this_one():
    _, twin = judged(World(worn=(0.0, 0.12, 0.0, 0.0)))
    job = World().job(town(12), 0, 8, 16)
    job.start()
    for _ in range(60):  # ten days, so the readings know how busy the town is
        seen = job.step(1).seen
    pumps = twin.stretch(seen, 30, np.random.default_rng(0)).job.job
    assert pumps.plant.worn == tuple(twin.worn) and len(pumps.demand) == 30 * DAY
    assert np.mean(pumps.demand) == pytest.approx(np.mean(town(1)), rel=0.1)


def test_a_plant_that_breaks_costs_the_same_until_it_does():
    sound, breaks = World(), World(breaks=(5, 1, 0.25))
    jobs = [world.job(town(10), 0, 8, 16) for world in (sound, breaks)]
    rewards = []
    for job in jobs:
        job.start()
        rewards.append([job.step(1).reward for _ in range(60)])
    assert rewards[0][:30] == rewards[1][:30] and sum(rewards[0][30:]) > sum(rewards[1][30:])


def test_plants_true_to_life_stray_from_their_curves_and_may_break():
    rng = np.random.default_rng(3)
    calm, harsh = (true_to_life(rng, World(), breaks) for breaks in (False, True))
    assert calm.breaks is None and max(map(abs, calm.off)) <= 0.05 and any(calm.off)
    day, pump, loss = harsh.breaks
    assert 60 <= day < 180 and 1 <= pump < 4 and 0.10 <= loss <= 0.30
