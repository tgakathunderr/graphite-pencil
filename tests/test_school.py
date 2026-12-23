import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from graphite_pencil.bench import school
from graphite_pencil.jobs.presets import (CUT_IN, CUT_OUT, LEVEL, ON, PRICE, STRONGEST, USUAL,
                                          cheapest_pump, pump_presets, some_shop, some_world)
from graphite_pencil.jobs.pumps import DAY, NIGHT, Pumps
from graphite_pencil.jobs.supervised import Supervised

SCRIPT = Path(__file__).parents[1] / "scripts" / "make_model.py"


class Heard:
    """Runs the usual preset, and keeps what it is paid."""

    def __init__(self):
        self.rewards = []

    def act(self, x, reward, learn):
        self.rewards.append(reward)
        return USUAL["pumps"]

    def end(self, x, reward, final, learn):
        self.rewards.append(reward)


SMALL_COURSE = school.Course(plants=4, shops=2, shop_days=20, days=2, exam_days=20)


@pytest.fixture
def script():
    spec = importlib.util.spec_from_file_location("make_model", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["make_model"] = module
    spec.loader.exec_module(module)
    yield module
    del sys.modules["make_model"]


@pytest.fixture(autouse=True)
def town(monkeypatch):
    """A made-up town, so that no download is needed."""
    monkeypatch.setattr(school, "_demand", lambda year, days: np.full(days * DAY, 600.0))


def seen(level, price=0.1, on=0.0):
    x = np.zeros(13)
    x[LEVEL], x[PRICE], x[ON] = level, price, on
    return x


def test_every_preset_keeps_the_hard_limits():
    for preset in pump_presets(8, NIGHT):
        for price in (0.1, 0.2):
            for on in (0.0, 1.0):
                assert preset(seen(CUT_IN - 0.01, price, on)) == STRONGEST
                assert preset(seen(CUT_OUT + 0.01, price, on)) == 0


def test_a_preset_fills_when_power_is_cheap_and_waits_when_it_is_dear():
    second = pump_presets(8, NIGHT)[1]
    assert second(seen(53.0, 0.1)) == 2 and second(seen(53.0, 0.2)) == 0
    with pytest.raises(ValueError):
        pump_presets(5, NIGHT)


def test_a_choice_is_held_and_its_rewards_add_up():
    plain = Pumps(np.full(DAY, 600.0), meters=True)
    held = Supervised(Pumps(np.full(DAY, 600.0), meters=True), [lambda x: 1, lambda x: 0], 8)
    plain.start(), held.start()
    whole = sum(plain.step(1)[1] for _ in range(8))
    assert held.step(0)[1] == pytest.approx(whole)
    assert held.job.minute == 8 * 15
    with pytest.raises(ValueError):
        Supervised(plain, [], 8)


def test_exams_never_share_a_plant_with_each_other():
    dev, final = school.worlds("dev"), school.worlds("final")
    assert not set(dev.values()) & set(final.values())
    assert school.TEST_YEAR["dev"] not in school.SCHOOL_YEARS["dev"]
    assert school.TEST_YEAR["final"] not in school.SCHOOL_YEARS["final"]


def test_an_exam_has_healthy_plants_and_worn_ones():
    for name, world in school.worlds("final").items():
        assert name.startswith("healthy") == (sum(world.worn) == 0)


def test_the_engineers_rule_picks_the_pump_that_needs_least_power():
    x = seen(53.0)
    x[8:12] = 0.2, 0.19, 0.17, 0.18
    assert cheapest_pump(x) == 2


def test_school_pays_for_savings_or_for_the_bill_as_asked():
    heard = {}
    for paid in ("saved", "bill"):
        course = SMALL_COURSE._replace(paid=paid)
        kept = Heard()
        school.teach(lambda job, stretch: kept, school.lessons("dev", course, 3, ("pumps",)), course)
        heard[paid] = kept.rewards
    assert set(heard["saved"]) == {0.0}  # it always ran the usual preset
    assert any(heard["bill"])


def test_the_jobs_take_turns_and_the_same_seed_gives_the_same_school():
    plan = school.lessons("dev", SMALL_COURSE, 3, ("pumps", "shop"))
    order = [job for job, _ in plan]
    assert (order.count("pumps"), order.count("shop")) == (4, 2)
    assert "shop" in order[:3] and "shop" in order[3:]
    again = school.lessons("dev", SMALL_COURSE, 3, ("pumps", "shop"))
    assert [m().job.plant for j, m in plan if j == "pumps"] == \
        [m().job.plant for j, m in again if j == "pumps"]


def test_drawn_plants_and_shops_are_repeatable():
    assert some_world(np.random.default_rng(1)) == some_world(np.random.default_rng(1))
    shops = [some_shop(np.random.default_rng(1), 5) for _ in range(2)]
    assert np.array_equal(shops[0].start(), shops[1].start())


def test_the_choice_of_recipe_is_the_cheapest_that_finished_every_seed(script):
    good, dear, broken = (script.Recipe(school.Course(hold=hold), 0.5) for hold in (16, 32, 8))

    def lines(recipe, bill, seeds):
        return [{"recipe": script._name(recipe), "seed": seed, "bill": bill} for seed in seeds]

    found = lines(good, 100.0, (0, 1)) + lines(dear, 101.0, (0, 1)) + lines(broken, 1.0, (0,))
    assert script.choose([good, dear, broken], found, (0, 1)) == good
    with pytest.raises(RuntimeError):
        script.choose([broken], found, (0, 1))


def test_a_task_that_fails_is_written_down_and_does_not_stop_the_rest(script):
    def breaks(args):
        raise ZeroDivisionError("no")

    line, = script._call((breaks, (None, 1)))
    assert line["split"] == "failed" and "ZeroDivisionError" in line["why"]
    json.dumps(line)
