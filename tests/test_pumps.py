import numpy as np
import pytest

from graphite_pencil.bench.run import Dice, Rule, share, work
from graphite_pencil.jobs.pump_rules import Band, Oracle, rule
from graphite_pencil.jobs.pumps import (AREA, CEILING, DAY, NIGHT, SAFE, SOLAR, Plant, Pumps,
                                        comfort, running)


def town(days: int = 2) -> np.ndarray:
    minute = np.arange(days * DAY)
    return 500.0 + 250.0 * np.sin(2 * np.pi * (minute / DAY - 0.3))


def test_a_pump_runs_where_its_curve_meets_the_pipe():
    from graphite_pencil.jobs.pumps import HEAD_CURVES, PIPE
    flow, _ = running(1, 53.0, 800.0)
    pipe = (PIPE[0] * 800 + PIPE[1]) * flow ** 2 + (PIPE[2] * 800 + PIPE[3]) * flow + 53.0
    assert np.polyval(HEAD_CURVES[1], flow) == pytest.approx(pipe)


def test_power_is_near_what_the_plants_meter_read():
    """1 May 2013, first minute: pump 2 at 1192 m3/h, 230.9 kW, tank at 5.79 m."""
    flow, power = running(1, 47.0 + 5.79, 520.0)
    assert flow == pytest.approx(1192, rel=0.1)
    assert power == pytest.approx(230.9, rel=0.1)


def test_a_worn_pump_pays_more_for_each_cubic_metre():
    fresh, worn = running(2, 53.0, 700.0), running(2, 53.0, 700.0, worn=0.05)
    assert worn[0] < fresh[0]
    assert worn[1] / worn[0] > fresh[1] / fresh[0]


def test_water_is_conserved():
    job = Pumps(town())
    report = work(job, Rule(lambda seen: 4 if seen[0] < 54 else 0), learn=False)
    assert report["unsafe_minutes_per_day"] == 0
    assert (job.level - job.first) * AREA == pytest.approx(job.lifted - job.used, abs=1e-6)


def test_an_idle_plant_runs_dry_and_pays_for_it():
    report = work(Pumps(town()), Rule(lambda seen: 0), learn=False)
    assert report["lowest"] < SAFE
    assert report["unsafe_minutes_per_day"] > 0
    assert report["energy_per_day"] == 0


def test_the_same_job_twice_is_the_same_job():
    bills = [work(Pumps(town()), Dice(5, seed=3), learn=False)["bill"] for _ in range(2)]
    assert bills[0] == bills[1]


def test_the_reward_adds_up_to_the_money():
    job, total = Pumps(town(1)), 0.0
    job.start()
    over = False
    while not over:
        _, reward, _, over = job.step(3)
        total += reward
    assert job.steps * 6.0 - total * 5.0 == pytest.approx(job.money)


def test_the_tariffs_are_cheap_when_they_say():
    assert NIGHT.at(23 * 60) == NIGHT.at(3 * 60) == NIGHT.cheap
    assert NIGHT.at(12 * 60) == NIGHT.dear
    assert SOLAR.at(12 * 60) == SOLAR.cheap
    assert SOLAR.at(23 * 60) == SOLAR.dear


def test_comfort_falls_to_nothing_at_the_limits():
    assert comfort(53.0) == 1.0
    assert comfort(SAFE) == comfort(CEILING) == 0.0


def test_an_unknown_setting_is_refused():
    job = Pumps(town())
    job.start()
    with pytest.raises(ValueError):
        job.step(5)


def test_the_planner_beats_every_rule_and_chance():
    plan = work(Pumps(town()), Oracle(Pumps(town())), learn=False)["bill"]
    for band in (Band(4, 52, 55, 52, 55), Band(4, 54, 56, 51, 52), Band(2, 53, 56, 51, 53)):
        assert plan <= work(Pumps(town()), rule(band, NIGHT.dear), learn=False)["bill"] + 0.5
    assert plan < work(Pumps(town()), Dice(5, 0), learn=False)["bill"]


def test_a_worn_plant_is_still_the_same_interface():
    job = Pumps(town(), plant=Plant(worn=(0, 0, 0, 0.1)))
    assert job.start().shape == (Pumps.nerves.size,)


def test_share_runs_from_floor_to_best():
    assert share(10, floor=10, best=2) == 0
    assert share(2, floor=10, best=2) == 1
    with pytest.raises(ValueError):
        share(1, floor=1, best=2)


def test_a_paced_job_is_the_same_job_decided_less_often():
    from graphite_pencil.jobs.base import Paced
    band = Rule(lambda seen: 4)
    plain, paced = work(Pumps(town(1)), band, False), work(Paced(Pumps(town(1)), 8), band, False)
    assert plain == paced
    job = Paced(Pumps(town(1)), 8)
    job.start()
    assert sum(not job.step(0).over for _ in range(12)) == 11
    with pytest.raises(ValueError):
        Paced(Pumps(town(1)), 0)


def test_a_pump_too_worn_to_reach_the_tank_stalls_and_still_uses_power():
    flow, power = running(2, 56.9, 800.0, 0.15)
    assert flow == 0.0 and 10.0 < power < 500.0


def test_the_planner_and_the_plant_agree_about_a_stall():
    levels = np.array([48.0, 53.0, 56.9])
    flows, powers = running(2, levels, 800.0, 0.15)
    one_by_one = [running(2, float(level), 800.0, 0.15) for level in levels]
    assert np.allclose(flows, [f for f, _ in one_by_one])
    assert np.allclose(powers, [p for _, p in one_by_one])


def test_a_stalled_pump_only_drains_the_tank_and_its_meter_stays_readable():
    plant = Pumps(np.full(DAY, 100.0), plant=Plant((0.0, 0.0, 0.15, 0.15)), level=56.9, meters=True)
    plant.start()
    step = plant.step(3)
    assert plant.level < 56.9 and np.isfinite(step[0]).all()
    assert max(plant.rates) <= 1.0


@pytest.mark.parametrize("pump", range(4))
def test_flow_and_power_are_real_and_sensible_for_any_plant_it_may_meet(pump):
    for worn in np.linspace(0, 0.15, 7):
        for level in np.linspace(47, 57, 11):
            for demand in (1.0, 500.0, 1500.0, 3300.0):
                flow, power = running(pump, float(level), demand, float(worn))
                assert isinstance(flow, float) and 0.0 <= flow < 3000.0 and 0.0 < power < 1000.0
