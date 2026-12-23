import numpy as np
import pytest

pytest.importorskip("bsm2_python")
from graphite_pencil.bench.run import work
from graphite_pencil.jobs.air import A_DAY, MEAN_FLOW, PLAIN, Air, sewage
from graphite_pencil.jobs.air_rules import fixed, priced


def blown(air: float, **more) -> dict:
    job = Air(10, 13, **more)
    job.start()
    for _ in range(job.steps):
        job.blow(air)
    return job.report()


def test_the_sewage_covers_609_days_at_the_mean_flow():
    assert len(sewage()) == 609 * A_DAY + 1
    assert sewage()[:, 15].mean() == pytest.approx(MEAN_FLOW)


def test_more_air_uses_more_power_and_leaves_less_ammonia():
    low, high = blown(100.0), blown(300.0)
    assert high["power_per_day"] == pytest.approx(3 * low["power_per_day"])
    assert high["ammonia"] < low["ammonia"]


def test_the_benchmarks_own_setting_uses_the_benchmarks_own_power():
    """240, 240 and 84 a day are published at about 3,341 kWh a day."""
    assert blown(PLAIN)["power_per_day"] == pytest.approx(3341.4, rel=0.001)


def test_clogged_diffusers_cost_the_same_and_clean_less():
    fresh, fouled = blown(120.0), blown(120.0, fouled=0.3)
    assert fouled["power_per_day"] == pytest.approx(fresh["power_per_day"])
    assert fouled["ammonia"] > fresh["ammonia"]


def test_a_lower_target_leaves_less_ammonia_for_more_power():
    strict, loose = (work(Air(10, 13), fixed(s), learn=False) for s in (0, 4))
    assert strict["ammonia"] < loose["ammonia"]
    assert strict["power_per_day"] > loose["power_per_day"]


def test_readings_have_the_declared_shape_and_the_job_ends():
    job = Air(10, 11)
    seen = job.start()
    assert seen.shape == (Air.nerves.size,) and np.all(np.isfinite(seen))
    ends = [job.step(2).over for _ in range(job.steps)]
    assert ends[-1] and not any(ends[:-1])


def test_the_priced_rule_reads_the_price():
    seen = np.zeros(11)
    seen[9] = 0.2
    assert priced(1, 3).act(seen, 0, False) == 3
    seen[9] = 0.1
    assert priced(1, 3).act(seen, 0, False) == 1


def test_impossible_requests_are_refused():
    with pytest.raises(ValueError):
        Air(0, 5)
    job = Air(10, 11)
    job.start()
    with pytest.raises(ValueError):
        job.step(9)
