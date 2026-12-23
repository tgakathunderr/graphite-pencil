import numpy as np
import pytest

pytest.importorskip("gym_invmgmt")
from graphite_pencil.bench.run import Dice, Rule, work
from graphite_pencil.jobs.shop import COVER, LOT, ROOM, WAIT, Shop
from graphite_pencil.jobs.shop_rules import reorder

ORDERED = slice(2, 2 + WAIT)  # what is on the way, oldest first


def test_an_order_arrives_after_the_wait():
    job = Shop(20, seed=0)
    job.start()
    came = [job.step(5).seen[ORDERED]] + [job.step(0).seen[ORDERED] for _ in range(WAIT)]
    placed = came[0][-1]
    assert placed > 0 and placed % LOT == 0
    assert [c.sum() for c in came] == [placed] * WAIT + [0]


def test_the_storeroom_has_walls():
    job = Shop(60, seed=0, jump=3.0)
    job.start()
    assert max(job.step(5).seen[6] for _ in range(60)) <= ROOM + LOT


def test_an_empty_shop_earns_nothing_and_turns_customers_away():
    report = work(Shop(60, seed=0), Rule(lambda seen: 0), learn=False)
    assert report["served"] < 0.2
    assert report["orders_per_day"] == 0


def test_the_textbook_rule_beats_chance():
    chance = work(Shop(200, seed=1), Dice(len(COVER), 0), learn=False)["bill"]
    assert work(Shop(200, seed=1), reorder(5.0, 4), learn=False)["bill"] < chance


def test_the_same_seed_brings_the_same_customers():
    bills = [work(Shop(100, seed=s), reorder(5.0, 3), learn=False)["bill"] for s in (4, 4, 5)]
    assert bills[0] == bills[1] != bills[2]


def test_a_jump_changes_demand_from_its_day_on():
    level = Shop(100, 0, jump=2.0, when=50).level
    assert np.allclose(level[:50], Shop(100, 0).level[:50])
    assert np.allclose(level[50:], 2 * Shop(100, 0).level[50:])


def test_goods_are_charged_when_they_sell():
    """Over a stretch, reward is the profit, but for what stock was bought and not yet sold."""
    job, total = Shop(50, seed=0), 0.0
    job.start()
    for day in range(50):
        total += job.step(4 if day % 7 == 0 else 0).reward
    shelf, coming = job.shop.X[50, job.shop.network.node_map[1]], job.shop.Y[50, 0]
    profit = -job.report()["bill"] * 50
    assert total * 10 + 50 * 10 == pytest.approx(profit + shelf + coming - 100)


def test_impossible_requests_are_refused():
    with pytest.raises(ValueError):
        Shop(0, seed=0)
    job = Shop(5, seed=0)
    job.start()
    with pytest.raises(ValueError):
        job.step(7)
