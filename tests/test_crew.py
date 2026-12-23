import numpy as np

from graphite_pencil import Pencil
from graphite_pencil.bench.crew import Post, together
from graphite_pencil.bench.run import work
from graphite_pencil.jobs.base import Paced
from graphite_pencil.jobs.nose import Nose
from graphite_pencil.jobs.pumps import DAY, Pumps


def test_one_brain_works_every_post_to_its_end():
    rng = np.random.default_rng(0)
    pumps = Post("pumps", [lambda: Paced(Pumps(np.full(DAY, 700.0)), 8)] * 3)
    sniffs = (rng.normal(size=(150, 128)), rng.integers(6, size=150), np.ones(150, int))
    told, pencil = [], Pencil()
    bills = together([pumps, Post("nose", [lambda: Nose(*sniffs)])], pencil,
                     lambda name, bill: told.append(name))
    assert pencil.jobs == ("pumps", "nose")
    assert len(bills["pumps"]) == 3 and len(bills["nose"]) == 1
    assert sorted(told) == ["nose", "pumps", "pumps", "pumps"]


def test_taking_turns_changes_nothing_for_a_job_alone():
    make = lambda: Paced(Pumps(np.full(DAY * 3, 700.0)), 8)
    alone, crewed = Pencil(seed=5), Pencil(seed=5)
    first = make()
    hand = alone.job("pumps", first.nerves.size, first.muscles.size, first.nerves.intero)
    bill = work(first, hand, learn=True)["bill"]
    assert together([Post("pumps", [make])], crewed)["pumps"] == [bill]
