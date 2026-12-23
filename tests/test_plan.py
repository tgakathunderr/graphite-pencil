import numpy as np
import pytest

from graphite_pencil.bench import exam
from graphite_pencil.bench.book import Book, entries
from graphite_pencil.bench.plan import Change, Split, changes, posts, split
from graphite_pencil.bench.run import Rule
from graphite_pencil.jobs.base import Paced
from graphite_pencil.jobs.nose import Nose
from graphite_pencil.jobs.pumps import DAY, Pumps


class Learner:
    """Counts the decisions it learned from and always runs the same pump."""

    def __init__(self):
        self.learned = 0

    def act(self, seen, reward, learn):
        self.learned += learn
        return 2

    def end(self, seen, reward, final, learn):
        pass


def tiny(monkeypatch):
    pump = lambda: Paced(Pumps(np.full(DAY, 700.0)), 8)
    nose = lambda: Nose(np.zeros((20, 128)), np.full(20, 2), np.ones(20, int))
    monkeypatch.setattr(exam, "split", lambda which, hold=8: Split(
        {"pumps": [pump], "nose": [nose]}, {"pumps": 1, "nose": 1}, {"pumps": [pump], "nose": [nose]}))
    monkeypatch.setattr(exam, "changes", lambda which, hold=8: {"worn": Change("pumps", pump, pump, pump)})


def sat(learns=True):
    found, awake = [], []

    def wake():
        crew = {"pumps": Learner(), "nose": Learner()}
        awake.append(crew)
        return crew.__getitem__

    exam.sit("dev", ["pumps", "nose"], wake, lambda *line: found.append(line[:3]), learns)
    return found, awake


def test_training_and_test_stretches_never_overlap_in_the_final():
    train, test = split("final").train["nose"][0](), split("final").test["nose"][0]()
    assert set(train.batch) == {1, 2, 3, 4, 5, 6} and set(test.batch) == {7, 8, 9, 10}


def test_every_post_gets_its_passes():
    assert [len(post.stretches) for post in posts("dev", ["pumps", "shop", "nose"])] == [8, 2, 2]
    assert [len(post.stretches) for post in posts("final", ["pumps", "shop", "nose"])] == [8, 2, 2]


def test_a_change_is_lived_and_examined_on_different_days():
    worn = changes("dev")["favourite pump worn"]
    live, later, back = (make().job for make in (worn.live, worn.later, worn.back))
    assert live.steps + later.steps == split("dev").test["pumps"][0]().job.steps
    assert live.plant == later.plant != back.plant
    assert np.array_equal(later.demand, back.demand)


def test_an_unknown_split_is_refused():
    with pytest.raises(ValueError):
        split("test")


def test_the_untaught_never_learn_and_the_taught_do(monkeypatch):
    tiny(monkeypatch)
    found, awake = sat()
    assert ("pumps", "worn, later", "untaught") in found and ("pumps", "worn, later", "taught") in found
    assert [crew["pumps"].learned for crew in awake] == [0, 12, 0, 0, 0, 12]
    rules, _ = sat(learns=False)
    assert {mode for _, _, mode in rules} == {"frozen", "untaught"}


def test_a_lifetime_compares_before_with_after(monkeypatch):
    tiny(monkeypatch)
    found = []
    exam.lifetime("dev", ["pumps", "nose"], lambda: lambda job: Learner(),
                  lambda job, test, mode, _: found.append((job, mode)))
    assert found == [("pumps", "before"), ("nose", "before"), ("pumps", "after"), ("nose", "after")]


def test_the_final_exam_is_sat_once(tmp_path, capsys):
    path = tmp_path / "exams.jsonl"
    Book("final", "pencil", "abc", path=path).keep("pumps", "held out", "frozen", {"bill": 1.0})
    Book("final", "pencil", "def", path=path)
    Book("final", "pencil", "abc", "shop", path)
    with pytest.raises(SystemExit, match="already"):
        Book("final", "pencil", "abc", path=path)
    assert entries(path)[0]["bill"] == 1.0 and entries(tmp_path / "none") == []
