import numpy as np
import pytest

from graphite_pencil.jobs.compressor import (DAY, SETTLED, SPANS, WARM, Readings, judge, level,
                                             smooth, surprise)

MINUTE = np.arange(200 * DAY) * 5


def test_smoothing_is_the_mean_of_the_last_rows():
    score = np.arange(10.0)
    assert np.allclose(smooth(score, 3), [np.mean(score[max(0, i - 2):i + 1]) for i in range(10)])


def test_the_alarm_level_never_sees_a_later_row():
    score = np.ones(len(MINUTE))
    score[SETTLED:] = 99
    score[:WARM] = 99
    assert level(score, 1.5) == 1.5


def test_a_perfect_detector_catches_everything_at_once():
    span = ((100 * 1440, 101 * 1440), (150 * 1440, 151 * 1440))
    score = np.zeros(len(MINUTE))
    for start, stop in span:
        score[(MINUTE >= start) & (MINUTE <= stop)] = 1
    found = judge(score, 0.5, MINUTE, span)
    assert found == {"caught": 2, "delays": [0, 0], "false_days_a_month": 0}


def test_an_alarm_that_never_stops_is_all_false_days():
    found = judge(np.ones(len(MINUTE)), 0.5, MINUTE, ())
    assert found["false_days_a_month"] == pytest.approx(30, abs=0.1)


def test_a_silent_detector_catches_nothing():
    assert judge(np.zeros(len(MINUTE)), 0.5, MINUTE)["caught"] == 0
    assert len(SPANS) == 4


def test_surprise_is_nothing_after_a_gap_and_small_when_nothing_changes():
    class Last:
        def rest(self):
            self.row = np.zeros(3)

        def next(self):
            return self.row

        def learn(self, row, learn):
            self.row = row

    x = np.ones((SETTLED + 10, 3))
    x[SETTLED + 5] = 4
    fresh = np.zeros(len(x), bool)
    fresh[0] = True
    score = surprise(Last(), Readings(x, np.arange(len(x)) * 5, fresh))
    assert score[0] == 0 and score[1] == 0
    assert score[SETTLED + 5] == 10
