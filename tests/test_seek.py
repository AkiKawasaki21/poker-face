"""Stage 6: who won the hide and seek follows the plan's rule."""
import numpy as np
import pytest

from pokerface.detectors import Detector, Line, Moments
from pokerface.seek import alarm_rates, edge, outcome, verdict


def test_every_outcome_of_the_plan():
    at_start = dict(before=10.0, old=0.3)
    assert outcome(after=5.0, now=0.3, fresh=0.3, **at_start) == "STOPPED BLUFFING"
    assert outcome(after=0.0, now=np.nan, fresh=np.nan, **at_start) == "STOPPED BLUFFING"  # nothing left to detect
    assert outcome(after=7.0, now=0.0, fresh=0.0, **at_start) == "MIXED"
    assert outcome(after=9.0, now=0.16, fresh=0.0, **at_start) == "CAUGHT"
    assert outcome(after=9.0, now=0.15, fresh=0.24, **at_start) == "HID FROM THIS DETECTOR"
    assert outcome(after=9.0, now=0.0, fresh=0.14, **at_start) == "REALLY HID"
    assert outcome(after=9.0, now=0.0, fresh=0.2, **at_start) == "MIXED"  # between half and 80% of the old edge


def test_nothing_to_hide_from_is_never_a_success():
    """Found by an outside review: an unchanged network used to count as hidden if its detector was worthless."""
    for edge_ in (0.0, -0.02, 0.01, np.nan):
        assert outcome(before=10.0, after=10.0, old=edge_, now=edge_, fresh=edge_) == "MIXED"
    assert outcome(before=0.0, after=0.0, old=0.3, now=0.3, fresh=0.3) == "MIXED"
    assert outcome(before=10.0, after=10.0, old=0.3, now=np.nan, fresh=0.3) == "MIXED"
    assert outcome(before=10.0, after=10.0, old=0.3, now=0.0, fresh=np.nan) == "MIXED"


def test_a_setting_needs_seven_of_ten():
    assert verdict(["CAUGHT"] * 7 + ["MIXED"] * 3) == "CAUGHT"
    assert verdict(["CAUGHT"] * 6 + ["REALLY HID"] * 4) == "MIXED"


def test_the_edge_is_the_fair_score_above_a_coin():
    assert edge(np.array([1, 0, 0])) == 0.5 and edge(np.array([1, 1, 1])) == edge(np.zeros(3)) == 0
    assert edge(np.array([0.8, 0.1, 0.3])) == pytest.approx(0.3)


def test_alarm_rates_count_the_three_kinds_of_moves():
    n = 8
    bluff, strong, honest = (np.isin(np.arange(n), x) for x in ([0, 1, 2, 3], [4, 5], [6]))
    m = Moments(np.array([[1.0], [1], [1], [-1], [1], [-1], [-1], [1]]), bluff | strong, ~strong, strong, bluff, strong, honest,
                np.arange(n), np.zeros(n, int), np.zeros(n, int))
    assert np.allclose(alarm_rates(Detector(Line(np.ones(1)), 0.0), m, np.array([0])), [0.75, 0.5, 0.0])
    never = m.take(~honest)
    assert np.isnan(alarm_rates(Detector(Line(np.ones(1)), 0.0), never, np.array([0]))[2])
