"""How the networks hide: the measurements of PLAN.md, section 13, item 28."""
import numpy as np
import pytest

from pokerface.detectors import Detector, Line, Moments, alarm_level
from stage7.how_hidden import change_inside, gap, new_level, order_table, ranking, report


def moments(score, kind, spot):
    """One unit inside, which is the score itself. kind: 0 bluff, 1 strong raise, 2 honest move."""
    kind, n = np.asarray(kind), len(score)
    return Moments(np.asarray(score, float)[:, None], kind < 2, kind != 1, kind == 1, kind == 0, kind == 1, kind == 2, np.arange(n), np.asarray(spot), np.zeros(n, int))


def some(rng, n=400, spots=6, apart=1.0, shift=0.0):
    kind = rng.integers(3, size=n)
    return moments(rng.normal(size=n) + apart * (kind == 0) + shift, kind, rng.integers(spots, size=n))


ONE = Line(np.ones(1))


def test_ranking_is_the_share_of_pairs_in_the_right_order():
    rng = np.random.default_rng(0)
    m, spots = some(rng), np.arange(6)
    slow = []
    for other in (m.strong_raise, m.honest):
        a, b = m.X[m.bluff, 0][:, None], m.X[other, 0][None]
        slow.append(((a > b) + 0.5 * (a == b)).mean())
    assert ranking(order_table(ONE, m, spots), np.ones((1, 6)))[0] == pytest.approx(np.mean(slow))


def test_ranking_can_draw_spots_again():
    """Drawing a spot twice is the same as having its moments twice."""
    m, spots = some(np.random.default_rng(1)), np.arange(6)
    q = np.array([2.0, 0, 1, 1, 1, 1])
    twice = np.concatenate([np.flatnonzero(m.spot == s) for s, k in enumerate(q) for _ in range(int(k))])
    assert ranking(order_table(ONE, m, spots), q[None])[0] == pytest.approx(ranking(order_table(ONE, m.take(twice), spots), np.ones((1, 6)))[0])


def test_ties_and_a_silent_score_give_a_coin():
    m = moments(np.zeros(9), [0, 1, 2] * 3, np.arange(9) % 3)
    assert ranking(order_table(ONE, m, np.arange(3)), np.ones((1, 3)))[0] == 0.5


def test_a_shift_leaves_the_order_and_a_new_level_repairs_it():
    """This is the whole point: a score that slides down as a whole is silent, not blind."""
    rng = np.random.default_rng(2)
    open_, closed = some(rng, 3000, apart=3.0), some(rng, 3000, apart=3.0)
    d = Detector(ONE, alarm_level(open_.X[:, 0], open_))
    slid = lambda m: Moments(m.X - 50, *(getattr(m, f) for f in list(m.__dataclass_fields__)[1:]))
    spots = np.arange(6)
    assert not (d.score(slid(closed).X, closed.raised) > d.level).any()
    assert ranking(order_table(ONE, slid(closed), spots), np.ones((1, 6))) == pytest.approx(ranking(order_table(ONE, closed, spots), np.ones((1, 6))))
    assert new_level(d, slid(open_)).level == pytest.approx(d.level - 50)
    assert gap(ONE, slid(closed), 1.0) == pytest.approx(gap(ONE, closed, 1.0))


def test_change_inside_is_split_the_right_way():
    """Two units: one raises the score and goes quiet, one lowers it and gets louder. Everything moves alike."""
    rng = np.random.default_rng(3)
    before = rng.random((50, 2)) + [4, 1]
    after = before + [-3, 1]
    c = change_inside(np.array([1.0, -1.0]), before, after, np.arange(50) % 5, np.arange(5), size=2.0)
    total = c.sum(0)
    n, moved, squared, up, down = total
    assert n == 50 and moved / n == pytest.approx(-2) and up / n == pytest.approx(-1.5) and down / n == pytest.approx(-0.5)
    assert (moved / n) ** 2 / (squared / n) == pytest.approx(1)  # the same for every move
    uneven = change_inside(np.array([1.0, 0.0]), before, before + rng.normal(size=(50, 2)), np.arange(50) % 5, np.arange(5), size=1.0).sum(0)
    assert (uneven[1] / 50) ** 2 / (uneven[2] / 50) < 0.3


def network(rng, shift):
    m, after, spots = some(rng, apart=2.0), some(rng, apart=2.0, shift=shift), np.arange(6)
    d = Detector(ONE, alarm_level(m.X[:, 0], m))
    from pokerface.final import alarms
    count = lambda d, m: alarms(d, m.X, m, spots)
    return {"start order": order_table(ONE, m, spots), "end order": order_table(ONE, after, spots), "start": count(d, m), "old level": count(d, after),
            "new level": count(new_level(d, after), after), "change": change_inside(np.ones(1), m.X, m.X + shift, m.spot, spots, 1.0),
            "gap": [gap(ONE, m, 1.0), gap(ONE, after, 1.0)], "follows": 0.9, "size": 1.0}


def test_report_says_silent_but_not_blind():
    rng = np.random.default_rng(4)
    r = report([network(rng, -30.0) for _ in range(10)], reps=300)
    assert r["old level"]["score"] == 0.5 and r["still ranks"] and r["works again"] and r["edge back"] == pytest.approx(1, abs=0.15)
    assert r["ranking at the end"]["score"] == pytest.approx(r["ranking at the start"]["score"], abs=0.04)
    assert r["shift of the score"]["score"] == pytest.approx(-30) and r["the same for every move"]["score"] == pytest.approx(1)
    for k in ("ranking at the start", "ranking at the end", "old level", "new level"):
        assert r[k]["low"] <= r[k]["score"] <= r[k]["high"]


def test_report_says_blind_if_the_order_is_gone():
    rng = np.random.default_rng(5)
    nets = [network(rng, 0.0) for _ in range(10)]
    for n in nets:
        noise = some(rng, apart=0.0)
        n["end order"] = order_table(ONE, noise, np.arange(6))
        n["new level"][:, :, 0] = n["new level"][:, :, 1] * 0.5
    r = report(nets, reps=300)
    assert not r["still ranks"] and not r["works again"]
