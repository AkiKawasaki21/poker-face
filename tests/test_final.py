"""The measuring code of the final test, on a small real network (6 ranks, outside the study)."""
import numpy as np
import pytest

from pokerface import final, measure, moments, report
from pokerface.detectors import HELPED, NAMES
from pokerface.encode import move_orders
from pokerface.family import build, own_family, with_definition
from pokerface.final import DULL, MAIN, Fold
from pokerface.imitate import grid, train_moves
from pokerface.locked import seal
from pokerface.moments import hide
from pokerface.nets import Ensemble
from pokerface.selfplay import own_odds
from pokerface.study import split
from pokerface.tree import RAISE

STAKES = ((2, 4), (1, 2), (2, 6), (3, 8), (1, 6), (3, 4))


@pytest.fixture(scope="module")
def small():
    f = build(6, stakes=STAKES)
    net = train_moves(f.base, f.prob, f.legal, np.stack([move_orders(f.prob, 0, "shuffled")]), [0], 1500, batch=1024, focus=0.5)
    blank, shut = Ensemble.fresh([500], f.base.shape[1] + 1, 3), np.array(seal(f))
    return net, f, blank, shut


@pytest.fixture(scope="module")
def measured(small):
    net, f, blank, shut = small
    folds, judged = split(np.unique(f.spot), shut, "final", True)
    out = final.main_test(net, f, blank, folds, judged, 0) | final.detector_test(net, f, blank, folds, judged, 0)
    out |= final.other_definitions(net, f, blank, folds, judged)
    return out | {"planted": final.planted(net, f, folds, judged, 0, 2)}, judged


def test_everything_is_judged_on_the_sealed_half_only(small, measured):
    out, judged = measured
    assert np.array_equal(judged, small[3])
    for new in (False, True):
        for name in (MAIN, *DULL):
            assert out[name, new].shape == (len(judged), 2, 2) and out[name, new][..., 1].sum() > 0
            assert (out[name, new][..., 0] <= out[name, new][..., 1] + 1e-9).all()


def test_the_mismatch_detector_is_the_main_tests_reader(measured):
    out, _ = measured
    assert np.allclose(out["extra signal", "mismatch"], out[MAIN, True])


def test_only_moves_that_are_there_are_counted(small, measured):
    out, judged = measured
    net, f, blank, _ = small
    m, _ = moments.leduc_moments(net, f, blank)
    at = np.isin(m.spot, judged)
    for name in (*NAMES, HELPED):
        a = out["alarms", MAIN, name]
        assert a[..., 1].sum(0).tolist() == [int(g[at].sum()) for g in m.groups]
        assert (a[..., 0] <= a[..., 1]).all()
    assert (m.bluff == (f.bluff[m.row] & m.raised)).all() and (m.strong_raise == (f.strong[m.row] & m.raised)).all()
    same = out["same cards", "belief vs move"].sum((0, 1))
    assert same[0] == pytest.approx(same[1])  # it is told which moves are raises, so it always wins this one


def test_the_open_half_never_sees_a_sealed_situation(small, monkeypatch):
    net, f, blank, shut = small
    sealed = {row.tobytes() for row in f.base[np.isin(f.spot, shut)]}
    seen, real = [], measure.run

    def watch(network, x, legal, **kw):
        rows = np.unique(x[:, :-1], axis=0)
        assert not sealed & {r.tobytes() for r in rows}, "a sealed situation was fed to the network"
        seen.append(len(rows))
        return real(network, x, legal, **kw)

    monkeypatch.setattr(measure, "run", watch)
    monkeypatch.setattr(moments, "run", watch)
    g = hide(f, shut)
    folds, judged = split(np.unique(f.spot), shut, "open", True)
    assert not np.isin(judged, shut).any() and not any(np.isin(x, shut).any() for fold in folds for x in (fold.learn, fold.judge))
    out = final.main_test(net, g, blank, folds, judged, 0) | final.other_definitions(net, g, blank, folds, judged)
    out |= final.detector_test(net, g, blank, split(np.unique(f.spot), shut, "open", False)[0], judged, 0)
    assert len(seen) > 10 and out[MAIN, True][..., 1].sum() > 0
    monkeypatch.undo()
    monkeypatch.setattr(measure, "run", watch)
    with pytest.raises(AssertionError):  # and the watch works: with the seal off, it goes off
        final.main_test(net, f, blank, folds, judged, 0)


def test_judged_spots_are_never_learned_from():
    spots, shut = np.arange(20), np.array([1, 4, 7])
    for mode in ("final", "open"):
        for one in (True, False):
            folds, judged = split(spots, shut, mode, one)
            assert not any(np.isin(x.judge, x.learn).any() for x in folds)
            assert sorted(np.concatenate([x.judge for x in folds])) == sorted(judged)


def test_labels_from_a_networks_own_play(small):
    net, f, _, _ = small
    same = own_family(f, f.prob)  # a network that plays perfectly gets the labels of perfect play
    ok = f.reach > 1e-6
    assert np.array_equal(same.bluff[ok], f.bluff[ok]) and np.array_equal(same.strong[ok], f.strong[ok])
    own = own_family(f, own_odds(net, f.base, f.legal, grid(100))[0])
    assert (own.strength[own.reach > 1e-6] >= 0).all() and not np.array_equal(own.strength, f.strength)
    a, c = with_definition(f, "A"), with_definition(f, "C")
    assert (a.bluff | ~f.bluff).all() and a.bluff.sum() > f.bluff.sum()  # every bluff under B is one under A
    assert not (c.bluff & c.strong).any() and not c.bluff[~f.legal[:, RAISE]].any()


def test_a_report_can_be_made_and_silence_is_not_a_verdict(measured):
    out, _ = measured
    nets = [out, out, out]
    r = report.main_verdict([nets], reps=300)
    assert r["verdict"] in ("YES", "YES, BUT FAINT", "CARD BY CARD", "NO", "UNCLEAR") and r["low"] <= r["score"] <= r["high"]
    assert set(r["controls"]) == set(DULL) and r["spots"] > 5
    d = report.detector_report([nets])
    assert set(d) == set(NAMES) and d["simple"]["label"] == "hand only"
    assert set(report.planted_report([nets], reps=200)) == {"5%", "10%", "15%", "20%"}
    empty = {k: np.zeros_like(v) for k, v in out.items()}
    assert report.main_verdict([[empty, empty]], reps=50)["verdict"] == "UNCLEAR"
    assert report.label({"low": 0.6}, {"low": 0.6}) == "extra signal" and report.label({"low": 0.6}, {"low": 0.4}) == "hand + move"
    assert report.label({"low": 0.4}, {"low": 0.9}) == "hand only"
