"""The measuring code of the final test, on a small real network (6 ranks, outside the study)."""
import numpy as np
import pytest

from pokerface import final, measure, moments, report, study
from pokerface.detectors import HELPED, NAMES
from pokerface.encode import move_orders
from pokerface.family import build, own_family, with_definition
from pokerface.final import DULL, HIGHER, MAIN
from pokerface.imitate import grid, train_moves
from pokerface.locked import seal
from pokerface.moments import dice_table, hide
from pokerface.nets import Ensemble
from pokerface.selfplay import own_odds
from pokerface.stage3 import perfect_odds, situations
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
    folds, judged = split(np.unique(f.spot), shut, "final")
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
    folds, judged = split(np.unique(f.spot), shut, "open")
    assert not np.isin(judged, shut).any() and not any(np.isin(x, shut).any() for fold in folds for x in (fold.learn, fold.judge))
    out = final.main_test(net, g, blank, folds, judged, 0) | final.other_definitions(net, g, blank, folds, judged)
    out |= final.detector_test(net, g, blank, split(np.unique(f.spot), shut, "open", 3)[0], judged, 0)
    assert len(seen) > 10 and out[MAIN, True][..., 1].sum() > 0
    monkeypatch.undo()
    monkeypatch.setattr(measure, "run", watch)
    with pytest.raises(AssertionError):  # and the watch works: with the seal off, it goes off
        final.main_test(net, f, blank, folds, judged, 0)


def test_judged_spots_are_never_learned_from():
    spots, shut = np.arange(20), np.array([1, 4, 7])
    for mode in ("final", "open"):
        for k in (None, 3):
            folds, judged = split(spots, shut, mode, k)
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


def test_a_report_on_two_games_and_silence_is_not_a_verdict(measured):
    out, _ = measured
    two, names = [[out, out, out], [out, out]], ("leduc5", "leduc8")
    r = report.main_verdict(two, names, reps=300)
    assert r["verdict"] in ("YES", "YES, BUT FAINT", "CARD BY CARD", "NO", "UNCLEAR") and r["low"] <= r["score"] <= r["high"]
    assert set(r["controls"]) == set(DULL) and r["spots"] == 2 * r["spots per game"]["leduc5"] > 10 and not r["left out"]
    d = report.detector_report(two)
    assert set(d) == set(NAMES) and d["simple"]["label"] == "hand only"
    p = report.planted_report(two, reps=200)
    assert set(p) == {"5%", "10%", "15%", "20%"}
    empty = {k: np.zeros_like(v) for k, v in out.items()}
    assert report.main_verdict([[empty, empty]], names, reps=50)["verdict"] == "UNCLEAR"
    assert report.planted_report([[empty, empty]], reps=50)["20%"]["found"] == 0


def test_a_game_that_cant_be_judged_is_left_out_by_name(measured):
    out, _ = measured
    one_sided = {k: np.where(np.arange(2)[None, :, None] == 0, v, 0) if isinstance(k, tuple) and v.shape[1:] == (2, 2) else v for k, v in out.items()}
    empty = {k: np.zeros_like(v) for k, v in out.items()}
    alone = report.main_verdict([[out, out]], ("leduc8",), reps=300)
    for thin in (one_sided, empty):
        r = report.main_verdict([[thin, thin], [out, out]], ("leduc5", "leduc8"), reps=300)
        assert r["left out"] == ["leduc5"] and r["spots"] == alone["spots"] and r["score"] == pytest.approx(alone["score"])


def test_no_verdict_if_weighing_costs_too_much(measured):
    out, _ = measured
    yes = out | {(MAIN, new): np.stack([out[MAIN, new][..., 1]] * 2, -1) for new in (True, False)}  # always right
    names, costly = ("leduc5", "leduc8"), yes | {"worth": np.array([100.0, 30.0])}
    assert report.decide([[yes, yes], [yes, yes]], 300) == "YES" and report.main_verdict([[yes, yes]], names[:1], 300)["kept after weighing"]["leduc5"] > 0.5
    assert report.decide([[yes, yes], [costly, costly]], 300) == "UNCLEAR"
    assert report.decide([[costly, costly]], 300, ("plain",)) != "UNCLEAR" or report.decide([[yes, yes]], 300, ("plain",)) == "UNCLEAR"  # plain scoring doesn't weigh
    left_out = costly | {k: np.zeros_like(v) for k, v in out.items() if isinstance(k, tuple)}
    assert report.decide([[left_out, left_out], [yes, yes]], 300) == "YES"


def test_higher_cards_are_a_part_of_the_main_score(measured):
    out, _ = measured
    whole = out[MAIN, True]
    assert (out[HIGHER, True] <= whole + 1e-12).all()  # hardly ever happens in a copy of perfect play
    a_fifth = out | {(HIGHER, True): whole / 5}
    r = report.higher_cards([[a_fifth, a_fifth]], reps=300)
    main = report.main_verdict([[a_fifth, a_fifth]], ("leduc6",), reps=300)
    assert r["share of the score"] == pytest.approx(0.2) and r["score"] == pytest.approx(main["score"]) and r["low"] == pytest.approx(main["low"])
    nothing = out | {(HIGHER, True): np.zeros_like(whole)}
    r = report.main_verdict([[nothing, nothing]], ("leduc6",), reps=300)
    assert r[HIGHER]["too little to judge"] and r[HIGHER]["share of the score"] == 0
    yes = nothing | {(MAIN, new): np.stack([out[MAIN, new][..., 1]] * 2, -1) for new in (True, False)}
    r = report.main_verdict([[yes, yes]], ("leduc6",), reps=300)
    assert r["verdict"] == "YES" and r["in words"] == "an extra signal, and we can't tell hand strength from card height"


def test_the_new_networks_give_the_answer_and_the_first_lines_compare(measured, monkeypatch):
    out, _ = measured
    yes = out | {(name, new): np.stack([out[MAIN, new][..., 1]] * 2, -1) for name in (MAIN,) for new in (True, False)}
    yes |= {(HIGHER, True): yes[MAIN, True] / 5}
    no = out | {(MAIN, new): np.stack([out[MAIN, new][..., 1] / 2, out[MAIN, new][..., 1]], -1) for new in (True, False)}
    first, new = {"A": no, "B": no, "C": no, "D": yes}, {"A": no, "B": yes}
    measured = {(k, "leduc6"): [x, x] for k, x in first.items()} | {(k, "leduc6", "new"): [x, x] for k, x in new.items()}
    measured |= {("A", "dice5"): [], ("B", "dice5"): [], ("both", "leduc6+dice5"): []}
    monkeypatch.setattr(report, "REPS", 300)
    monkeypatch.setattr(report, "skill", lambda kind, name, seeds: {name: {"median exact loss": 0.01, "target": 0.03, "target met": True}})
    monkeypatch.setattr(report, "usual_checks", lambda games, names: {})
    monkeypatch.setattr(report, "detector_report", lambda games: {})
    monkeypatch.setattr(report, "other_game_report", lambda networks: {})
    r = report.summarise(study.REHEARSAL, "final", measured)
    assert next(iter(r)) == "in short" and r["seeds"] == list(range(20, 26)) and r["new networks"]["seeds"] == list(range(3020, 3026))
    a, b = r["answer"]["A"], r["answer"]["B"]
    assert not a["verdict"].startswith("YES") and a["first networks"]["new scoring"]["agrees"]
    assert b["verdict"] == "YES" and b["in words"] == "an extra signal that depends on hand strength"
    assert not b["first networks"]["new scoring"]["agrees"]
    assert r["in short"][0].startswith("Do the first networks agree with the new ones? With the new scoring: type A yes, type B no.")
    assert "THE ANSWER for type B" in " ".join(r["in short"]) and "Smallest planted signal" in " ".join(r["in short"])
    assert set(r["new networks"]["main"]) == {"A", "B"} and set(r["main"]) == set("ABCD")
    report.show(r)  # and it can be printed


def test_a_faint_yes_agrees_with_a_yes():
    assert report.agree("YES", "YES, BUT FAINT") and report.agree("NO", "NO")
    assert not report.agree("NO", "UNCLEAR") and not report.agree("YES, BUT FAINT", "CARD BY CARD")


def test_labels_and_the_smallest_signal():
    around = lambda x: np.append(x, np.random.default_rng(0).normal(x, 0.02, 2000))  # a score and its draws
    sure = {"low": 0.6}
    assert report.label(sure, around(0.7), [around(0.5)]) == "extra signal"
    assert report.label(sure, around(0.7), [around(0.68)]) == "hand + move"  # a dull reader does as well
    assert report.label(sure, around(0.52), []) == report.label(sure, None, []) == "hand + move"
    assert report.label({"low": 0.4}, around(0.9), []) == "hand only"
    found = lambda *x: {s: {"found": f} for s, f in zip(("5%", "10%", "15%", "20%"), x)}
    assert report.smallest_found(found(0.1, 0.9, 1, 1)) == "10%" and report.smallest_found(found(0.9, 0.5, 1, 1)) == "15%"
    assert report.smallest_found(found(0, 0, 0, 0.7)) == "above 20%"


def test_carrying_detectors_over_works_when_some_networks_lack_detector_7():
    """This would have crashed the final test after everything had been measured."""
    rng = np.random.default_rng(0)
    points = lambda spots: np.stack([rng.integers(0, 9, (spots, 3)), np.full((spots, 3), 10)], -1).astype(float)
    ways = {w: n for w, n in zip(report.WAYS, (12, 20))}
    networks = [{(w, name): points(n) for w, n in ways.items() for name in NAMES if name != "mismatch" or "Leduc," in w} for _ in range(4)]
    r = report.other_game_report(networks, reps=100)
    assert set(r) == set(NAMES) and report.WAYS[1] not in r["mismatch"] and report.WAYS[1] in r["simple"]


def quick_network(name, steps=700):
    s = situations(name)
    prob = perfect_odds(name, s)
    return train_moves(s.base, prob, s.legal, np.stack([move_orders(prob, 0, "shuffled")]), [0], steps, batch=1024, focus=0.5)


def test_detectors_are_carried_between_two_games(monkeypatch):
    net = quick_network("leduc6+dice5")
    monkeypatch.setattr(study.Ensemble, "load", lambda folder, seeds: net)
    out = study.measure_both(study.REHEARSAL, "final", 0)
    assert out["silent"] in (0, 1) and out["learned Leduc, used on dice", "mismatch"][..., 1].sum() > 0
    assert ("learned dice, used on Leduc", "simple") in out and ("learned dice, used on Leduc", "mismatch") not in out
    monkeypatch.setattr(final, "enough", lambda p: False)  # a network with too few clean comparisons
    thin = study.measure_both(study.REHEARSAL, "open", 0)
    assert thin["silent"] == 1 and thin["learned Leduc, used on dice", "mismatch"][..., 0].sum() == 0
    r = report.other_game_report([out, out], reps=50)
    assert set(r) == set(NAMES)


@pytest.mark.parametrize("kind", ["A", "B"])
def test_the_usual_checks_in_liars_dice(kind, monkeypatch):
    net = quick_network("dice5")
    monkeypatch.setattr(study.Ensemble, "load", lambda folder, seeds: net)
    _, _, shut = study.dice_game(study.REHEARSAL)
    for mode in ("final", "open"):
        out = study.measure_dice(study.REHEARSAL, mode, kind, 0)
        assert ("alarms", MAIN, "mismatch") not in out and out["alarms", MAIN, "simple"][..., 1].sum() > 50
        r = report.usual_checks([[out, out]], NAMES[:-1])
        assert 0 <= r["simple"]["checks"]["unseen situations"]["low"] <= 1
    g, key, _ = study.dice_game(study.REHEARSAL)
    s = situations("dice5")
    m, _ = moments.dice_moments(net, dice_table(g, key, s.base, s.legal, 0).without(shut), Ensemble.fresh([9], s.base.shape[1] + 1, s.legal.shape[1]))
    assert not np.isin(m.spot, shut).any()
    assert not (m.bluff & m.strong_raise).any() and not (m.bluff & ~m.raised).any() and not (m.weak & m.strong).any()


def test_a_measurement_is_only_reused_if_nothing_changed(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"1"), b.write_bytes(b"2")
    before = study.fingerprint(a, b)
    assert study.fingerprint(a, b) == before
    b.write_bytes(b"3")
    assert study.fingerprint(a, b) != before
