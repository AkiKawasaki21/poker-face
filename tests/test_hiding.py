"""Hide and seek: alarms must cost what they should, and the network must be able to dodge them."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from pokerface.detectors import Detector, Line, Moments, mismatch_reader
from pokerface.encode import move_orders
from pokerface.family import build
from pokerface.final import MAIN
from pokerface.hiding import Alarms, costs, fresh_alarms, hide, later_costs, look_with_alarms, odds_now, one_alarm, quick_mismatch, together, wrong_moves
from pokerface.imitate import grid, train_moves
from pokerface.measure import look_inside, usable_hands
from pokerface.mismatch import make_pairs
from pokerface.nets import Ensemble
from pokerface.practice import RightMoves
from pokerface.selfplay import Recipe, mistakes, own_odds, train_self_play
from pokerface.situations import leduc_situations


def some(legal, seed):
    x = np.where(legal, np.random.default_rng(seed).random(legal.shape), 0)
    return x / x.sum(1, keepdims=True)


def test_one_changed_decision_changes_the_total_cost_by_exactly_the_predicted_amount():
    s = leduc_situations(3, stakes=((2, 4), (1, 8)))
    a, odds = s.arena, some(s.legal, 0)
    cost = np.where(s.legal, np.random.default_rng(1).random(s.legal.shape), 0)
    player = np.concatenate([b.compiled.player[b.node] for b in a.boards])
    game = np.concatenate([np.full(len(b.node), k) for k, b in enumerate(a.boards)])

    def total(o, r):
        """Average cost per hand for the player who decides in row r, in that game."""
        mine = (player == player[r]) & (game == game[r])
        return (a.worth(o)[1] * a.own_reach(o) * (o * cost).sum(1))[mine].sum()

    later = later_costs(a, odds, cost)
    chance, own = a.worth(odds)[1], a.own_reach(odds)
    checked = 0
    for r in np.random.default_rng(2).choice(len(odds), 25, replace=False):
        for move in np.flatnonzero(s.legal[r]):
            changed = odds.copy()
            changed[r] = np.eye(odds.shape[1])[move]
            worth = cost[r] + later[r]
            assert total(changed, r) - total(odds, r) == pytest.approx(chance[r] * own[r] * (worth[move] - odds[r] @ worth), abs=1e-12)
            checked += later[r, move] > 0
    assert checked > 10


def test_costs_count_alarms_per_move():
    moves = torch.tensor([[[0, 1], [0, 1], [2, 1], [2, 0]]])
    fires = torch.tensor([[[1, 0], [0, 0], [1, 1], [1, 1]]], dtype=torch.bool)
    c = costs(moves, fires, 3)[0]
    assert np.allclose(c, [[0.5, 0, 1.0], [1.0, 1 / 3, 0]])
    # a move that isn't made any more costs what it did the last time, not nothing
    last = np.full((1, 2, 3), 0.7)
    assert np.allclose(costs(moves, fires, 3, last)[0], [[0.5, 0.7, 1.0], [1.0, 1 / 3, 0.7]])


def test_a_network_that_pays_for_alarms_sets_off_fewer():
    s, f = leduc_situations(3, stakes=((2, 4),)), build(3, stakes=((2, 4),))
    recipe = Recipe(rounds=12, average_from=6, settle=4, updates=80, batch=256)
    short = Recipe(rounds=6, average_from=3, settle=2, updates=80, batch=256)
    x0, ok = torch.from_numpy(s.base), torch.from_numpy(s.legal)
    for retrain in (False, True):
        net = train_self_play(s, (0, 1), recipe)
        alarms = fresh_alarms(net, [f, f], "better")
        rate = lambda: look_with_alarms(net, x0, ok, grid(20), alarms)[1].float().mean((1, 2)).numpy()
        before = rate()
        after, last = hide(net, s, f, lambda x: x, "better", alarms, 1.0, retrain, short)
        assert after is net and np.array_equal(last.w, alarms.w) != retrain
        assert (rate() < 0.7 * before).all(), retrain  # the first detector goes off less often
        assert max(s.arena.exact_losses(o)[0] for o in own_odds(net, s.base, s.legal, grid(100))) < 3

def test_a_network_that_must_copy_perfect_play_hides_without_changing_its_moves():
    s, f = leduc_situations(3, stakes=((2, 4),)), build(3, stakes=((2, 4),))
    net = train_moves(s.base, f.prob, s.legal, np.stack([move_orders(f.prob, k, "shuffled") for k in (0, 1)]), [0, 1], 1500, batch=512, focus=0.5)
    x0, ok = torch.from_numpy(s.base), torch.from_numpy(s.legal)
    alarms = fresh_alarms(net, [f, f], "better")
    rate = lambda a: look_with_alarms(net, x0, ok, grid(20), a)[1].float().mean((1, 2)).numpy()
    before, odds = rate(alarms), own_odds(net, s.base, s.legal, grid(100))
    after, last = hide(net, s, f, lambda x: x, "better", alarms, 1.0, False, Recipe(rounds=12, average_from=1, settle=2, updates=80, batch=256), copy=True)
    assert (rate(alarms) < 0.5 * before).all() and np.array_equal(last.w, alarms.w)
    assert np.abs(own_odds(after, s.base, s.legal, grid(100)) - odds)[:, f.reach > 0.01].mean() < 0.02  # it still makes the same moves


def test_a_detector_with_nothing_to_learn_from_stays_as_it_was():
    f = build(3, stakes=((2, 4),))
    net, last = Ensemble.fresh([0], f.base.shape[1] + 1, 3), Alarms(np.ones((1, 128)), np.zeros(1), np.ones(1), np.zeros(1))
    honest = replace(f, bluff=np.zeros_like(f.bluff))
    for name in ("better", "added signals", "mismatch"):
        assert np.array_equal(fresh_alarms(net, [honest], name, last).w, last.w)
        x = fresh_alarms(net, [honest], name)
        assert not x.w.any() and x.b[0] < 0  # without an earlier one, it never fires


def test_a_silent_detector_never_fires_and_never_breaks_a_network():
    X = np.random.default_rng(0).normal(size=(60, 4))
    kinds = [np.arange(60) % 3 == k for k in range(3)]  # bluffs, strong raises, honest moves
    m = Moments(X, ~kinds[2], ~kinds[1], kinds[1], *kinds, np.arange(60), np.zeros(60, int), np.zeros(60, int))
    a = together([one_alarm(d, m) for d in (None, Detector(Line(np.zeros(4)), 1.0), Detector(Line(np.array([1.0, 0, 0, 0])), 0.5))])
    assert all(np.isfinite(x).all() for x in vars(a).values()) and (a.size > 0).all()
    assert (a.b[:2] < 0).all() and not a.w[:2].any() and a.w[2].any() and a.b[2] == -0.5 and not a.edge[:2].any()
    told = Moments(np.c_[kinds[0] * 1.0, X[:, 1:]], *(getattr(m, k) for k in list(vars(m))[1:]))
    assert one_alarm(Detector(Line(np.array([1.0, 0, 0, 0])), 0.5), told)[-1] == pytest.approx(0.5)  # it is always right


def test_looking_in_portions_sees_the_same(six_ranks):
    net, f = six_ranks
    s = leduc_situations(6)
    alarms = fresh_alarms(net, [f], "better")
    moves, fires = look_with_alarms(net, torch.from_numpy(s.base), torch.from_numpy(s.legal), grid(8), alarms)
    assert len(s.base) > 3 * 2048 and np.array_equal(odds_now(net, s, grid(8)), own_odds(net, s.base, s.legal, grid(8)))
    for j, u in enumerate(grid(8)):
        out, acts = net(torch.from_numpy(np.c_[s.base, np.full(len(s.base), u)].astype(np.float32)), layers=True)
        assert np.array_equal(moves[0, j].numpy(), np.where(s.legal, out[0].detach().numpy(), -np.inf).argmax(1))
        assert (fires[0, j].numpy() == (acts[-1][0].detach().numpy() @ alarms.w[0] + alarms.b[0] > 0)).mean() > 0.9999
    right = RightMoves(f.prob[None], move_orders(f.prob, 0, "shuffled")[None], "cpu")
    assert np.array_equal(wrong_moves(moves, right, grid(8)), mistakes(moves, right, grid(8)))


@pytest.fixture(scope="module")
def six_ranks():
    f = build(6)
    net = train_moves(f.base, f.prob, f.legal, np.stack([move_orders(f.prob, 0, "shuffled")]), [0], 2500, batch=1024, focus=0.5)
    return net, f


def test_the_cheap_version_of_detector_7_points_the_same_way(six_ranks):
    net, f = six_ranks
    rows, h = usable_hands(net, f, 400)
    p = make_pairs(h)
    full = mismatch_reader(p, look_inside(net, f, rows, h, p, lambda who, x, bet, logits, acts: {MAIN: acts[-1]}, average=False)[MAIN]).w
    quick = quick_mismatch(net, f).w
    X = net(torch.from_numpy(np.c_[f.base, np.full(len(f.base), 0.4)].astype(np.float32)), layers=True)[1][-1][0].detach().numpy()
    assert np.corrcoef(X @ full, X @ quick)[0, 1] > 0.8  # they sort the network's activity nearly the same way


def test_retraining_detector_7_or_5_every_round_works(six_ranks):
    net, f = six_ranks
    for name in ("mismatch", "added signals"):
        a = fresh_alarms(net, [f], name)
        assert a.w.any() and np.isfinite(a.w).all() and a.size[0] > 0

