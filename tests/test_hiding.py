"""Hide and seek: alarms must cost what they should, and the network must be able to dodge them."""
import numpy as np
import pytest
import torch

from pokerface.family import build
from pokerface.hiding import costs, fresh_alarms, hide, later_costs, look_with_alarms
from pokerface.imitate import grid
from pokerface.selfplay import Recipe, own_odds, train_self_play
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
        hide(net, s, f, lambda x: x, "better", alarms, 1.0, retrain, short)
        assert (rate() < 0.7 * before).all(), retrain  # the first detector goes off less often
        assert max(s.arena.exact_losses(o)[0] for o in own_odds(net, s.base, s.legal, grid(100))) < 3
