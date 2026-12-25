"""Self-play networks, and networks that play more than one game."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from pokerface import cfr
from pokerface.arena import nudge
from pokerface.encode import move_from_private
from pokerface.family import build
from pokerface.labels import answer_key
from pokerface.practice import RightMoves
from pokerface.selfplay import Goal, Recipe, draw, train_self_play
from pokerface.situations import both_situations, dice_situations, leduc_situations
from pokerface.stage3 import loss_in, perfect_odds, situations

ROOT = Path(__file__).resolve().parents[1]


def some_strategy(legal, seed=0):
    x = np.where(legal, np.random.default_rng(seed).random(legal.shape), 0)
    return x / np.maximum(x.sum(1, keepdims=True), 1e-12)  # all 0 where no move is legal


def test_move_values_and_losses_match_the_answer_key():
    s = leduc_situations(3, stakes=((2, 4), (1, 8)))
    odds = some_strategy(s.legal)
    value, chance = s.arena.worth(odds)
    for k, g in enumerate(s.games):
        sigma = s.arena.sigma(k, odds)
        key, rows = answer_key(g, sigma), s.arena.rows[k]
        assert np.allclose(np.nan_to_num(key.value), value[rows], atol=1e-12)
        assert np.allclose(key.opp_reach, chance[rows], atol=1e-12)
        assert np.array_equal(key.legal, s.legal[rows]) and np.allclose(key.prob, odds[rows])
        assert s.arena.exact_losses(odds)[k] == pytest.approx(cfr.exploitability(g, sigma), abs=1e-12)
    assert np.allclose(s.arena.odds([s.arena.sigma(k, odds) for k in range(2)]), odds)


def test_situations_are_in_the_order_of_the_answer_key():
    f, s = build(3), leduc_situations(3)
    assert np.array_equal(f.base, s.base) and np.array_equal(f.legal, s.legal)
    assert np.allclose(perfect_odds("leduc3", s), f.prob)


def test_one_network_can_be_scored_in_both_games():
    both, a, b = both_situations(3, 4), leduc_situations(3), dice_situations(4)
    odds = some_strategy(both.legal)
    n = len(a.base)
    assert not both.legal[:n, 3:].any() and not both.legal[n:, :3].any()
    losses = both.arena.exact_losses(odds)
    assert np.allclose(losses[:12], a.arena.exact_losses(odds[:n, :3]))
    assert np.allclose(losses[12:], b.arena.exact_losses(odds[n:, 3:]))
    assert loss_in("leduc3+dice4", losses, "leduc3") == pytest.approx(losses[:12].mean())
    assert loss_in("leduc3+dice4", losses, "dice4") == losses[12]
    assert len(np.unique(both.base, axis=0)) == len(both.base)  # no two situations look alike
    assert situations("leduc3+dice4").base.shape == both.base.shape


def test_perfect_play_scores_as_perfect_in_both_games():
    s = situations("leduc3+dice4")
    assert s.arena.exact_losses(perfect_odds("leduc3+dice4", s)).max() < 1e-5


def test_nudging_favours_better_moves_and_never_an_illegal_one():
    legal = np.array([[True, True, False], [True, True, True]])
    even = legal / legal.sum(1, keepdims=True)
    out = nudge(even, np.array([[1.0, 0.0, 9.0], [0.0, 0.0, 0.5]]), legal, step=1.0, pull=0.1)
    assert np.allclose(out.sum(1), 1) and out[0, 2] == 0
    assert out[0, 0] > out[0, 1] and out[1, 2] > out[1, 0] == out[1, 1]
    calm = nudge(np.array([[0.9, 0.1, 0.0]]), np.zeros((1, 3)), legal[:1], step=1.0, pull=1.0)
    assert 0.5 < calm[0, 0] < 0.9  # with nothing to gain, the pull is towards playing evenly


def test_half_of_the_practice_goes_to_its_own_mistakes():
    us, wrong = (np.arange(32) + 0.5) / 32, np.zeros((32, 100), bool)
    wrong[16:20, 7] = True  # in situation 7 it makes the first move a little too long
    rows, u = draw(np.random.default_rng(0), wrong, us, 4000, 0.5)
    here = rows == 7
    assert 0.45 < here.mean() < 0.57
    near = (u[here] > 14.4 / 32) & (u[here] < 21.6 / 32)
    assert near.mean() > 0.9 and 0.05 < (u[here] < 0.5).mean() < 0.4  # mostly there, on both sides
    assert (draw(np.random.default_rng(0), ~wrong & False, us, 4000, 0.5)[0] == 7).mean() < 0.03


@pytest.mark.parametrize("device", ["cpu", pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no graphics chip"))])
def test_right_moves_are_the_same_everywhere_even_next_to_one(device):
    rng, n = np.random.default_rng(0), 500
    odds = np.stack([some_strategy(rng.random((n, 4)) < 0.7, k) for k in range(3)])  # some rows have few moves
    odds[:, 0] = [0.5, 0.5, 0, 0]
    odds = np.where(odds.sum(2, keepdims=True) > 0, odds, 0.25)
    orders = np.stack([np.argsort(rng.random((n, 4)), 1) for _ in range(3)])
    rows, u = rng.integers(0, n, (3, 4000)), rng.random((3, 4000))
    u[:, 0], rows[:, 0] = 1 - 1e-12, 0  # becomes exactly 1 as a 32-bit number
    pick = RightMoves(odds, orders, device)
    got = pick(torch.from_numpy(rows).to(device), torch.from_numpy(u).to(pick.dtype).to(device)).cpu().numpy()
    want = np.stack([move_from_private(odds[k][rows[k]], u[k], orders[k][rows[k]]) for k in range(3)])
    assert (got == want).mean() > (0.9999 if device == "mps" else 0.99999999)
    assert (np.take_along_axis(odds[np.arange(3)[:, None], rows], got[..., None], 2) > 0).all()  # never a move with no odds


def test_the_network_settles_on_the_average_of_its_aims():
    s = leduc_situations(3, stakes=((2, 4),))
    goal, aims, says = Goal(s.arena, Recipe(average_from=2)), [], []
    for t in range(1, 5):
        goal.learn_from(some_strategy(s.legal, t), t)
        aims.append(goal.aim)
        says.append(t * s.arena.own_reach(goal.aim)[:, None] if t >= 2 else 0)
    goal.settle()
    assert np.allclose(goal.aim, sum(w * a for w, a in zip(says, aims)) / sum(says))


def test_self_play_learns_and_a_seed_is_the_same_in_any_company():
    s = leduc_situations(3, stakes=((2, 4),))
    recipe = Recipe(rounds=15, average_from=8, settle=6, updates=60, batch=256)
    curve = []
    pair = train_self_play(s, (0, 1), recipe, report=lambda t, odds, aim: curve.append(s.arena.exact_losses(odds[0])[0]))
    alone = train_self_play(s, (1,), recipe)
    assert curve[-1] < 0.7 * s.arena.exact_losses(s.legal / s.legal.sum(1, keepdims=True))[0]
    for a, b in zip(pair.parameters(), alone.parameters()):
        assert np.allclose(a[1].detach(), b[0].detach(), atol=1e-4)


def test_self_play_never_sees_a_solution_a_hand_strength_or_a_bluff():
    code = """
import builtins, sys
import numpy as np
opened = []
real_open, real_load = builtins.open, np.load
builtins.open = lambda f, *a, **k: (opened.append(str(f)), real_open(f, *a, **k))[1]
np.load = lambda f, *a, **k: (opened.append(str(f)), real_load(f, *a, **k))[1]
from pokerface import cfr
def refuse(*a, **k): raise AssertionError("self-play asked for a solution")
cfr.solve = cfr._solve = refuse
from pokerface.selfplay import Recipe, train_self_play
from pokerface.situations import dice_situations, leduc_situations
for s in (leduc_situations(3), dice_situations(3)):
    train_self_play(s, (0,), Recipe(rounds=2, average_from=1, settle=1, updates=2))
known = {"solutions", "labels", "bluffs", "dice_key", "family", "questions", "mismatch", "detect", "lp"}
print(sorted(known & {m.split(".")[-1] for m in sys.modules if m.startswith("pokerface.")}), [f for f in opened if "/data/" in f])
"""
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    assert r.stdout.strip().splitlines()[-1] == "[] []"
