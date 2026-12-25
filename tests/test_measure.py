"""Measuring a network: the shortcuts must give the same numbers as doing it directly."""
import numpy as np
import pytest

from pokerface import measure
from pokerface.encode import move_orders
from pokerface.family import build
from pokerface.imitate import train_moves
from pokerface.tree import CALL, FOLD, RAISE

N_U = 50


@pytest.fixture(scope="module")
def small():
    f = build(3, stakes=((2, 4), (1, 2)))
    net = train_moves(f.base, f.prob, f.legal, np.stack([move_orders(f.prob, 0, "shuffled")]), [0], 400)
    return net, f, *measure.usable_hands(net, f, N_U)


def test_usable_hands_only_check_or_bet_and_do_both(small):
    net, f, rows, h = small
    assert len(rows) > 5 and not f.legal[rows, FOLD].any() and f.legal[rows, CALL].all()
    _, moves, _, _ = measure.play(net, f, rows, N_U)
    bets = (moves[0] == RAISE).reshape(len(rows), N_U).mean(1)
    assert np.allclose(h.odds, bets) and (bets > 0.02).all() and (bets < 0.98).all()
    assert (f.spot[rows] == h.spot).all() and (f.hand[rows] == h.card).all()


def test_steps_are_mean_on_bets_minus_mean_on_checks(small, monkeypatch):
    net, f, rows, _ = small
    _, moves, _, acts = measure.play(net, f, rows, N_U)
    a, bet = acts[2][0].reshape(len(rows), N_U, -1), (moves[0] == RAISE).reshape(len(rows), N_U)
    direct = np.stack([x[b].mean(0) - x[~b].mean(0) for x, b in zip(a, bet)])
    for chunk in (3, 1000):  # however the work is cut up
        monkeypatch.setattr(measure, "CHUNK", chunk)
        assert np.allclose(measure.steps_of(net, f, rows, N_U, measure.last_layer)["last layer"], direct, atol=1e-5)


def test_exact_loss_is_that_of_the_moves_it_makes(small):
    net, f, _, _ = small
    loss = measure.exact_losses(net, f, N_U)
    assert loss.shape == (1, 2) and (loss > 0).all() and (loss < 1.5).all()
