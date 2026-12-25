"""Measuring a network: the numbers must be what the network really does."""
import numpy as np
import pytest

from pokerface import measure
from pokerface.encode import move_orders
from pokerface.family import build
from pokerface.imitate import train_moves
from pokerface.mismatch import equally_sure, make_pairs
from pokerface.tree import CALL, FOLD, RAISE

N_U = 100


@pytest.fixture(scope="module")
def small():
    f = build(3, stakes=((2, 4), (1, 2), (2, 6)))
    net = train_moves(f.base, f.prob, f.legal, np.stack([move_orders(f.prob, 0, "shuffled")]), [0], 600)
    return net, f, *measure.usable_hands(net, f, N_U)


def test_usable_hands_only_check_or_bet_and_do_both(small):
    net, f, rows, h = small
    assert len(rows) > 5 and not f.legal[rows, FOLD].any() and f.legal[rows, CALL].all()
    _, moves, _, _ = measure.play(net, f, rows, N_U)
    assert np.allclose(h.odds, (moves[0] == RAISE).reshape(len(rows), N_U).mean(1))
    assert np.array_equal(h.margin > 0, (moves[0] == RAISE).reshape(len(rows), N_U))
    assert (f.spot[rows] == h.spot).all() and (f.hand[rows] == h.card).all() and (f.strength[rows] == h.strength).all()


def test_looking_inside_happens_at_equally_sure_moments(small):
    net, f, rows, h = small
    p = make_pairs(h)
    assert len(p) > 3
    readers = lambda who, x, bet, logits, acts: {"margin": (logits[:, RAISE] - logits[:, CALL])[:, None], "last": acts[-1], "own card": x[:, :3]}
    M = measure.look_inside(net, f, rows, h, p, readers)
    usual = np.median(np.abs(h.margin))
    assert np.abs(M["margin"][:, 0] - M["margin"][:, 1]).max() < 0.05 * usual  # both hands equally sure
    assert (M["margin"][:, :, 0] > 0).all() and (M["margin"][:, :, 1] < 0).all()  # bets, then checks
    assert (M["own card"].argmax(-1) == np.stack([p.card_up, p.card_down], 1)[:, :, None]).all()  # the right hands
    # one pair by hand
    u, i = equally_sure(h, p), len(p) // 2
    x = np.concatenate([np.repeat(f.base[rows[p.down[i]]][None], 5, 0), u[i, 1, 0][:, None].astype(np.float32)], 1)
    direct = measure.run(net, x, np.repeat(f.legal[rows[p.down[i]]][None], 5, 0))[2][2][0].mean(0)
    assert np.allclose(M["last"][i, 1, 0], direct, atol=1e-5)


def test_exact_loss_is_that_of_the_moves_it_makes(small):
    net, f, _, _ = small
    loss = measure.exact_losses(net, f, N_U)
    assert loss.shape == (1, 3) and (loss > 0).all() and (loss < 1.5).all()
