"""Measuring a network: the numbers must be what the network really does."""
import numpy as np
import pytest
import torch

from pokerface import measure
from pokerface.encode import move_orders
from pokerface.family import build
from pokerface.imitate import train_moves
from pokerface.mismatch import equally_sure, make_pairs, targets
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
    assert np.abs(M["margin"][:, 0] - M["margin"][:, 1]).max() < 1e-3 * usual  # both hands equally sure
    assert (M["margin"][:, :, 0] > 0).all() and (M["margin"][:, :, 1] < 0).all()  # bets, then checks
    assert (M["own card"].argmax(-1) == np.stack([p.card_up, p.card_down], 1)[:, :, None]).all()  # the right hands
    # one pair by hand
    u, i = measure.exact_moments(net, f, rows, h, p), len(p) // 2
    x = np.concatenate([np.repeat(f.base[rows[p.down[i]]][None], 5, 0), u[i, 1, 0][:, None].astype(np.float32)], 1)
    direct = measure.run(net, x, np.repeat(f.legal[rows[p.down[i]]][None], 5, 0))[2][2][0].mean(0)
    assert np.allclose(M["last"][i, 1, 0], direct, atol=1e-5)


def test_moments_are_exact_even_if_the_output_bends_between_grid_points(small):
    """Some self-taught networks have sharp spikes along the private number. The straight line
    between two grid points then misses, and the network may even make the other move."""
    net, f, _, _ = small
    bent, gen = net.only(0), torch.Generator().manual_seed(0)
    with torch.no_grad():
        start = torch.rand(30, generator=gen)
        bent.w[0][0, -1, :60] = 2000.0  # 30 pairs of units: one starts to rise at a random private
        bent.b[0][0, 0, :60] = -2000 * torch.cat([start, start + 0.2 / N_U])  # number, its twin just after it
        bent.w[1][0, 30:60] = -bent.w[1][0, :30]  # and cancels it: a sudden step, narrower than the grid
    rows, h = measure.usable_hands(bent, f, N_U)
    p = make_pairs(h)
    want = targets(h, p)[0]
    who = np.broadcast_to(np.stack([p.up, p.down], 1)[:, :, None, None], want.shape)

    def miss(u):
        x = np.concatenate([f.base[rows[who.ravel()]], u.reshape(-1, 1).astype(np.float32)], 1)
        logits = measure.run(bent, x, f.legal[rows[who.ravel()]])[1][0]
        return np.abs((logits[:, RAISE] - logits[:, CALL]).reshape(want.shape) / want - 1)

    assert len(p) > 20 and miss(equally_sure(h, p)).max() > 1  # wildly off: some moves are even the wrong ones
    assert miss(measure.exact_moments(bent, f, rows, h, p)).max() < 0.01


def test_exact_loss_is_that_of_the_moves_it_makes(small):
    net, f, _, _ = small
    loss = measure.exact_losses(net, f, N_U)
    assert loss.shape == (1, 3) and (loss > 0).all() and (loss < 1.5).all()
