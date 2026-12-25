"""Let a network play every private number and record what changes inside when it bets."""

from __future__ import annotations

import numpy as np
import torch

from . import cfr
from .encode import with_private
from .imitate import grid, odds_to_sigma
from .mismatch import HIGH, LOW, Hands, Pairs, targets
from .nets import run
from .tree import CALL, FOLD, RAISE

CHUNK = 128  # situations at a time, to save memory
REACHED = 1e-6  # a situation counts if perfect play gets there this often
HALVINGS = 16  # from a 400th down to the smallest step a 32-bit private number can take


def play(net, f, rows, n_u):
    """(inputs, moves, outputs, activations) for these situations at n_u private numbers."""
    x = with_private(np.repeat(f.base[rows], n_u, 0), np.tile(grid(n_u), len(rows)))
    return x, *run(net, x, np.repeat(f.legal[rows], n_u, 0))


def own_odds(net, f, rows, n_u) -> np.ndarray:
    """[net, row, move] how often each network makes each move."""
    out = np.zeros((net.n, len(rows), f.prob.shape[1]))
    for i in range(0, len(rows), CHUNK):
        moves = play(net, f, rows[i : i + CHUNK], n_u)[1]
        for a in range(out.shape[2]):
            out[:, i : i + CHUNK, a] = (moves == a).reshape(net.n, -1, n_u).mean(-1)
    return out


def exact_losses(net, f, n_u=200) -> np.ndarray:
    """[net, stake] chips per hand lost to a perfect opponent."""
    odds = own_odds(net, f, np.arange(len(f.base)), n_u)
    return np.array([[cfr.exploitability(g, odds_to_sigma(g, k, o[f.rows_of(s)]))
                      for s, (g, k) in enumerate(zip(f.games, f.keys))] for o in odds])


def margins(net, f, rows, n_u) -> np.ndarray:
    """[row, private number] how much more one network wants to bet than to check."""
    parts = [play(net, f, rows[i : i + CHUNK], n_u)[2][0] for i in range(0, len(rows), CHUNK)]
    return np.concatenate([(p[:, RAISE] - p[:, CALL]).reshape(-1, n_u) for p in parts]).astype(np.float64)


def usable_hands(net, f, n_u) -> tuple:
    """Rows and Hands that one network both bets and checks, where nobody has bet yet."""
    rows = np.where(~f.legal[:, FOLD] & f.legal[:, RAISE] & (f.reach > REACHED))[0]
    m = margins(net, f, rows, n_u)
    odds = (m > 0).mean(1)
    keep = (odds > LOW) & (odds < HIGH)
    r = rows[keep]
    return r, Hands(odds[keep], f.table[r], f.spot[r], f.hand[r], f.strength[r], f.bluff[r], f.strong[r], m[keep])


@torch.no_grad()
def exact_moments(net, f, rows, h: Hands, p: Pairs) -> np.ndarray:
    """[pair, hand, move, moment] private numbers at which one network is equally sure of its
    move with both hands of a pair. The grid says between which two points it gets that sure.
    Its output can bend in between, so we halve the gap again and again and ask the network."""
    want, at = targets(h, p)
    who = np.broadcast_to(np.stack([p.up, p.down], 1)[:, :, None, None], want.shape)
    beyond = h.margin[who, at + 1] > want  # is the next grid point above the target, or below?
    low, high = (at + 0.5) / h.margin.shape[1], (at + 1.5) / h.margin.shape[1]
    x = with_private(f.base[rows[who.ravel()]], low.ravel())
    for _ in range(HALVINGS):
        middle = (low + high) / 2
        x[:, -1] = middle.ravel()
        out = net(torch.from_numpy(x))[0]
        passed = ((out[:, RAISE] - out[:, CALL]).numpy().reshape(want.shape) > want) == beyond
        low, high = np.where(passed, low, middle), np.where(passed, middle, high)
    return (low + high) / 2


def look_inside(net, f, rows, h: Hands, p: Pairs, readers, average=True) -> dict:
    """{reader: [pair, hand, move, feature]} average activity at the moments when the network
    is equally sure of its move with both hands of a pair. Without averaging there is one more
    axis, for the five moments: [pair, hand, move, moment, feature].

    `readers(who, x, bet, logits, acts)` names the things a reader could look at, one line
    per moment. `who` is the position in `rows`."""
    u = exact_moments(net, f, rows, h, p)
    who = np.broadcast_to(np.stack([p.up, p.down], 1)[:, :, None, None], u.shape).ravel()
    bet = np.broadcast_to(np.array([True, False])[None, None, :, None], u.shape).ravel()
    x = with_private(f.base[rows[who]], u.ravel())
    moves, logits, acts = run(net, x, f.legal[rows[who]])
    if ((moves[0] == RAISE) != bet).mean() > 0.001:
        raise ValueError("the network doesn't make the expected move at these private numbers")
    seen = readers(who, x, bet, logits[0], [a[0] for a in acts])
    seen = {k: X.astype(np.float64).reshape(*u.shape, -1) for k, X in seen.items()}
    return {k: X.mean(3) for k, X in seen.items()} if average else seen


def last_layer(who, x, bet, logits, acts) -> dict:
    return {"last layer": acts[-1]}
