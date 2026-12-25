"""Let a network play every private number and record what changes inside when it bets."""

from __future__ import annotations

import numpy as np

from . import cfr
from .encode import with_private
from .imitate import grid, odds_to_sigma
from .mismatch import HIGH, LOW, Hands, steps
from .nets import run
from .tree import FOLD, RAISE

CHUNK = 128  # situations at a time, to save memory
REACHED = 1e-6  # a situation counts if perfect play gets there this often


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


def usable_hands(net, f, n_u) -> tuple:
    """Rows and Hands that one network both bets and checks, where nobody has bet yet.
    Middling hands are included: they help to learn what the betting odds explain."""
    rows = np.where(~f.legal[:, FOLD] & f.legal[:, RAISE] & (f.reach > REACHED))[0]
    odds = own_odds(net, f, rows, n_u)[0, :, RAISE]
    keep = (odds > LOW) & (odds < HIGH)
    r = rows[keep]
    return r, Hands(odds[keep], f.table[r], f.spot[r], f.hand[r], f.strength[r], f.bluff[r], f.strong[r])


def steps_of(net, f, rows, n_u, readers) -> dict:
    """{reader: [hand, feature]}. `readers(who, x, bet, logits, acts)` names the things a
    reader could look at, one line per move. `who` is the position in `rows`."""
    parts = []
    for i in range(0, len(rows), CHUNK):
        here = rows[i : i + CHUNK]
        x, moves, logits, acts = play(net, f, here, n_u)
        at, bet = np.repeat(np.arange(len(here)), n_u), moves[0] == RAISE
        seen = readers(at + i, x, bet, logits[0], [a[0] for a in acts])
        parts.append({k: steps(X.astype(np.float64), at, bet, len(here)) for k, X in seen.items()})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def last_layer(who, x, bet, logits, acts) -> dict:
    return {"last layer": acts[-1]}
