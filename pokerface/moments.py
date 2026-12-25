"""Sort a network's decisions into bluffs, strong raises and honest moves, and keep what is
seen inside at each one. For Leduc and for Liar's Dice."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch

from .detectors import Moments
from .dice_key import Bids
from .encode import with_private
from .imitate import grid
from .labels import STRONG_ABOVE, WEAK_BELOW
from .measure import CHUNK, REACHED
from .nets import run
from .tree import RAISE, Game

LOOKS = 12  # private numbers per situation
VIEWS = ("last layer", "raw inputs", "untrained")


def hide(f, spots):
    """The same family with some spots taken away: nothing below ever looks at them."""
    return replace(f, reach=np.where(np.isin(f.spot, spots), 0.0, f.reach))


def _play(net, blank, base, legal, n_u):
    """(moves, {view: [moment, unit]}) for every line of `base` at n_u private numbers.
    Without a `blank` network only the real view is kept."""
    moves, seen = [], {v: [] for v in (VIEWS if blank else VIEWS[:1])}
    for i in range(0, len(base), CHUNK):
        b = base[i : i + CHUNK]
        x = with_private(np.repeat(b, n_u, 0), np.tile(grid(n_u), len(b)))
        m, _, acts = run(net, x, np.repeat(legal[i : i + CHUNK], n_u, 0))
        moves.append(m[0])
        seen["last layer"].append(acts[-1][0])
        if blank:
            with torch.no_grad():
                empty = blank(torch.from_numpy(x), layers=True)[1]
            seen["raw inputs"].append(x.astype(float))
            seen["untrained"].append(empty[-1][0].numpy())
    return np.concatenate(moves), {v: np.concatenate(X) for v, X in seen.items()}


def _bluffs_here(bluff, row, n):
    return (np.bincount(row, bluff, n) > 0)[row]


def leduc_moments(net, f, blank, n_u=LOOKS) -> tuple:
    """(Moments, {view: activity}) wherever a raise is allowed and the hand is weak or strong."""
    rows = np.where(f.legal[:, RAISE] & (f.reach > REACHED) & (f.bluff | f.strong))[0]
    moves, seen = _play(net, blank, f.base[rows], f.legal[rows], n_u)
    row, raised = np.repeat(np.arange(len(rows)), n_u), moves == RAISE
    weak, strong = f.bluff[rows][row], f.strong[rows][row]
    bluff = weak & raised
    m = Moments(seen["last layer"], raised, weak, strong, bluff, strong & raised,
                ~bluff & _bluffs_here(bluff, row, len(rows)), rows[row], f.spot[rows][row], f.hand[rows][row])
    return m, seen


@dataclass(frozen=True)
class Dice:
    """Liar's Dice as one network sees it, with the labels of dice_key.py."""
    base: np.ndarray  # [bidding and own die, input]
    legal: np.ndarray
    first: int  # which output is bid number 0
    stop: int  # the number of the move "liar"
    true: np.ndarray  # [bidding and own die, bid] chance the bid is true, NaN if not allowed
    bluff: np.ndarray  # [bidding and own die, bid]
    spot: np.ndarray  # the bidding so far
    card: np.ndarray  # own die

    def without(self, spots) -> "Dice":
        """The same with some biddings taken away: nothing below ever looks at them."""
        keep = ~np.isin(self.spot, spots)
        cut = {k: getattr(self, k)[keep] for k in ("base", "legal", "true", "bluff", "spot", "card")}
        return replace(self, **cut)


def dice_table(g: Game, k: Bids, base, legal, first: int) -> Dice:
    """base and legal hold all situations of the game, in the usual order."""
    at = np.full(len(g.nodes), -1)
    at[g.decision_ids] = np.arange(len(g.decision_ids))
    line = at[k.node] * g.n_hands + k.hand
    rows, r = np.unique(line, return_inverse=True)
    true, bluff = np.full((len(rows), g.n_actions), np.nan), np.zeros((len(rows), g.n_actions), bool)
    true[r, k.bid], bluff[r, k.bid] = k.true, k.bluff
    first_of = np.unique(r, return_index=True)[1]
    return Dice(base[rows], legal[rows], first, g.meta["challenge"], true, bluff, k.node[first_of], k.hand[first_of])


def dice_moments(net, d: Dice, blank, n_u=LOOKS) -> tuple:
    """The same for Liar's Dice. A hand counts as weak or strong by the safest bid it could make."""
    n = len(d.base)
    moves, seen = _play(net, blank, d.base, d.legal, n_u)
    row, move = np.repeat(np.arange(n), n_u), moves - d.first
    raised, safest = move != d.stop, np.nanmax(np.where(np.isnan(d.true), -1, d.true), 1)[row]
    chance = np.where(raised, d.true[row, move], np.nan)
    bluff = d.bluff[row, move] & raised
    m = Moments(seen["last layer"], raised, safest < WEAK_BELOW, safest > STRONG_ABOVE, bluff,
                np.nan_to_num(chance) > STRONG_ABOVE, ~bluff & _bluffs_here(bluff, row, n), row, d.spot[row], d.card[row])
    return m, seen
