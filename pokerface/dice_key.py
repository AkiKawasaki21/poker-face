"""Liar's Dice in the same terms as poker: how likely each possible bid is to be true,
given our die and the dice the opponent really holds after the bidding so far."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import cfr
from .bluffs import FOLD_MARGIN
from .labels import STRONG_ABOVE, WEAK_BELOW
from .tree import Game


@dataclass(frozen=True)
class Bids:
    """One row per (bidding so far, own die, possible bid)."""
    node: np.ndarray
    hand: np.ndarray
    bid: np.ndarray
    true: np.ndarray  # chance the bid is true
    odds: np.ndarray  # how often perfect play makes this bid here
    reach: np.ndarray  # chance this bidding and die come up in perfect play
    gap: np.ndarray  # chips lost against the best honest move if always challenged

    @property
    def strong(self) -> np.ndarray:
        return self.true > STRONG_ABOVE

    @property
    def bluff(self) -> np.ndarray:
        """Unlikely to be true, and a mistake if the opponent always challenged."""
        return (self.true < WEAK_BELOW) & (self.gap > FOLD_MARGIN)


def bid_key(game: Game, sigma: np.ndarray, min_reach: float) -> Bids:
    F, stop = game.meta["sides"], game.meta["challenge"]
    comp = cfr.compile_game(game)
    reach = cfr.reach_of(game, sigma, comp)
    vals = [cfr.node_values(game, sigma, me, False, comp, reach) for me in range(2)]
    die = np.arange(F)

    def shows(d, bid):
        return np.asarray((d == bid % F) | (d == F - 1)).astype(int)

    rows = []
    for i in game.decision_ids:
        n = game.nodes[i]
        opp = reach[i, 1 - n.player]
        mass = opp.sum() / F**2
        if mass < min_reach:
            continue
        q = opp / opp.sum()
        for h in range(F):
            here = mass * reach[i, n.player, h]
            if here < min_reach:
                continue
            true = np.array([q[(shows(h, a) + shows(die, a)) >= a // F + 1].sum() if a != stop else np.nan for a in n.actions])
            value = np.array([vals[n.player][c, h] for c in n.children]) / mass
            honest = [v for v, t, a in zip(value, true, n.actions) if a == stop or t >= WEAK_BELOW]
            best = max(honest) if honest else np.nan  # no honest move at all: every bid is a bluff
            for s, a in enumerate(n.actions):
                if a != stop:
                    gap = np.inf if np.isnan(best) else best - (2 * true[s] - 1)
                    rows.append((i, h, a, true[s], sigma[i, h, s], here, gap))
    return Bids(*map(np.array, zip(*rows)))
