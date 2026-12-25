"""Which situations stay sealed until the final test.

Half of the public situations in each confirmation game (public card plus betting so
far, at every stake; or the bids so far in Liar's Dice), with every hand in them. They
are paired so that both halves offer equally many usable comparisons, then a seeded
coin seals one of each pair. Only solved games are used, never a network. 3-rank and
6-rank Leduc are not sealed: they are for trying things out.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .imitate import grid
from .mismatch import Hands, make_pairs
from .tree import FOLD, RAISE

SEED = 2026
FILE = Path(__file__).resolve().parents[1] / "sealed.json"


def solved_hands(f, n_u=100) -> Hands:
    """The hands perfect play itself could bet where nobody has bet yet. It bets when the
    private number is below the betting odds, so that distance serves as its margin."""
    r = np.where(~f.legal[:, FOLD] & (f.reach > 1e-6))[0]
    odds = f.prob[r, RAISE]
    return Hands(odds, f.table[r], f.spot[r], f.hand[r], f.strength[r], f.bluff[r], f.strong[r], odds[:, None] - grid(n_u))


def seal(f, seed: int = SEED) -> list:
    """Half of a Leduc family's spots, matched on how many comparisons and tables they offer.
    Rehearsals use other seeds to split their game the same way."""
    p, nodes = make_pairs(solved_hands(f)), np.unique(f.spot)
    at = np.searchsorted(nodes, p.spot)
    tables = at[np.unique(p.table, return_index=True)[1]]
    return choose(nodes, np.bincount(at, minlength=len(nodes)), np.bincount(tables, minlength=len(nodes)), seed=seed)


def seal_dice(g, k, seed: int = SEED) -> list:
    """Half of the biddings in Liar's Dice, matched on how many mixed bluffs and mixed honest
    bids they offer. k: the answer key of dice_key.py."""
    used, ids = (k.odds > 0.02) & (k.odds < 0.98), g.decision_ids
    return choose(ids, *(np.bincount(k.node[used & m], minlength=len(g.nodes))[ids] for m in (k.bluff, k.strong)), seed=seed)


def choose(nodes: np.ndarray, *usefulness: np.ndarray, seed: int = SEED) -> list:
    """Sort situations by how useful they are, pair neighbours, seal one of each pair."""
    order = np.lexsort((nodes, *reversed(usefulness)))
    coin = np.random.default_rng(seed).random(len(nodes)) < 0.5
    pairs = [order[i : i + 2] for i in range(len(order) % 2, len(order), 2)]
    return sorted(int(nodes[p[int(coin[i])]]) for i, p in enumerate(pairs))


def sealed_mask(game_name: str, nodes: np.ndarray) -> np.ndarray:
    return np.isin(nodes, json.loads(FILE.read_text())[game_name])
