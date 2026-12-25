"""Which situations stay sealed until the final test.

One third of the public situations (betting so far plus public card, or bids so far)
in each confirmation game, picked by a fixed hash, with every hand in them. 3-rank
Leduc is not sealed: the quick test and the pilots already used it.
"""

from __future__ import annotations

import hashlib

import numpy as np

from .tree import Game

SALT = "poker-face-2026"
EXPLORATION_ONLY = ("leduc3",)


def is_locked(game: Game, node: int) -> bool:
    if game.name in EXPLORATION_ONLY:
        return False
    x = game.nodes[node]
    text = f"{SALT}|{game.name}|{x.board}|{x.history}"
    return int(hashlib.sha256(text.encode()).hexdigest(), 16) % 3 == 0


def locked_mask(game: Game, nodes: np.ndarray) -> np.ndarray:
    known = {int(i): is_locked(game, int(i)) for i in np.unique(nodes)}
    return np.array([known[int(i)] for i in nodes])
