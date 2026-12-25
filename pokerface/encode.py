"""What a network sees: own card, public card, the betting so far, and a private
random number in [0, 1]. Nothing else, and no hint about strength or bluffing."""

from __future__ import annotations

import numpy as np

from .tree import CALL, RAISE, Game

SLOTS = 4  # longest betting round is check, raise, raise, call


def leduc_inputs(game: Game, node: np.ndarray, hand: np.ndarray) -> np.ndarray:
    """[row, features] without the private number."""
    R = game.meta["ranks"]
    out = np.zeros((len(node), R + (R + 1) + 2 * SLOTS * 2), np.float32)
    for i, (n, h) in enumerate(zip(node, hand)):
        x = game.nodes[n]
        out[i, h] = 1
        out[i, R + (x.board if x.board >= 0 else R)] = 1
        base = 2 * R + 1
        for r, acts in enumerate(x.history):
            for s, a in enumerate(acts):
                out[i, base + r * SLOTS * 2 + s * 2 + (0 if a == CALL else 1)] = 1
                assert a in (CALL, RAISE)
    return out


def with_private(x: np.ndarray, u: np.ndarray) -> np.ndarray:
    return np.concatenate([x, u[:, None].astype(np.float32)], 1)


def move_from_private(prob: np.ndarray, u: np.ndarray) -> np.ndarray:
    """The move perfect play makes when its private number is u:
    low numbers fold, middle numbers call, high numbers raise."""
    return np.minimum((u[:, None] >= np.cumsum(prob, 1) - 1e-12).sum(1), prob.shape[1] - 1)
