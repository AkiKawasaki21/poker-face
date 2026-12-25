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


def move_from_private(prob: np.ndarray, u: np.ndarray, order: np.ndarray | None = None) -> np.ndarray:
    """The move perfect play makes when its private number is u. The line from 0 to 1
    is cut into one piece per move, as long as that move's odds, laid out in `order`
    (default: fold, call, raise from low to high)."""
    p = prob if order is None else np.take_along_axis(prob, order, 1)
    edges = np.cumsum(p, 1)
    slot = (u[:, None] >= edges / edges[:, -1:]).sum(1)
    return slot if order is None else np.take_along_axis(order, slot[:, None], 1)[:, 0]


def move_orders(prob, seed: int, how: str, strength=None) -> np.ndarray:
    """[situation, move] how each situation lays its moves along the private number.

    fixed     low folds, high raises, everywhere (the quick test)
    coin      a coin per situation reverses it, dealt evenly within each kind
    shuffled  every situation has its own random order (the main study)

    With "fixed", the number alone gives away part of the answer, because bluffs are
    rarer than value raises and so always sit at the very top of the line."""
    n, k = prob.shape
    order = np.tile(np.arange(k), (n, 1))
    rng = np.random.default_rng([int(seed), 2])
    if how == "shuffled":
        return np.argsort(rng.random((n, k)), 1)
    if how == "coin":
        p = prob[:, RAISE]
        kind = np.digitize(strength, [0.45, 0.55]) * 4 + (p > 0.5) * 2 + ((p > 0.02) & (p < 0.98))
        for v in np.unique(kind):
            idx = rng.permutation(np.where(kind == v)[0])
            order[idx[: (len(idx) + rng.integers(2)) // 2]] = np.arange(k)[::-1]
        return order
    if how != "fixed":
        raise ValueError(f"unknown order {how!r}")
    return order
