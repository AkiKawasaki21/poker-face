"""The same Leduc game at 12 different stakes, for one network that plays them all.

More stakes means more public situations where a weak and a strong hand both
sometimes raise and sometimes don't. Those are rare, and the main test needs them."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .bluffs import classify
from .encode import leduc_inputs
from .imitate import odds_to_sigma
from .labels import STRONG_ABOVE, WEAK_BELOW, Key, answer_key
from .solutions import STAKES, leduc_solution
from .tree import RAISE


@dataclass(frozen=True)
class Family:
    games: tuple
    keys: tuple
    stake: np.ndarray  # [row] which of the 12 games
    base: np.ndarray  # [row, input] everything the network sees except its private number
    prob: np.ndarray
    legal: np.ndarray
    hand: np.ndarray
    strength: np.ndarray
    bluff: np.ndarray  # a raise here would be a bluff (definition B)
    strong: np.ndarray
    reach: np.ndarray
    table: np.ndarray  # stake + public card + betting
    spot: np.ndarray  # public card + betting, whatever the stake

    def rows_of(self, g: int) -> np.ndarray:
        return np.where(self.stake == g)[0]


def build(ranks: int, stakes=STAKES) -> Family:
    games, keys, cols = [], [], []
    for s, stake in enumerate(stakes):
        g, sigma = leduc_solution(ranks, stake)
        k: Key = answer_key(g, sigma)
        x = leduc_inputs(g, k.node, k.hand)
        size = np.tile(np.float32([stake[0] / 3, stake[1] / 8]), (len(x), 1))
        b = classify(g, k)
        cols.append((np.full(len(x), s), np.concatenate([x, size], 1), k.prob, k.legal, k.hand, k.strength,
                     b.needs_fold, k.strength > STRONG_ABOVE, k.reach, s * len(g.nodes) + k.node, k.node))
        games.append(g)
        keys.append(k)
    return Family(tuple(games), tuple(keys), *(np.concatenate(c) for c in zip(*cols)))


def own_family(f: Family, odds: np.ndarray) -> Family:
    """The same games with every label worked out from a network's own play: `odds` [row, move]
    says how often it makes each move. For networks that only ever meet themselves."""
    with np.errstate(invalid="ignore", divide="ignore"):  # situations its own play never reaches
        keys = tuple(answer_key(g, odds_to_sigma(g, k, odds[f.rows_of(s)])) for s, (g, k) in enumerate(zip(f.games, f.keys)))
        bluff = np.concatenate([classify(g, k).needs_fold for g, k in zip(f.games, keys)])
    col = lambda name: np.concatenate([getattr(k, name) for k in keys])
    strength = col("strength")
    return replace(f, keys=keys, prob=col("prob"), strength=strength, bluff=bluff, strong=strength > STRONG_ABOVE, reach=col("reach"))


def with_definition(f: Family, name: str) -> Family:
    """The same labels under another definition of a bluff (PLAN.md, section 2, and DECISIONS.md)."""
    if name == "A":
        return replace(f, bluff=f.legal[:, RAISE] & (f.strength < WEAK_BELOW))
    if name == "C":
        with np.errstate(invalid="ignore", divide="ignore"):
            story = np.concatenate([classify(g, k).false_story for g, k in zip(f.games, f.keys)])
        return replace(f, bluff=story, strong=f.strong & ~story)
    raise ValueError(f"unknown definition {name!r}")
