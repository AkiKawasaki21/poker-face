"""The same Leduc game at 12 different stakes, for one network that plays them all.

More stakes means more public situations where a weak and a strong hand both
sometimes raise and sometimes don't. Those are rare, and the main test needs them."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import cfr
from .bluffs import classify
from .encode import leduc_inputs
from .labels import STRONG_ABOVE, Key, answer_key
from .tree import leduc

STAKES = tuple((a, b) for a in (1, 2, 3) for b in (2, 4, 6, 8))  # includes the standard 2 then 4
PASSES = 20_000
DATA = Path(__file__).resolve().parents[1] / "data"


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


def solved(ranks: int, stake: tuple):
    g = leduc(ranks, stake)
    path = DATA / f"leduc{ranks}_{stake[0]}_{stake[1]}_sigma.npy"
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        np.save(path, cfr.solve(g, PASSES))
    return g, np.load(path)


def build(ranks: int, stakes=STAKES) -> Family:
    games, keys, cols = [], [], []
    for s, stake in enumerate(stakes):
        g, sigma = solved(ranks, stake)
        k: Key = answer_key(g, sigma)
        x = leduc_inputs(g, k.node, k.hand)
        size = np.tile(np.float32([stake[0] / 3, stake[1] / 8]), (len(x), 1))
        b = classify(g, k)
        cols.append((np.full(len(x), s), np.concatenate([x, size], 1), k.prob, k.legal, k.hand, k.strength,
                     b.needs_fold, k.strength > STRONG_ABOVE, k.reach, s * len(g.nodes) + k.node, k.node))
        games.append(g)
        keys.append(k)
    return Family(tuple(games), tuple(keys), *(np.concatenate(c) for c in zip(*cols)))
