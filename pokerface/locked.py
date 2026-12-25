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

SEED = 2026
FILE = Path(__file__).resolve().parents[1] / "sealed.json"


def choose(nodes: np.ndarray, *usefulness: np.ndarray) -> list:
    """Sort situations by how useful they are, pair neighbours, seal one of each pair."""
    order = np.lexsort((nodes, *reversed(usefulness)))
    coin = np.random.default_rng(SEED).random(len(nodes)) < 0.5
    pairs = [order[i : i + 2] for i in range(len(order) % 2, len(order), 2)]
    return sorted(int(nodes[p[int(coin[i])]]) for i, p in enumerate(pairs))


def sealed_mask(game_name: str, nodes: np.ndarray) -> np.ndarray:
    return np.isin(nodes, json.loads(FILE.read_text())[game_name])
