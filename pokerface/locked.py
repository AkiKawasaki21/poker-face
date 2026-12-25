"""Which situations stay sealed until the final test.

Half of the public situations (betting so far plus public card, or bids so far) in
each confirmation game, with every hand in them. Situations are paired so that both
halves offer the same number of usable comparisons, then a seeded coin seals one of
each pair. Only the solved game is used, never a network. 3-rank Leduc is not sealed:
the quick test and the pilots already used it.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SEED = 2026
FILE = Path(__file__).resolve().parents[1] / "sealed.json"


def choose(nodes: np.ndarray, weak_count: np.ndarray, strong_count: np.ndarray) -> list:
    order = np.lexsort((nodes, strong_count, weak_count))
    coin = np.random.default_rng(SEED).random(len(nodes)) < 0.5
    pairs = [order[i : i + 2] for i in range(0, len(order), 2)]
    return sorted(int(nodes[p[int(coin[i])]]) for i, p in enumerate(pairs) if len(p) == 2)


def sealed_mask(game_name: str, nodes: np.ndarray) -> np.ndarray:
    return np.isin(nodes, json.loads(FILE.read_text())[game_name])
