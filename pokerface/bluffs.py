"""Three candidate definitions of a bluff in Leduc, each worked out exactly.

A  weak raise     under 45% to win against the hands the opponent really holds
B  needs a fold   a weak raise that is worse than the best quiet move if the
                  opponent could not fold to it
C  false story    a raise that makes a perfect opponent picture a much better hand
                  than the raiser holds
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .labels import WEAK_BELOW, Key
from .tree import RAISE, Game

FOLD_MARGIN = 0.05  # chips
STORY_GAP = 0.25  # share of showdowns


@dataclass(frozen=True)
class Bluffs:
    """What a raise with this hand here would be. One entry per row of the key."""
    weak_raise: np.ndarray
    needs_fold: np.ndarray
    false_story: np.ndarray
    fold_dependence: np.ndarray  # chips lost, against the best quiet move, if nobody folds
    story_gap: np.ndarray  # pictured strength minus real strength


def pictured_strength(game: Game, key: Key) -> np.ndarray:
    """Average strength of the hands that raise here in perfect play: what a
    perfect opponent expects after seeing the raise."""
    weight = key.reach * key.prob[:, RAISE]
    n = len(game.nodes)
    top = np.bincount(key.node, weight * np.nan_to_num(key.strength), n)
    bottom = np.bincount(key.node, weight, n)
    return np.where(bottom > 1e-12, top / np.where(bottom > 1e-12, bottom, 1), np.nan)[key.node]


def classify(game: Game, key: Key) -> Bluffs:
    can = key.legal[:, RAISE]
    quiet = np.where(np.arange(key.value.shape[1]) == RAISE, -np.inf, np.nan_to_num(key.value, nan=-np.inf)).max(1)
    dependence = np.where(can, quiet - key.value_no_fold, np.nan)
    gap = np.where(can, pictured_strength(game, key) - key.strength, np.nan)
    weak = can & (key.strength < WEAK_BELOW)
    return Bluffs(
        weak, weak & (np.nan_to_num(dependence, nan=-1) > FOLD_MARGIN),
        can & (np.nan_to_num(gap, nan=-1) > STORY_GAP), dependence, gap,
    )
