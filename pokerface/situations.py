"""Every decision in the games a network plays, described by the rules alone. No solution, hand
strength or bluff label is loaded here, so self-play can use it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .arena import Arena
from .encode import leduc_inputs
from .tree import STAKES, Game, leduc, liars_dice


@dataclass(frozen=True)
class Situations:
    """Rows are (public situation, own hand), in the order of the answer key."""
    games: tuple
    arena: Arena
    base: np.ndarray  # [row, input] what the network sees, except its private number

    @property
    def legal(self) -> np.ndarray:  # [row, output]
        return self.arena.legal


def _rows(game: Game) -> tuple:
    ids = game.decision_ids
    return np.repeat(ids, game.n_hands), np.tile(np.arange(game.n_hands), len(ids))


def leduc_situations(ranks: int, stakes=STAKES) -> Situations:
    games, base = tuple(leduc(ranks, s) for s in stakes), []
    for g, (first, second) in zip(games, stakes):
        x = leduc_inputs(g, *_rows(g))
        base.append(np.concatenate([x, np.tile(np.float32([first / 3, second / 8]), (len(x), 1))], 1))
    return Situations(games, Arena(games), np.concatenate(base))


def dice_situations(sides: int = 6) -> Situations:
    """Own die, and which bids have been made. Bids only go up, so that gives their order."""
    g = liars_dice(sides)
    node, die = _rows(g)
    base = np.zeros((len(node), sides + g.meta["n_bids"]), np.float32)
    base[np.arange(len(node)), die] = 1
    for r, i in enumerate(node):
        base[r, [sides + b for b in g.nodes[i].history[0]]] = 1
    return Situations((g,), Arena((g,)), base)


def both_situations(ranks: int, sides: int = 6) -> Situations:
    """For one network that plays Leduc (first) and Liar's Dice (last). Each game has its own
    inputs and outputs. The other game's inputs are zero, and one more input says which game
    it is."""
    a, b = leduc_situations(ranks), dice_situations(sides)
    top = np.pad(a.base, ((0, 0), (0, b.base.shape[1] + 1)))
    low = np.pad(b.base, ((0, 0), (a.base.shape[1], 1)), constant_values=((0, 0), (0, 1)))
    first = (0,) * len(a.games) + (a.legal.shape[1],)
    return Situations(a.games + b.games, Arena(a.games + b.games, first), np.concatenate([top, low]))
