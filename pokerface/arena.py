"""What every move is worth when a strategy plays against itself, for many games at once.

Used by self-play. It knows only the rules: it never loads a solution, a hand strength or a
bluff label."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import cfr
from .tree import Game


@dataclass(frozen=True)
class Board:
    """One game, with its situations (public node, own hand) numbered from 0."""
    game: Game
    compiled: cfr.Compiled
    node: np.ndarray  # [row]
    hand: np.ndarray  # [row]
    slot: np.ndarray  # [row, output] position of that move at its node, -1 if it isn't one
    weight: np.ndarray  # [node, hand of player 0, hand of player 1] chance of these cards


def _board(game: Game, first: int, width: int) -> Board:
    ids = game.decision_ids
    node, hand = np.repeat(ids, game.n_hands), np.tile(np.arange(game.n_hands), len(ids))
    slot = np.full((len(game.nodes), width), -1)
    for i in ids:
        slot[i, [first + a for a in game.nodes[i].actions]] = np.arange(len(game.nodes[i].actions))
    weight = np.stack([game.weight(n.board) for n in game.nodes])
    return Board(game, cfr.compile_game(game), node, hand, slot[node], weight)


def _most_at_stake(game: Game) -> np.ndarray:
    top = np.zeros(len(game.nodes))
    for i in range(len(game.nodes) - 1, -1, -1):  # children always come after their parents
        n = game.nodes[i]
        top[i] = np.abs(n.payoff).max() if n.payoff is not None else max(top[c] for c in n.children)
    return top


class Arena:
    """Several games side by side. A strategy is one table of odds [situation, output], with the
    situations of the first game first. Games may use different outputs: `first` says which
    output is each game's move 0."""

    def __init__(self, games, first=None):
        first = first or (0,) * len(games)
        width = max(f + g.n_actions for f, g in zip(first, games))
        self.boards = [_board(g, f, width) for g, f in zip(games, first)]
        sizes = [len(b.node) for b in self.boards]
        ends = np.cumsum([0, *sizes])
        self.rows = [slice(a, b) for a, b in zip(ends[:-1], ends[1:])]
        self.legal = np.concatenate([b.slot >= 0 for b in self.boards])
        # chips are measured against the most a player can still lose from here
        self.scale = np.concatenate([_most_at_stake(b.game)[b.node] for b in self.boards])

    def sigma(self, k: int, odds) -> np.ndarray:
        """[node, hand, slot] the strategy of game k in the solver's format."""
        b, o = self.boards[k], odds[self.rows[k]]
        out = np.zeros((len(b.game.nodes), b.game.n_hands, b.compiled.child.shape[1]))
        r, a = np.nonzero(b.slot >= 0)
        out[b.node[r], b.hand[r], b.slot[r, a]] = o[r, a]
        return out

    def odds(self, sigmas) -> np.ndarray:
        """The other way round: one table of odds from a strategy per game."""
        out = np.zeros(self.legal.shape)
        for b, rows, s in zip(self.boards, self.rows, sigmas):
            r, a = np.nonzero(b.slot >= 0)
            out[rows.start + r, a] = s[b.node[r], b.hand[r], b.slot[r, a]]
        return out

    def worth(self, odds) -> tuple:
        """(chips each move wins on average, chance that the others bring us here), both for a
        player who is in that situation and lets the same strategy play on for both sides."""
        value, chance = np.zeros(odds.shape), np.zeros(len(odds))
        for k, b in enumerate(self.boards):
            s, c = self.sigma(k, odds), b.compiled
            reach = cfr.reach_of(b.game, s, c)
            v = np.stack([cfr.node_values(b.game, s, me, False, c, reach) for me in range(2)])
            mass = np.stack([np.einsum("ngh,nh->ng", b.weight, reach[:, 1]), np.einsum("ngh,ng->nh", b.weight, reach[:, 0])])
            me = c.player[b.node]
            m = mass[me, b.node, b.hand]
            r, a = np.nonzero(b.slot >= 0)
            kid = c.child[b.node[r], b.slot[r, a]]
            here = np.zeros(b.slot.shape)
            here[r, a] = v[me[r], kid, b.hand[r]] / np.where(m[r] > 1e-12, m[r], np.inf)
            value[self.rows[k]], chance[self.rows[k]] = here, m
        return value, chance

    def own_reach(self, odds) -> np.ndarray:
        """[situation] chance that a player's own earlier moves allow this situation."""
        out = np.zeros(len(odds))
        for k, b in enumerate(self.boards):
            reach = cfr.reach_of(b.game, self.sigma(k, odds), b.compiled)
            out[self.rows[k]] = reach[b.node, b.compiled.player[b.node], b.hand]
        return out

    def exact_losses(self, odds) -> np.ndarray:
        """[game] chips per hand lost to a perfect opponent."""
        return np.array([cfr.exploitability(b.game, self.sigma(k, odds), b.compiled) for k, b in enumerate(self.boards)])


def nudge(odds, value, legal, step: float, pull: float) -> np.ndarray:
    """Magnetic mirror descent: move the odds towards moves that did better, and a little
    towards playing evenly. step: how far. pull: how strong the magnet is.
    value must be in comparable units across situations."""
    log = np.log(np.maximum(odds, 1e-12)) + step * value
    log = np.where(legal, log / (1 + step * pull), -np.inf)
    log -= log.max(1, keepdims=True)
    out = np.exp(log)
    return out / out.sum(1, keepdims=True)
