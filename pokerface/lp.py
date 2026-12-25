"""Solve a game exactly as one linear program over sequences of moves (Koller, Megiddo and
von Stengel 1994). Shares nothing with the CFR+ solver except the rules of the game."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, hstack

from .tree import DECISION, TERMINAL, Game


def _sequences(game: Game):
    """Number every (situation, own hand, move) of each player. Sequence 0 is "no move yet".
    Returns the sequence each player has played on arriving at every node, and the rules
    "the odds of the moves in a situation add up to the odds of getting there"."""
    H, n = game.n_hands, len(game.nodes)
    last = np.zeros((n, 2, H), int)
    count, rules = [1, 1], [[], []]  # rules: (sequence that leads here, sequences that follow)
    for i, x in enumerate(game.nodes):
        for s, c in enumerate(x.children):
            last[c] = last[i]
        if x.kind == DECISION:
            p, k = x.player, len(x.children)
            first = count[p] + np.arange(H * k).reshape(H, k)
            count[p] += H * k
            rules[p] += [(last[i, p, h], first[h]) for h in range(H)]
            for s, c in enumerate(x.children):
                last[c, p] = first[:, s]
    return last, count, rules


def _rule_matrix(rules, n_seq):
    rows, cols, vals = [0], [0], [1.0]
    for r, (parent, kids) in enumerate(rules, 1):
        rows += [r] * (1 + len(kids))
        cols += [parent, *kids]
        vals += [-1.0] + [1.0] * len(kids)
    return coo_matrix((vals, (rows, cols)), (len(rules) + 1, n_seq)).tocsr()


def solve_value(game: Game) -> float:
    """What the first player wins per hand when both play perfectly."""
    last, count, rules = _sequences(game)
    rows, cols, vals = [], [], []
    for i, x in enumerate(game.nodes):
        if x.kind == TERMINAL:
            pay = x.payoff * game.weight(x.board)
            a, b = np.nonzero(pay)
            rows.append(last[i, 0, a])
            cols.append(last[i, 1, b])
            vals.append(pay[a, b])
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), count).tocsr()
    E, F = _rule_matrix(rules[0], count[0]), _rule_matrix(rules[1], count[1])
    # Player 1 picks move odds x and the best guaranteed value q[0]: maximise q[0] subject to
    # E x = (1, 0, ...), F'q <= A'x, x >= 0.
    cost = np.zeros(count[0] + F.shape[0])
    cost[count[0]] = -1.0
    upper = hstack([-A.T, F.T]).tocsr()
    equal = hstack([E, coo_matrix((E.shape[0], F.shape[0]))]).tocsr()
    bounds = [(0, None)] * count[0] + [(None, None)] * F.shape[0]
    r = linprog(cost, upper, np.zeros(count[1]), equal, np.eye(1, E.shape[0])[0], bounds, method="highs")
    if r.status != 0:
        raise RuntimeError(f"linear program for {game.name} failed: {r.message}")
    return float(-r.fun)
