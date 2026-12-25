"""CFR+ on the public tree, plus exact best response.

CFR+ (Tammelin 2014): regrets are clipped at zero, the players update in turn,
and later passes count more in the average.
"""

from __future__ import annotations

from dataclasses import dataclass

import numba as nb
import numpy as np

from .tree import CHANCE, DECISION, TERMINAL, Game


@dataclass(frozen=True)
class Compiled:
    kind: np.ndarray
    player: np.ndarray
    child: np.ndarray  # [node, slot] child id or -1
    slot_action: np.ndarray  # [node, slot] action id or -1
    n_slots: np.ndarray
    term: np.ndarray  # [node] index into pay, or -1
    pay: np.ndarray  # [terminal, h0, h1] payoff * probability of cards


def compile_game(game: Game) -> Compiled:
    n = len(game.nodes)
    width = max(len(x.children) for x in game.nodes)
    child = np.full((n, width), -1, np.int64)
    slot_action = np.full((n, width), -1, np.int64)
    term = np.full(n, -1, np.int64)
    pay = []
    for i, x in enumerate(game.nodes):
        child[i, : len(x.children)] = x.children
        slot_action[i, : len(x.actions)] = x.actions
        if x.kind == TERMINAL:
            term[i] = len(pay)
            pay.append(x.payoff * game.weight(x.board))
    return Compiled(
        np.array([x.kind for x in game.nodes], np.int64),
        np.array([x.player for x in game.nodes], np.int64),
        child, slot_action,
        np.array([len(x.children) for x in game.nodes], np.int64),
        term, np.array(pay),
    )


@nb.njit(cache=False)
def _reach(kind, player, child, n_slots, sigma, reach):
    n, H = kind.shape[0], reach.shape[2]
    reach[0] = 1.0
    for i in range(n):  # parents always come before children
        for s in range(n_slots[i]):
            c = child[i, s]
            for p in range(2):
                own = kind[i] == 0 and player[i] == p
                for h in range(H):
                    reach[c, p, h] = reach[i, p, h] * (sigma[i, h, s] if own else 1.0)


@nb.njit(cache=False)
def _values(kind, player, child, n_slots, term, pay, sigma, reach, me, val, best):
    """val[node, h] for player `me`, weighted by the opponent's reach.
    best=True: `me` plays a best response instead of sigma."""
    n, H = kind.shape[0], reach.shape[2]
    for i in range(n - 1, -1, -1):
        if kind[i] == 1:
            m = pay[term[i]]
            for h in range(H):
                t = 0.0
                for g in range(H):
                    t += m[h, g] * reach[i, 1, g] if me == 0 else -m[g, h] * reach[i, 0, g]
                val[i, h] = t
            continue
        mine = kind[i] == 0 and player[i] == me
        for h in range(H):
            t = -1e300 if (mine and best) else 0.0
            for s in range(n_slots[i]):
                v = val[child[i, s], h]
                if mine and best:
                    t = max(t, v)
                elif mine:
                    t += sigma[i, h, s] * v
                else:
                    t += v
            val[i, h] = t


@nb.njit(cache=False)
def _match(regret, n_slots, kind, sigma):
    for i in range(kind.shape[0]):
        if kind[i] != 0:
            continue
        k = n_slots[i]
        for h in range(regret.shape[1]):
            t = 0.0
            for s in range(k):
                t += regret[i, h, s]
            for s in range(k):
                sigma[i, h, s] = regret[i, h, s] / t if t > 0 else 1.0 / k


@nb.njit(cache=False)
def _solve(kind, player, child, n_slots, term, pay, H, iters):
    n, S = child.shape
    regret = np.zeros((n, H, S))
    total = np.zeros((n, H, S))
    sigma = np.zeros((n, H, S))
    reach = np.ones((n, 2, H))
    val = np.zeros((n, H))
    for t in range(1, iters + 1):
        for me in range(2):
            _match(regret, n_slots, kind, sigma)
            _reach(kind, player, child, n_slots, sigma, reach)
            _values(kind, player, child, n_slots, term, pay, sigma, reach, me, val, False)
            for i in range(n):
                if kind[i] != 0 or player[i] != me:
                    continue
                for h in range(H):
                    for s in range(n_slots[i]):
                        r = regret[i, h, s] + val[child[i, s], h] - val[i, h]
                        regret[i, h, s] = r if r > 0 else 0.0
                        total[i, h, s] += t * reach[i, me, h] * sigma[i, h, s]
    return total


def uniform(game: Game) -> np.ndarray:
    c = compile_game(game)
    sigma = np.zeros((len(game.nodes), game.n_hands, c.child.shape[1]))
    for i in game.decision_ids:
        sigma[i, :, : c.n_slots[i]] = 1.0 / c.n_slots[i]
    return sigma


def solve(game: Game, iters: int) -> np.ndarray:
    """Average CFR+ strategy, sigma[node, hand, slot]."""
    c = compile_game(game)
    total = _solve(c.kind, c.player, c.child, c.n_slots, c.term, c.pay, game.n_hands, iters)
    sigma = uniform(game)
    mass = total.sum(-1, keepdims=True)
    return np.where(mass > 0, total / np.where(mass > 0, mass, 1), sigma)


def reach_of(game: Game, sigma: np.ndarray, c: Compiled | None = None) -> np.ndarray:
    c = c or compile_game(game)
    reach = np.ones((len(game.nodes), 2, game.n_hands))
    _reach(c.kind, c.player, c.child, c.n_slots, sigma, reach)
    return reach


def node_values(game, sigma, me, best=False, c=None, reach=None) -> np.ndarray:
    c = c or compile_game(game)
    reach = reach_of(game, sigma, c) if reach is None else reach
    val = np.zeros((len(game.nodes), game.n_hands))
    _values(c.kind, c.player, c.child, c.n_slots, c.term, c.pay, sigma, reach, me, val, best)
    return val


def exploitability(game: Game, sigma: np.ndarray, c: Compiled | None = None) -> float:
    """Average chips per hand a perfect opponent wins (OpenSpiel's convention)."""
    c = c or compile_game(game)
    reach = reach_of(game, sigma, c)
    return 0.5 * sum(
        node_values(game, sigma, me, True, c, reach)[0].sum() for me in range(2)
    )


def game_value(game: Game, sigma: np.ndarray) -> float:
    return float(node_values(game, sigma, 0)[0].sum())
