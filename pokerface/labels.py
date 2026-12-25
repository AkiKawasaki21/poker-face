"""The answer key: for every (situation, hand), hand strength, the value of each
move, and what those say about bluffing. All numbers are exact, none sampled."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from . import cfr
from .tree import CALL, CHANCE, DECISION, FOLD, RAISE, Game, leduc_showdown_equity

WEAK_BELOW = 0.45
STRONG_ABOVE = 0.55


@dataclass(frozen=True)
class Key:
    """One row per (public situation, own hand)."""
    node: np.ndarray
    hand: np.ndarray
    player: np.ndarray
    board: np.ndarray
    strength: np.ndarray  # P(win at showdown) + P(tie)/2 vs the hands the opponent holds
    prob: np.ndarray  # [row, action] perfect odds of each move
    legal: np.ndarray  # [row, action] bool
    value: np.ndarray  # [row, action] chips won by each move under perfect play
    value_no_fold: np.ndarray  # raise value if the opponent could not fold to it
    reach: np.ndarray  # P(this row happens in a hand of perfect play)
    opp_reach: np.ndarray  # same, leaving out our own earlier choices


def _strength(game: Game, node, opp_reach: np.ndarray, me: int) -> np.ndarray:
    eq = leduc_showdown_equity(game.meta["ranks"])
    boards = range(eq.shape[0]) if node.board < 0 else [node.board]
    win = np.zeros(game.n_hands)
    mass = np.zeros(game.n_hands)
    for b in boards:
        w = game.weight(b)
        joint = w * opp_reach[None, :] if me == 0 else (w * opp_reach[:, None]).T
        e = eq[b] if me == 0 else 1 - eq[b].T
        win += (joint * e).sum(1)
        mass += joint.sum(1)
    return win / mass


def _no_fold_sigma(game: Game, sigma: np.ndarray, child: int) -> np.ndarray:
    """Same strategy, except folds at `child` become calls."""
    acts = game.nodes[child].actions
    out = sigma.copy()
    f, c = acts.index(FOLD), acts.index(CALL)
    out[child, :, c] += out[child, :, f]
    out[child, :, f] = 0
    return out


def answer_key(game: Game, sigma: np.ndarray) -> Key:
    comp = cfr.compile_game(game)
    reach = cfr.reach_of(game, sigma, comp)
    vals = [cfr.node_values(game, sigma, me, False, comp, reach) for me in range(2)]
    rows = {k: [] for k in Key.__dataclass_fields__}
    for i in game.decision_ids:
        n = game.nodes[i]
        me = n.player
        opp = reach[i, 1 - me]
        w = game.weight(n.board)
        mass = (w @ opp) if me == 0 else (w.T @ opp)
        strength = _strength(game, n, opp, me)
        nf = np.full(game.n_hands, np.nan)
        if RAISE in n.actions:
            kid = n.children[n.actions.index(RAISE)]
            alt = _no_fold_sigma(game, sigma, kid)
            nf = cfr.node_values(game, alt, me, False, comp)[kid] / mass
        for h in range(game.n_hands):
            prob = np.zeros(game.n_actions)
            value = np.full(game.n_actions, np.nan)
            for s, a in enumerate(n.actions):
                prob[a] = sigma[i, h, s]
                value[a] = vals[me][n.children[s], h] / mass[h]
            rows["node"].append(i)
            rows["hand"].append(h)
            rows["player"].append(me)
            rows["board"].append(n.board)
            rows["strength"].append(strength[h])
            rows["prob"].append(prob)
            rows["legal"].append(~np.isnan(value))
            rows["value"].append(value)
            rows["value_no_fold"].append(nf[h])
            rows["reach"].append(mass[h] * reach[i, me, h])
            rows["opp_reach"].append(mass[h])
    return Key(**{k: np.array(v) for k, v in rows.items()})


MOVE = {FOLD: "fold", CALL: "call/check", RAISE: "bet/raise"}
LETTER = {FOLD: "f", CALL: "c", RAISE: "r"}


def describe(game: Game, key: Key, row: int) -> str:
    n = game.nodes[key.node[row]]
    names = {3: "JQK", 5: "9TJQK"}.get(game.n_hands, "789TJQKA"[-game.n_hands:])
    hist = "/".join("".join(LETTER[a] for a in r) or "-" for r in n.history)
    board = names[n.board] if n.board >= 0 else "none"
    return f"P{n.player + 1} holds {names[key.hand[row]]}, board {board}, betting {hist}"
