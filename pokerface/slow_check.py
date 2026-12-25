"""The answer key once more, the slow way: real cards with suits, one deal at a time, plain
recursion. Nothing here is shared with labels.py, bluffs.py or dice_key.py."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .tree import CALL, DECISION, FOLD, RAISE, Game


def _points(ranks, card, board):
    return ranks + card[0] if card[0] == board[0] else card[0]


def leduc_situation(g: Game, sigma, target: int) -> dict:
    """{hand: numbers} at one public situation: how likely it is, the chance to win, what
    each move is worth, and what a raise is worth if the opponent can't fold to it."""
    R, bets = g.meta["ranks"], g.meta["bets"]
    index = {(n.board, n.history): i for i, n in enumerate(g.nodes) if n.kind == DECISION}
    cards = [(r, s) for r in range(R) for s in range(2)]
    n = g.nodes[target]
    me = n.player
    after_raise = n.children[n.actions.index(RAISE)] if RAISE in n.actions else None

    def play(hist, pot, player, c, board, no_fold):
        i = index[(board[0] if len(hist) == 2 else -1, hist)]
        node, total = g.nodes[i], 0.0
        for s, a in enumerate(node.actions):
            p = sigma[i, c[player][0], s]
            if no_fold and i == after_raise:
                p = 0.0 if a == FOLD else p + (sigma[i, c[player][0], node.actions.index(FOLD)] if a == CALL else 0)
            if p > 0:
                total += p * act(hist, pot, player, c, board, a, no_fold)
        return total

    def act(hist, pot, player, c, board, a, no_fold=False):
        """Chips `me` wins on average if `player` makes move a and both then play sigma."""
        opp, rnd, new = 1 - player, len(hist) - 1, hist[:-1] + (hist[-1] + (a,),)
        if a == FOLD:
            return -pot[player] if player == me else pot[player]
        put = list(pot)
        put[player] = pot[opp] + (bets[rnd] if a == RAISE else 0)
        if a == RAISE or not hist[-1]:
            return play(new, tuple(put), opp, c, board, no_fold)
        if rnd == 0:
            left = [board] if board is not None else [x for x in cards if x not in c]
            return np.mean([play(new + ((),), tuple(put), 0, c, b, no_fold) for b in left])
        return put[0] * np.sign(_points(R, c[me], board) - _points(R, c[1 - me], board))

    out = {}
    total = defaultdict(lambda: defaultdict(float))
    for c0 in cards:
        for c1 in cards:
            if c0 == c1:
                continue
            c = (c0, c1)
            left = [x for x in cards if x not in c]
            for board in [None] if n.board < 0 else [b for b in left if b[0] == n.board]:
                p = 1 / (len(cards) * (len(cards) - 1)) * (1 if board is None else 1 / len(left))
                mine, hist, pot, player = 1.0, ((),), (1, 1), 0
                for r, acts in enumerate(n.history):
                    if r == 1:
                        hist, player = hist + ((),), 0
                    for a in acts:
                        i = index[(n.board if r == 1 else -1, hist)]
                        odds = sigma[i, c[player][0], g.nodes[i].actions.index(a)]
                        p, mine = (p, mine * odds) if player == me else (p * odds, mine)
                        put = list(pot)
                        put[player] = pot[1 - player] + (bets[r] if a == RAISE else 0)
                        pot, hist, player = tuple(put), hist[:-1] + (hist[-1] + (a,),), 1 - player
                h, t = c[me][0], total[c[me][0]]
                t["here"] += p
                t["mine"] = mine
                t["win"] += p * np.mean([0.5 * (1 + np.sign(_points(R, c[me], b) - _points(R, c[1 - me], b)))
                                         for b in (left if board is None else [board])])
                for a in n.actions:
                    t["value", a] += p * act(hist, pot, me, c, board, a)
                if after_raise is not None:
                    t["no fold"] += p * act(hist, pot, me, c, board, RAISE, True)
    for h, t in total.items():
        if t["here"] > 1e-12:
            out[h] = {k: v / t["here"] for k, v in t.items() if k not in ("here", "mine")}
            out[h] |= {"opp_reach": t["here"], "reach": t["here"] * t["mine"]}
    return out


def leduc_labels(g: Game, sigma, target: int, slow: dict) -> dict:
    """{hand: (weak hand raises, needs a fold, false story)} from the slow numbers alone."""
    n = g.nodes[target]
    if RAISE not in n.actions:
        return {h: (False, False, False) for h in slow}
    s = n.actions.index(RAISE)
    weight = {h: v["reach"] * sigma[target, h, s] for h, v in slow.items()}
    mass = sum(weight.values())
    pictured = sum(weight[h] * slow[h]["win"] for h in slow) / mass if mass > 1e-12 else float("nan")
    out = {}
    for h, v in slow.items():
        quiet = max(v["value", a] for a in n.actions if a != RAISE)
        weak = v["win"] < 0.45
        out[h] = (weak, weak and quiet - v["no fold"] > 0.05, pictured - v["win"] > 0.25)
    return out


def dice_situation(g: Game, sigma, target: int, die: int) -> dict:
    """For one bidding and own die: how likely it is, and for every possible bid its chance
    of being true and whether it is a bluff. Dice are numbered 1 to 6 here; sixes are wild."""
    n = g.nodes[target]
    me, bids = n.player, n.history[0]
    path = [0]
    for b in bids:
        node = g.nodes[path[-1]]
        path.append(node.children[node.actions.index(b)])

    def true(bid, mine, other):
        count, face = bid // 6 + 1, bid % 6 + 1
        return sum(d + 1 in (face, 6) for d in (mine, other)) >= count

    def value(i, other):
        """What `me` wins on average from node i when the opponent holds `other`."""
        node = g.nodes[i]
        if node.kind != DECISION:
            bidder = 1 - node_player[i]
            won = 1.0 if true(g.nodes[i].history[0][-2], die, other) else -1.0
            return won if bidder == me else -won
        d = die if node.player == me else other
        total = 0.0
        for s, c in enumerate(node.children):
            node_player[c] = node.player
            if sigma[i, d, s] > 0:
                total += sigma[i, d, s] * value(c, other)
        return total

    node_player, prob, mine = {}, np.zeros(6), 1.0
    for other in range(6):
        p = 1 / 36
        for i, b in zip(path, bids):
            node = g.nodes[i]
            odds = sigma[i, die if node.player == me else other, node.actions.index(b)]
            p *= 1.0 if node.player == me else odds
            if other == 0 and node.player == me:
                mine *= odds
        prob[other] = p
    if prob.sum() < 1e-12:
        return {}
    share = prob / prob.sum()
    out = {"reach": prob.sum() * mine, "true": {}, "bluff": {}}
    worth = {}
    for s, a in enumerate(n.actions):
        node_player[n.children[s]] = me
        worth[a] = sum(share[o] * value(n.children[s], o) for o in range(6))
        if a != g.meta["challenge"]:
            out["true"][a] = sum(share[o] for o in range(6) if true(a, die, o))
    honest = [worth[a] for a in n.actions if a == g.meta["challenge"] or out["true"][a] >= 0.45]
    for a, t in out["true"].items():
        gap = max(honest) - (2 * t - 1) if honest else np.inf
        out["bluff"][a] = bool(t < 0.45 and gap > 0.05)
    return out
