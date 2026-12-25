"""The answer key, checked against a slow, separate card-by-card calculation."""
from collections import defaultdict

import numpy as np
import pytest

from pokerface import cfr
from pokerface.encode import move_from_private
from pokerface.labels import answer_key
from pokerface.tree import CALL, DECISION, FOLD, RAISE, leduc


@pytest.fixture(scope="module", params=[3, 5])
def solved(request):
    g = leduc(request.param)
    sigma = cfr.solve(g, 1500)
    return g, sigma, answer_key(g, sigma)


def brute(g, sigma, target_node, no_fold=False):
    """Walk every real deal, suits included. Returns, for each hand at target_node:
    probability, win share at showdown, and the value of raising."""
    R = g.meta["ranks"]
    index = {(n.board, n.history): i for i, n in enumerate(g.nodes) if n.kind == DECISION}
    cards = [(r, s) for r in range(R) for s in range(2)]
    n = g.nodes[target_node]
    me = n.player
    raise_child = n.children[n.actions.index(RAISE)] if RAISE in n.actions else None

    def rank_score(card, board):
        return R + card[0] if card[0] == board[0] else card[0]

    def play(hist, pot, player, c, board):
        """Expected chips for `me` from here on, both playing sigma."""
        i = index[(board[0] if len(hist) == 2 else -1, hist)]
        node = g.nodes[i]
        total = 0.0
        for s, a in enumerate(node.actions):
            p = sigma[i, c[player][0], s]
            if no_fold and i == raise_child:
                p = 0.0 if a == FOLD else p + (sigma[i, c[player][0], node.actions.index(FOLD)] if a == CALL else 0)
            if p > 0:
                total += p * act(hist, pot, player, c, board, a)
        return total

    def act(hist, pot, player, c, board, a):
        opp = 1 - player
        rnd = len(hist) - 1
        new = hist[:-1] + (hist[-1] + (a,),)
        if a == FOLD:
            return pot[opp if me == opp else me] * 0 + (pot[player] if me == opp else -pot[player])
        if a == RAISE:
            pot2 = list(pot); pot2[player] = pot[opp] + (2, 4)[rnd]
            return play(new, tuple(pot2), opp, c, board)
        over = len(hist[-1]) > 0
        pot2 = list(pot); pot2[player] = pot[opp]
        if not over:
            return play(new, tuple(pot2), opp, c, board)
        if rnd == 0:
            left = [x for x in cards if x not in c] if board is None else [board]
            return np.mean([play(new + ((),), tuple(pot2), 0, c, b) for b in left])
        a_, b_ = rank_score(c[me], board), rank_score(c[1 - me], board)
        return pot2[0] * np.sign(a_ - b_)

    prob, win, val = defaultdict(float), defaultdict(float), defaultdict(float)
    for c0 in cards:
        for c1 in cards:
            if c0 == c1:
                continue
            c = (c0, c1)
            left = [x for x in cards if x not in c]
            boards = [None] if n.board < 0 else [b for b in left if b[0] == n.board]
            for board in boards:
                p = 1 / (len(cards) * (len(cards) - 1)) * (1 if board is None else 1 / len(left))
                hist, pot, player = ((),), (1, 1), 0
                for r, acts in enumerate(n.history):
                    if r == 1:
                        hist, player = hist + ((),), 0
                    for a in acts:
                        i = index[(n.board if r == 1 else -1, hist)]
                        if player != me:
                            p *= sigma[i, c[player][0], g.nodes[i].actions.index(a)]
                        pot = list(pot)
                        pot[player] = pot[1 - player] + ((2, 4)[r] if a == RAISE else 0)
                        pot, hist, player = tuple(pot), hist[:-1] + (hist[-1] + (a,),), 1 - player
                h = c[me][0]
                share = np.mean([
                    0.5 * (1 + np.sign(rank_score(c[me], b) - rank_score(c[1 - me], b)))
                    for b in (left if board is None else [board])])
                prob[h] += p
                win[h] += p * share
                if raise_child is not None:
                    val[h] += p * act(hist, pot, me, c, board, RAISE)
    return {h: (prob[h], win[h] / prob[h], val[h] / prob[h]) for h in prob if prob[h] > 1e-9}


def test_strength_probability_and_raise_value_match_card_by_card(solved):
    g, sigma, key = solved
    rng = np.random.default_rng(1)
    first = [i for i in g.decision_ids if g.nodes[i].board < 0][:3]
    later = rng.choice([i for i in g.decision_ids if g.nodes[i].board >= 0 and RAISE in g.nodes[i].actions], 8, replace=False)
    for node in [*first, *later]:
        slow, slow_nf = brute(g, sigma, node), brute(g, sigma, node, no_fold=True)
        for h, (p, win, val) in slow.items():
            r = np.where((key.node == node) & (key.hand == h))[0][0]
            assert key.opp_reach[r] == pytest.approx(p, abs=1e-12)
            assert key.strength[r] == pytest.approx(win, abs=1e-9)
            if RAISE in g.nodes[node].actions:
                assert key.value[r, RAISE] == pytest.approx(val, abs=1e-9)
                assert key.value_no_fold[r] == pytest.approx(slow_nf[h][2], abs=1e-9)


def test_moves_that_perfect_play_mixes_are_worth_the_same():
    g = leduc(3)
    key = answer_key(g, cfr.solve(g, 20000))
    common = key.reach > 1e-3
    best = np.nanmax(key.value, 1)
    for a in range(3):
        used = common & (key.prob[:, a] > 0.05)
        assert np.abs(key.value[used, a] - best[used]).max() < 0.01


def test_private_number_gives_the_right_odds_in_any_order():
    p = np.array([[0.2, 0.5, 0.3], [0.0, 1.0, 0.0], [0.0, 0.25, 0.75], [0.1, 0.9, 0.0]])
    u = (np.arange(10000) + 0.5) / 10000
    for order in ([0, 1, 2], [2, 1, 0], [1, 2, 0]):
        for row in p:
            rows = np.repeat(row[None], len(u), 0)
            got = np.bincount(move_from_private(rows, u, np.tile(order, (len(u), 1))), minlength=3) / len(u)
            assert np.allclose(got, row, atol=2e-4)
    top = np.nextafter(1.0, 0.0)
    assert move_from_private(p, np.full(4, top)).tolist() == [2, 1, 2, 1]  # never a move with zero odds
    assert move_from_private(p, np.zeros(4)).tolist() == [0, 1, 1, 0]
