"""The answer key, checked against a slow, separate card-by-card calculation, OpenSpiel and
a linear program."""
import numpy as np
import pytest

from pokerface import cfr, openspiel_bridge as osb
from pokerface.bluffs import classify
from pokerface.dice_key import bid_key
from pokerface.encode import move_from_private
from pokerface.labels import answer_key
from pokerface.lp import solve_value
from pokerface.slow_check import dice_situation, leduc_labels, leduc_situation
from pokerface.tree import RAISE, leduc, liars_dice


@pytest.fixture(scope="module", params=[(3, (2, 4)), (5, (3, 2))])
def solved(request):
    g = leduc(*request.param)
    sigma = cfr.solve(g, 1500)
    return g, sigma, answer_key(g, sigma)


def test_strength_values_and_labels_match_card_by_card(solved):
    g, sigma, key = solved
    labels, rng = classify(g, key), np.random.default_rng(1)
    first = [i for i in g.decision_ids if g.nodes[i].board < 0][:3]
    later = rng.choice([i for i in g.decision_ids if g.nodes[i].board >= 0 and RAISE in g.nodes[i].actions], 8, replace=False)
    seen = 0
    for node in [*first, *later]:
        slow = leduc_situation(g, sigma, node)
        for h, truth in leduc_labels(g, sigma, node, slow).items():
            r, v = np.where((key.node == node) & (key.hand == h))[0][0], slow[h]
            assert key.opp_reach[r] == pytest.approx(v["opp_reach"], abs=1e-12)
            assert key.reach[r] == pytest.approx(v["reach"], abs=1e-12)
            assert key.strength[r] == pytest.approx(v["win"], abs=1e-9)
            for a in g.nodes[node].actions:
                assert key.value[r, a] == pytest.approx(v["value", a], abs=1e-9)
            assert key.value_no_fold[r] == pytest.approx(v["no fold"], abs=1e-9) if "no fold" in v else True
            assert (labels.weak_raise[r], labels.needs_fold[r], labels.false_story[r]) == truth
            seen += truth[1]
    assert seen > 3  # some of them are bluffs


def test_dice_strengths_and_bluffs_match_die_by_die():
    g = liars_dice()
    sigma = cfr.solve(g, 300)
    key, rng = bid_key(g, sigma, 1e-6), np.random.default_rng(0)
    bluffs = 0
    for node, die in rng.choice(np.unique(np.stack([key.node, key.hand], 1), axis=0), 12, replace=False):
        slow = dice_situation(g, sigma, node, die)
        for r in np.where((key.node == node) & (key.hand == die))[0]:
            assert key.true[r] == pytest.approx(slow["true"][key.bid[r]], abs=1e-9)
            assert key.reach[r] == pytest.approx(slow["reach"], abs=1e-12)
            assert key.bluff[r] == slow["bluff"][key.bid[r]]
            bluffs += key.bluff[r]
    assert bluffs > 3


def test_openspiel_scores_an_arbitrary_strategy_the_same_in_every_game():
    rng = np.random.default_rng(0)
    for g, table in ((leduc(5, (1, 8)), osb.leduc_table), (liars_dice(), osb.dice_table)):
        s = cfr.uniform(g)
        sigma = np.where(s > 0, rng.random(s.shape), 0)
        total = sigma.sum(-1, keepdims=True)
        sigma = sigma / np.where(total > 0, total, 1)
        loss, value = osb.score(*table(g, sigma))
        assert loss == pytest.approx(cfr.exploitability(g, sigma), abs=1e-9)
        assert value == pytest.approx(cfr.game_value(g, sigma), abs=1e-9)


def test_the_linear_program_finds_the_same_value():
    for g in (leduc(3), leduc(5, (3, 6))):
        assert solve_value(g) == pytest.approx(cfr.game_value(g, cfr.solve(g, 20_000)), abs=1e-5)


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
