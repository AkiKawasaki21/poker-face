import numpy as np
import pyspiel
import pytest

from pokerface import cfr, openspiel_bridge as osb
from pokerface.tree import leduc


@pytest.fixture(scope="module")
def g3():
    return leduc(3)


def test_deal_and_board_probabilities_sum_to_one():
    for r in (3, 5, 8):
        g = leduc(r)
        assert g.deal.sum() == pytest.approx(1)
        assert np.allclose(g.board_given_deal.sum(0), 1)


def test_leduc3_has_288_information_sets(g3):
    assert len(g3.decision_ids) * g3.n_hands == 288


def test_random_play_loses_what_openspiel_says(g3):
    sigma = cfr.uniform(g3)
    ours = cfr.exploitability(g3, sigma)
    theirs = osb.openspiel_exploitability(*osb.leduc_policy(g3, sigma))
    assert ours == pytest.approx(theirs, abs=1e-9)
    assert ours == pytest.approx(2.3736, abs=1e-4)


def test_arbitrary_strategy_matches_openspiel(g3):
    rng = np.random.default_rng(0)
    sigma = cfr.uniform(g3) * rng.random(cfr.uniform(g3).shape)
    s = sigma.sum(-1, keepdims=True)
    sigma = np.where(s > 0, sigma / np.where(s > 0, s, 1), 0)
    ours = cfr.exploitability(g3, sigma)
    assert ours == pytest.approx(osb.openspiel_exploitability(*osb.leduc_policy(g3, sigma)), abs=1e-9)


def test_cfr_plus_gets_close_to_perfect_play(g3):
    sigma = cfr.solve(g3, 2000)
    assert cfr.exploitability(g3, sigma) < 2e-4
    assert cfr.game_value(g3, sigma) == pytest.approx(-0.0856, abs=2e-4)  # known Leduc value


@pytest.mark.parametrize("ranks, bets", [(3, (2, 4)), (5, (2, 4)), (5, (1, 8))])
def test_bigger_games_match_openspiels_general_poker_engine(ranks, bets):
    ours, theirs = leduc(ranks, bets), osb.universal_leduc(ranks, bets)
    loss = pyspiel.nash_conv(theirs, pyspiel.UniformRandomPolicy(theirs), True) / 2
    assert cfr.exploitability(ours, cfr.uniform(ours)) == pytest.approx(loss, abs=1e-9)
