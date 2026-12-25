import json

import numpy as np
import pytest

from pokerface import cfr
from pokerface.dice_key import bid_key
from pokerface.locked import FILE, choose
from pokerface.tree import liars_dice


@pytest.fixture(scope="module")
def dice():
    g = liars_dice()
    return g, cfr.solve(g, 300)


def test_size_matches_openspiel(dice):
    assert len(dice[0].decision_ids) * 6 == 24576


def test_opening_bids_have_the_right_chance_of_being_true(dice):
    k = bid_key(*dice, 1e-9)
    first = lambda die, bid: k.true[(k.node == 0) & (k.hand == die) & (k.bid == bid)][0]
    assert first(2, 2) == pytest.approx(1)  # "one 3" holding a 3
    assert first(5, 0) == pytest.approx(1)  # a 6 is wild
    assert first(0, 2) == pytest.approx(2 / 6)  # needs the other die to be a 3 or a 6
    assert first(0, 6 + 2) == pytest.approx(0)  # "two 3s" holding a 1
    assert first(5, 6 + 5) == pytest.approx(1 / 6)  # "two 6s" holding a 6


def test_sealing_is_half_even_and_repeatable():
    rng = np.random.default_rng(0)
    nodes, pairs, tables = np.arange(201), rng.integers(0, 9, 201), rng.integers(0, 3, 201)
    a = choose(nodes, pairs, tables)
    assert a == choose(nodes, pairs, tables) and len(a) == 100
    shut = np.isin(nodes, a)
    assert abs(pairs[shut].sum() - pairs[~shut].sum()) <= 12
    assert set(json.loads(FILE.read_text())) == {"leduc5", "leduc8", "liars_dice"}


def test_an_odd_one_out_is_the_least_useful():
    assert choose(np.array([10, 11, 12]), np.array([5, 0, 5])) in ([10], [12])
