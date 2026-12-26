"""Could the main test have missed a faint signal in type A? The two side reports of PLAN.md, section 13, item 29."""
import json

import numpy as np
import pytest

from pokerface.final import MAIN
from pokerface.mismatch import Pairs
from pokerface.study import REAL
from stage7 import few_comparisons as few, numbers

RESULT = json.loads((numbers.ROOT / "results/few_comparisons.json").read_text())


def pairs(up, down) -> Pairs:
    n = len(up)
    zeros = np.zeros(n)
    return Pairs(np.array(up), np.array(down), zeros, zeros, zeros, zeros, zeros, zeros, np.zeros((n, 6)), np.zeros((n, 6)))


def test_whole_hands_leave_until_no_more_comparisons_are_left_than_asked_for():
    p = pairs([0, 0, 0, 1, 1, 1, 2, 2, 2], [3, 4, 5, 3, 4, 5, 3, 4, 5])
    for seed in range(20):
        left = few.fewer(p, 4, np.random.default_rng(seed))
        assert 0 < left.sum() <= 4
        there = set(p.up[left]) | set(p.down[left])
        assert all(keep == ({u, d} <= there) for keep, u, d in zip(left, p.up, p.down))  # every comparison between hands that stayed is kept
    assert few.fewer(p, 9, np.random.default_rng(0)).all() and few.fewer(p, 99, np.random.default_rng(0)).all()


def test_with_all_comparisons_it_measures_exactly_what_the_frozen_code_measured():
    p, E, folds, spots = few.look("B", "leduc5", 1)
    mine, frozen = few.tested(p, E, folds, spots, 1), few.stored("B", "leduc5", "open")[1]
    assert all(np.array_equal(mine[k], frozen[k]) for k in mine) and (MAIN, True) in mine


def test_the_new_networks_stay_out_of_reach():
    with pytest.raises(PermissionError):
        few.look("B", "leduc5", REAL.new_seeds[0])


def test_both_types_get_the_same_spots_in_every_draw():
    """Two types that do equally well at every spot never differ, although one of them has a spot more with nothing to judge."""
    rng = np.random.default_rng(3)
    right = rng.random((6, 2)) * 10
    one = {(MAIN, True): np.stack([right, np.full((6, 2), 10.0)], -1)}
    blank = {(MAIN, True): np.concatenate([one[MAIN, True], np.zeros((1, 2, 2))])}
    tiny = {(MAIN, True): np.concatenate([one[MAIN, True], np.full((1, 2, 2), 1e-9)])}
    d = few.difference([[blank]], [[tiny]], reps=500)
    assert max(abs(x) for x in d.values()) < 1e-6
    other = {(MAIN, True): np.stack([right[::-1], np.full((6, 2), 10.0)], -1)}  # equally good on average, but at other spots
    apart = few.difference([[one]], [[other]], reps=500)
    assert abs(apart["score"]) < 1e-9 and apart["high"] - apart["low"] > 0.05


def test_the_difference_between_the_types_comes_from_the_points_of_the_final_test():
    games = {k: [few.stored(k, g) for g in REAL.games] for k in ("A", "B")}
    d = few.difference(games["A"], games["B"])
    assert d == {k: RESULT["difference"][k] for k in d}
    final = json.loads((numbers.ROOT / "results/final.json").read_text())["new networks"]["main"]
    assert d["score"] == pytest.approx(final["B"]["score"] - final["A"]["score"], abs=1e-9)
    assert RESULT["difference"]["includes zero"] is (d["low"] <= 0 <= d["high"])


def test_the_words_follow_the_rule_that_was_written_down_first():
    f = RESULT["few comparisons"]
    assert f["a yes"] == pytest.approx(sum(v for k, v in f["verdicts"].items() if k.startswith("YES")))
    assert f["could have been missed"] is (f["a yes"] < 0.8) and f["tries"] == 200
    assert sum(f["verdicts"].values()) == pytest.approx(1)


def test_a_thinned_network_loses_other_hands_each_time_and_is_judged_by_the_full_rule():
    most, everything, (one, two) = few.thinned("leduc5", 2, 2)
    assert most == few.comparisons("A", "leduc5", 2) < everything == few.comparisons("B", "leduc5", 2)
    assert one[MAIN, True][..., 1].sum() > 0 and not np.array_equal(one[MAIN, True], two[MAIN, True])
    rng = np.random.default_rng(0)
    said = {few.drawn_again([[one, two, None], [two, one]], rng) for _ in range(3)}  # None: a network that had nothing left
    assert said <= {"YES", "YES, BUT FAINT", "CARD BY CARD", "NO", "UNCLEAR"}


def test_a_difference_without_pairs_on_one_side_is_refused():
    one_sided = {(MAIN, True): np.stack([np.ones((6, 2)), np.tile([1.0, 0.0], (6, 1))], -1)}
    with pytest.raises(ValueError):
        few.difference([[one_sided]], [[one_sided]], reps=50)
