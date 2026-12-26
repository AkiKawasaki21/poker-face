"""Invented networks where the right answer is known. Dull ones must score 50%."""
from dataclasses import replace

import numpy as np
import pytest

from pokerface.imitate import grid
from pokerface.mismatch import (SURE, Hands, base_weights, compare, cross_validated, crossing, curve_in_detail,
                                equally_sure, even_odds, fit, held_out, highest_sureness, interval, make_pairs, odds_gap,
                                pooled, random_folds, resample, resample_part, same_curves, steepness, steps, tally, verdict,
                                wording, worth)


def hands(seed, spots=70, stakes=4, cards=8, n_u=200, weak_keen=2.0, paired=0.0):
    """Hands 0..7 at many tables. Which hands are weak depends on the table. Weak hands are
    bet less often, and the network is `weak_keen` times as sure of its move with them.
    paired: at this share of the spots one low card is strong, because it pairs with the public card."""
    rng, luck, rows = np.random.default_rng(seed), np.random.default_rng([seed, 2]), []
    for s in range(spots):
        cut = rng.integers(2, 6)
        pair = luck.integers(0, cut) if luck.random() < paired else -1
        for k in range(stakes):
            for c in range(cards):
                if rng.random() < 0.7 and c != cut:
                    weak = c < cut and c != pair
                    rows.append((s * stakes + k, s, c, weak, rng.beta(2, 4) if weak else rng.beta(3, 3)))
    table, spot, card, weak, odds = map(np.array, zip(*rows))
    weak = weak.astype(bool)
    keen = np.where(weak, weak_keen, 1.0) * rng.gamma(4, 0.25, len(odds))
    margin = 4 * keen[:, None] * (odds[:, None] - grid(n_u))
    return Hands((margin > 0).mean(1), table, spot, card, card / cards, weak, ~weak, margin), odds, keen


def world(kind, seed=0, matched=True, d=48, **size):
    """(pairs, compared steps) for a network full of dull signals: the hand, the bet, a
    betting code that depends on the spot, four codes for how often this hand is bet, and
    eight units that respond to how sure the network is.
    matched=False compares each hand at its own most and least sure moments instead."""
    h, odds, keen = hands(seed, **size)
    p, rng = make_pairs(h), np.random.default_rng([seed, 1])
    B = np.linalg.qr(rng.normal(size=(d, d)))[0]
    u = equally_sure(h, p)
    if not matched:
        own = np.array([[[crossing(m, s * end) for s in SURE] for end in (m.max(), m.min())] for m in h.margin])
        u = own[np.stack([p.up, p.down], 1)]
    who = np.broadcast_to(np.stack([p.up, p.down], 1)[:, :, None, None], u.shape).ravel()
    bet = np.broadcast_to(np.array([1.0, 0.0])[None, None, :, None], u.shape).ravel()
    margin, o = 4 * keen[who] * (odds[who] - u.ravel()), h.odds[who]
    X = 2 * np.outer(h.weak[who], B[0]) + 3 * np.outer(bet, B[1])
    X += np.maximum(margin[:, None] * rng.normal(size=8) + 0.5 * rng.normal(size=8), 0) @ B[23:31]
    X += (bet[:, None] * rng.normal(size=(h.spot.max() + 1, 6))[h.spot[who]]) @ B[4:10]
    for i, code in enumerate((o, (o - 0.5) ** 2 * 3, np.exp(-6 * o), (o > 0.3) * 1.0)):
        X += np.outer(bet * code, B[10 + i])
    if kind == "bluff":
        X += np.outer(bet * h.weak[who], B[14])
    if kind == "code per card":  # its own betting code for every card, no idea of weak or strong
        X += 2.0 * bet[:, None] * B[15:23][h.card[who]]
    if kind == "code per spot":  # its own bluff code at every spot, nothing shared
        X += (bet * h.weak[who])[:, None] * rng.normal(size=(h.spot.max() + 1, d))[h.spot[who]]
    if kind == "dial":  # betting activity slides with the card
        X += np.outer(bet * h.card[who] / 4, B[14])
    if kind == "output curve":  # betting activity that shows how sure the network ever gets with this hand
        X += (bet[:, None] * np.maximum(np.log(keen[who])[:, None] * rng.normal(size=8) + rng.normal(size=8), 0)) @ B[15:23]
    M = X.reshape(*u.shape, d).mean(3)
    return p, compare(M + 0.03 * rng.normal(size=M.shape))


def score(kind, new_cards, seed=0, fair=True, **kw):
    p, E = world(kind, seed, **kw)
    fold = random_folds(p.spot, np.unique(p.spot), 5, seed)
    right = cross_validated(p, E, p, E, new_cards, fold, fold)
    return interval(resample([tally(right, p, np.unique(p.spot), fair)], reps=300), 95)


def on_higher_cards(kind, seed=0, **kw):
    """(whole score, draws of the pairs where the weak hand has the higher card, their share)"""
    p, E = world(kind, seed, paired=0.5, **kw)
    fold, spots = random_folds(p.spot, np.unique(p.spot), 5, seed), np.unique(p.spot)
    right = cross_validated(p, E, p, E, True, fold, fold)
    whole, part = tally(right, p, spots), tally(right, p, spots, only=p.card_up > p.card_down)
    x = resample_part([whole], [part], reps=300)
    return resample([whole], reps=300), x[:, 0] / x[:, 1], x[0, 1]


def average(kind, new_cards, seeds, **kw):
    return np.mean([score(kind, new_cards, s, **kw)["score"] for s in range(seeds)])


@pytest.mark.parametrize("new_cards", [False, True])
def test_dull_network_scores_half(new_cards):
    assert average("dull", new_cards, 8) == pytest.approx(0.5, abs=0.04)


@pytest.mark.parametrize("weak_keen", [0.7, 2.0])
@pytest.mark.parametrize("new_cards", [False, True])
def test_traces_of_the_output_curve_score_half(new_cards, weak_keen):
    """The network gets surer (or less sure) with weak hands, and its activity shows how sure it
    ever gets. That says nothing about bluffs. With plain scoring it looks like a signal."""
    assert average("output curve", new_cards, 8, weak_keen=weak_keen, fair=False) > 0.6
    assert average("output curve", new_cards, 8, weak_keen=weak_keen) == pytest.approx(0.5, abs=0.04)


def test_a_real_signal_is_still_found():
    for weak_keen in (0.7, 2.0):
        assert average("bluff", True, 3, weak_keen=weak_keen) > average("bluff", True, 3, weak_keen=weak_keen, fair=False) - 0.03 > 0.8


def average_gap(p, w):
    """[fact] output curve of the weak minus the strong hand, averaged over pairs and over the two sides"""
    gap = p.curve_up - p.curve_down
    gap = np.clip(gap / np.sqrt(np.average(gap**2, axis=0, weights=base_weights(p))), -3, 3)
    return np.mean([np.average(gap[m], axis=0, weights=w[m]) for m in (p.up_bets_more, ~p.up_bets_more)], 0)


def test_weak_and_strong_hands_get_the_same_output_curve_on_average():
    p = world("dull", weak_keen=1.35)[0]
    before = base_weights(p)
    after = same_curves(p, before)
    assert np.abs(average_gap(p, before)).max() > 0.2 and np.abs(average_gap(p, after)).max() < 0.02
    for m in (p.up_bets_more, ~p.up_bets_more):
        assert after[m].sum() == pytest.approx(before[m].sum())  # both sides keep their say
    assert (after > 0).all() and after.max() < 10 * before.max()


def test_nothing_is_changed_where_nothing_differs():
    p = world("dull", weak_keen=1.35)[0]
    twice = p.take(np.tile(np.arange(len(p)), 2))
    flip = np.arange(len(twice)) >= len(p)  # every pair once more, with the output curves of its hands exchanged
    twin = replace(twice, curve_up=np.where(flip[:, None], twice.curve_down, twice.curve_up), curve_down=np.where(flip[:, None], twice.curve_up, twice.curve_down))
    w = base_weights(twin)
    assert np.allclose(same_curves(twin, w), w)


def test_the_weights_stay_sane_with_hardly_any_pairs():
    p = world("dull")[0]
    for few in ([0], [0, 1], np.arange(5), np.flatnonzero(p.up_bets_more)[:12]):
        q = p.take(np.array(few))
        w = same_curves(q, base_weights(q))
        assert np.isfinite(w).all() and (w > 0).all() and w.sum() == pytest.approx(base_weights(q).sum())


def test_a_part_and_the_rest_add_up_to_the_whole_score():
    p, E = world("bluff", 0, paired=0.5)
    fold, spots, higher = random_folds(p.spot, np.unique(p.spot), 5, 0), np.unique(p.spot), p.card_up > p.card_down
    right = cross_validated(p, E, p, E, True, fold, fold)
    networks = [tally(right, p, spots), tally(1 - right, p, spots)]
    parts = [[tally(r, p, spots, only=m) for r in (right, 1 - right)] for m in (higher, ~higher)]
    a, b = (resample_part(networks, x, reps=200) for x in parts)
    assert 0.02 < a[0, 1] < 0.4 and np.allclose(a[:, 1] + b[:, 1], 1)
    assert np.allclose(a[:, 0] + b[:, 0], resample(networks, reps=200))


def test_a_code_for_weak_hands_and_a_code_for_low_cards_are_told_apart():
    """Both get a yes. Only where the weak hand has the higher card do they differ."""
    for seed in range(2):
        whole, higher, share = on_higher_cards("bluff", seed, weak_keen=1.0)
        assert whole[0] > 0.75 and share > 0.02
        assert wording(interval(higher, 97.5)) == "an extra signal that depends on hand strength"
        whole, higher, _ = on_higher_cards("dial", seed, weak_keen=1.0)
        assert whole[0] > 0.75
        assert wording(interval(higher, 97.5)) == "an extra signal that depends on the own card"


def test_what_a_yes_is_called():
    said = lambda low, high: wording({"low": low, "high": high})
    assert said(0.501, 0.7) == "an extra signal that depends on hand strength"
    assert said(0.3, 0.499) == "an extra signal that depends on the own card"
    for unsure in ((0.5, 0.7), (0.3, 0.5), (0.4, 0.6), (0.0, 1.0)):
        assert said(*unsure) == "an extra signal, and we can't tell hand strength from card height"


def test_extreme_output_curves_never_turn_weights_into_nothing():
    """One side of the betting odds has a few pairs with curves far from all others."""
    p = world("dull")[0]
    far = p.up_bets_more & (np.cumsum(p.up_bets_more) <= 3)
    q = p.take(far | ~p.up_bets_more)
    for size in (5, 50, 5000):
        odd = replace(q, curve_up=q.curve_up + size * q.up_bets_more[:, None])
        w = same_curves(odd, base_weights(odd))
        assert np.isfinite(w).all() and (w >= 0).all()
        assert all(w[m].sum() == pytest.approx(base_weights(odd)[m].sum()) for m in (q.up_bets_more, ~q.up_bets_more))


def test_pairs_keep_their_worth_unless_the_curves_are_too_different():
    kept = lambda p: np.divide(*worth(np.ones(len(p)), p)[::-1])
    assert kept(world("dull", weak_keen=1.0)[0]) > 0.95
    assert kept(world("dull", weak_keen=8.0)[0]) < 0.5
    p = world("dull")[0]
    assert (worth(np.full(len(p), np.nan), p) == 0).all()


def test_a_missing_fact_is_an_error_and_not_a_silent_gap():
    p = world("dull")[0]
    bad = p.curve_up.copy()
    bad[0, 0] = np.nan
    with pytest.raises((ValueError, np.linalg.LinAlgError)):
        same_curves(replace(p, curve_up=bad), base_weights(p))


@pytest.mark.parametrize("trap", ["more extreme", "goes with the odds"])
def test_the_control_in_detail_sees_what_the_weights_leave(trap):
    """The six facts are equal on average, but weak hands have more extreme curves, or curves that
    follow the betting odds the other way round. The weights can't even that out."""
    p, _ = world("dull", weak_keen=1.0)
    rng, z = np.random.default_rng(4), lambda: np.random.default_rng(5).normal(size=p.curve_up.shape)
    o = p.odds_up[:, None] - p.odds_up.mean()
    weak = 2 * z() if trap == "more extreme" else z() + 6 * o
    p = replace(p, curve_up=weak, curve_down=rng.normal(size=weak.shape))
    spots, fold = np.unique(p.spot), random_folds(p.spot, np.unique(p.spot), 5, 0)
    seen = {}
    for name, X in (("facts", p.curve_up - p.curve_down), ("in detail", curve_in_detail(p))):
        seen[name] = resample([tally(cross_validated(p, X, p, X, True, fold, fold), p, spots)], reps=20)[0]
    assert abs(seen["facts"] - 0.5) < 0.08 and seen["in detail"] > 0.7


def test_the_dull_network_would_pass_if_sureness_were_not_matched():
    """Shows that the tests above have teeth. The weights catch this case too."""
    assert average("dull", False, 4, matched=False, fair=False) > 0.6
    assert average("dull", False, 4, matched=False) == pytest.approx(0.5, abs=0.04)


@pytest.mark.parametrize("new_cards", [False, True])
def test_real_bluff_signal_is_found(new_cards):
    r = score("bluff", new_cards)
    assert r["score"] > 0.8 and r["low"] > 0.7


def test_a_code_per_card_passes_only_when_the_cards_are_familiar():
    assert average("code per card", False, 4) > 0.65
    # One such network is erratic on new cards (only 8 cards, so few independent tries), but
    # the average must be half: not above, and not below either, or real signals would hide.
    # One network varies by 14 points, so 24 of them pin the average down to about 3.
    assert average("code per card", True, 24) == pytest.approx(0.5, abs=0.08)


@pytest.mark.parametrize("new_cards", [False, True])
def test_a_separate_code_at_every_spot_scores_half(new_cards):
    assert average("code per spot", new_cards, 24) == pytest.approx(0.5, abs=0.04)


def test_a_strength_dial_also_passes():
    """Not a bug but a limit, stated in PLAN.md: the weak hand nearly always has the lower
    card, so activity that just slides with card strength counts as a yes too."""
    assert score("dial", True)["score"] > 0.8


def test_crossing_is_exact_even_when_sureness_goes_up_and_down():
    u = grid(400)
    wiggly = np.sin(9 * u) + 0.3 * np.sin(31 * u)
    for want in (-0.8, -0.1, 0.02, 0.5, 1.0):
        x = crossing(wiggly, want)
        assert np.sin(9 * x) + 0.3 * np.sin(31 * x) == pytest.approx(want, abs=2e-3)


def test_both_hands_are_equally_sure_at_the_chosen_moments():
    h, odds, keen = hands(0)
    p = make_pairs(h)
    u = equally_sure(h, p)
    m = np.stack([4 * keen[k][:, None, None] * (odds[k][:, None, None] - u[:, j]) for j, k in enumerate((p.up, p.down))], 1)
    assert np.allclose(m[:, 0], m[:, 1], atol=1e-9)
    assert (m[:, :, 0] > 0).all() and (m[:, :, 1] < 0).all()  # it bets, then it checks
    for k, i in ((p.up, 0), (p.down, 1)):  # never surer than the hand ever gets
        assert (m[:, i, 0].max(1) < h.margin[k].max(1)).all() and (m[:, i, 1].min(1) > h.margin[k].min(1)).all()


def test_steepness_is_the_slope_of_the_margin():
    h, _, keen = hands(0)
    who, u = np.array([0, 3, 5, 5]), np.array([0.1, 0.5, 0.0, 1.0])
    assert np.allclose(steepness(h, who, u) * np.median(np.abs(h.margin)), 4 * keen[who])


def test_the_shape_of_the_output_curve():
    h, odds, keen = hands(0)
    p, usual = make_pairs(h), np.median(np.abs(h.margin))
    top = highest_sureness(h) * usual
    assert np.allclose(top[:, 0], h.margin.max(1)) and np.allclose(top[:, 1], -h.margin.min(1))
    u = equally_sure(h, p)
    for side, (who, facts) in enumerate(((p.up, p.curve_up), (p.down, p.curve_down))):
        assert np.allclose(facts[:, :3], np.log(4 * keen[who] / usual)[:, None], atol=1e-2)  # straight lines: one slope everywhere
        assert np.allclose(np.exp(facts[:, 3:5]), highest_sureness(h)[who])
        assert np.allclose(np.exp(facts[:, 5]), np.abs(u[:, side, 0].mean(1) - u[:, side, 1].mean(1)) + 1e-3)


def test_how_steep_the_output_is_where_the_network_changes_its_mind():
    h, odds, keen = hands(0)
    bent = replace(h, margin=np.tanh(6 * keen[:, None] * (odds[:, None] - grid(h.margin.shape[1]))))  # steepest in the middle
    p, usual = make_pairs(bent), np.median(np.abs(bent.margin))
    assert np.allclose(np.exp(p.curve_up[:, 2]) * usual, 6 * keen[p.up], rtol=0.02)
    assert (p.curve_up[:, :2] < p.curve_up[:, 2:3]).all()


def test_table_and_move_cancel_exactly():
    p = world("dull")[0]
    rng = np.random.default_rng(0)
    M = np.zeros((len(p), 2, 2, 20)) + rng.normal(size=(p.table.max() + 1, 20))[p.table][:, None, None]
    M += np.array([1.0, 0.0])[None, None, :, None] * rng.normal(size=(p.table.max() + 1, 20))[p.table][:, None, None]
    assert np.allclose(compare(M), 0)
    assert np.allclose(steps(M)[:, 0], steps(M)[:, 1])


def test_a_cubic_curve_of_the_betting_odds_is_removed_exactly():
    p = world("dull")[0]
    E = odds_gap(p) @ np.random.default_rng(0).normal(size=(3, 20))
    fold = random_folds(p.spot, np.unique(p.spot), 5, 0)
    for new in (False, True):
        r = cross_validated(p, E, p, E, new, fold, fold)
        assert np.nanmin(r) == np.nanmax(r) == 0.5


def test_new_cards_means_the_reader_never_saw_either_card():
    p, E = world("dull")
    rng, seen, test = np.random.default_rng(0), np.arange(len(p)) % 2 == 0, np.arange(len(p)) % 2 == 1
    first = held_out(p.take(seen), E[seen], p.take(test), E[test], True)
    q = p.take(test)
    pair = (q.card_up[0], q.card_down[0])
    touched = np.isin(p.card_up, pair) | np.isin(p.card_down, pair)  # scramble all it must not see
    E2 = np.where(touched[:, None], rng.normal(size=E.shape), E)
    again = held_out(p.take(seen), E2[seen], q, E[test], True)
    mine = (q.card_up == pair[0]) & (q.card_down == pair[1])
    assert np.array_equal(first[mine], again[mine]) and not np.array_equal(first[~mine], again[~mine])


def test_missing_values_stop_loudly():
    p, E = world("dull", spots=20)
    E[3, 2] = np.nan
    with pytest.raises(ValueError):
        held_out(p, E, p, E, False)


def test_one_sided_data_stops_loudly():
    p = world("dull")[0]
    q = p.take(p.up_bets_more)
    with pytest.raises(ValueError):
        even_odds(q, base_weights(q))
    with pytest.raises(ValueError):
        resample([tally(np.ones(len(q)), q, np.unique(p.spot))], reps=10)


def test_betting_odds_side_alone_scores_exactly_half():
    p = world("dull")[0]
    w = even_odds(p, base_weights(p))
    for says_up in (p.up_bets_more, ~p.up_bets_more):
        assert (w * says_up).sum() / w.sum() == pytest.approx(0.5)


def test_swapping_labels_exchanges_the_two_hands():
    p = world("dull")[0]
    q = p.swap(np.ones(len(p), bool))
    assert (q.up == p.down).all() and (q.card_down == p.card_up).all() and (q.up_bets_more == (p.odds_down > p.odds_up)).all()


def test_same_side_pairs_put_the_weaker_hand_first():
    h = hands(0)[0]
    for kind, side in (("weak", h.weak), ("strong", h.strong)):
        p = make_pairs(h, kind)
        assert len(p) > 50 and side[p.up].all() and side[p.down].all()
        assert (h.strength[p.up] < h.strength[p.down]).all() and (h.table[p.up] == h.table[p.down]).all()


def test_every_spot_has_the_same_say():
    p = world("dull")[0]
    assert np.allclose(np.bincount(np.unique(p.spot, return_inverse=True)[1], base_weights(p)), 1)


def test_solver_agrees_with_a_standard_library():
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(0)
    E, w = rng.normal(0.2, 1, (200, 6)), rng.random(200)
    sd = np.sqrt((E**2).mean(0))
    m = LogisticRegression(alpha=1.0, fit_intercept=False, tol=1e-10, max_iter=5000)
    m.fit(np.vstack([E, -E]) / sd, np.repeat([1, 0], 200), sample_weight=np.tile(w * 25 / w.sum(), 2))
    assert np.allclose(fit(E, w, 50, 1.0), m.coef_[0] / sd, atol=1e-4)


def test_spots_with_nothing_to_judge_do_not_count_as_spots():
    p = world("dull", spots=20)[0]
    right = (np.arange(len(p)) % 3 > 0).astype(float)
    few = resample([tally(right, p, np.unique(p.spot))], reps=200)
    many = resample([tally(right, p, np.arange(500))], reps=200)
    assert np.allclose(few, many)


def test_pooling_games_gives_every_spot_equal_say():
    assert pooled([np.array([0.5, 0.6]), np.array([0.8, 0.9])], [10, 30]) == pytest.approx([0.725, 0.825])


def test_verdict_follows_the_rule_in_the_plan():
    noise = np.random.default_rng(0).normal(size=(3, 4000))
    draws = lambda score, sd, k=0: np.concatenate([[score], score + sd * noise[k]])
    half = draws(0.5, 0.02, 1)
    say = lambda new, familiar=half, controls=(), spots=50: verdict(new, familiar, controls, controls, spots)
    assert say(draws(0.70, 0.02)) == "YES"
    assert say(draws(0.60, 0.02)) == "YES, BUT FAINT"
    assert say(draws(0.52, 0.03), draws(0.70, 0.02)) == "CARD BY CARD"
    assert say(draws(0.52, 0.03)) == "NO"
    assert say(draws(0.54, 0.01)) == "UNCLEAR"  # clearly above 50%, but tiny
    assert say(draws(0.52, 0.10)) == "UNCLEAR"  # could still be large
    assert say(draws(0.44, 0.01)) == "UNCLEAR"  # clearly below 50%: something is off
    assert say(draws(0.70, 0.02), spots=9) == "UNCLEAR"  # too little to judge
    assert verdict(draws(0.70, 0.02), half, [], [], 50, kept=0.6) == "YES"
    assert verdict(draws(0.70, 0.02), half, [], [], 50, kept=0.4) == "UNCLEAR"  # weak and strong hands can't be compared
    # the whole interval has to lie above every control as well
    assert say(draws(0.60, 0.02), controls=[draws(0.58, 0.02, 2)]) == "UNCLEAR"
    assert say(draws(0.75, 0.02), controls=[draws(0.58, 0.02, 2)]) == "YES"
    assert say(draws(0.60, 0.02), controls=[draws(0.52, 0.02, 2)]) == "YES, BUT FAINT"
    assert say(draws(0.52, 0.03), draws(0.70, 0.02), [draws(0.69, 0.02, 2)]) == "NO"  # a dull reader does as well
    for score in (0.58, 0.65, 0.80):  # a control that explains everything always blocks a yes
        assert not say(draws(score, 0.02), controls=[draws(score, 0.02)]).startswith("YES")
