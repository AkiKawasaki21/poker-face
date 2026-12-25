"""Made-up networks where the right answer is known. Dull ones must score 50%."""
import numpy as np
import pytest

from pokerface.mismatch import base_weights, cross_validated, even_odds, fit, interval, make_pairs, resample, steps, tally


def world(kind, seed=0, spots=70, stakes=4, cards=8, n_u=80, d=48):
    """Hands 0..7 at many tables; which hands are weak depends on the table, and weak hands
    bet less often. Every world is full of dull signals: the hand, the bet, a betting code
    that depends on the table, four different codes for how often this hand is bet, and how
    sure the network is."""
    rng = np.random.default_rng(seed)
    B = np.linalg.qr(rng.normal(size=(d, d)))[0]
    rows = []
    for s in range(spots):
        cut = rng.integers(2, 6)
        for k in range(stakes):
            for c in range(cards):
                if rng.random() < 0.7 and c != cut:
                    rows.append((s * stakes + k, s, c, c < cut, rng.beta(2, 4) if c < cut else rng.beta(3, 3)))
    table, spot, card, weak, odds = map(np.array, zip(*rows))
    weak, n = weak.astype(bool), len(table)
    row, u = np.repeat(np.arange(n), n_u), rng.random(n * n_u)
    bet = u < odds[row]
    r, o = bet.astype(float), odds[row]
    sure = np.tanh(4 * np.abs(u - o))
    X = 0.2 * rng.normal(size=(n * n_u, d))
    X += 2 * np.outer(weak[row], B[0]) + 3 * np.outer(r, B[1]) + np.outer(sure, B[2]) + np.outer(sure * r, B[3])
    X += (r[:, None] * rng.normal(size=(spots, 6))[spot][row]) @ B[4:10]
    for i, code in enumerate((o, (o - 0.5) ** 2 * 3, np.exp(-6 * o), (o > 0.3) * 1.0)):
        X += np.outer(r * code, B[10 + i])
    if kind == "bluff":
        X += np.outer(r * weak[row], B[14])
    if kind == "card by card":  # its own betting code for every card, no idea of weak or strong
        X += 2.0 * r[:, None] * B[15:23][card][row]
    share = np.bincount(row, r, n) / n_u
    return steps(X, row, bet, n), make_pairs(weak, ~weak, card, table, spot, share)


def score(kind, new_cards, seed=0):
    D, p = world(kind, seed)
    r = cross_validated(D, p, new_cards, seed=seed)
    return interval(resample([tally(r, p, np.unique(p.spot))], reps=300))


@pytest.mark.parametrize("new_cards", [False, True])
def test_dull_network_scores_half(new_cards):
    got = [score("dull", new_cards, s)["score"] for s in range(8)]
    assert np.mean(got) == pytest.approx(0.5, abs=0.04)


@pytest.mark.parametrize("new_cards", [False, True])
def test_real_bluff_signal_is_found(new_cards):
    r = score("bluff", new_cards)
    assert r["score"] > 0.8 and r["low"] > 0.7


def test_card_by_card_codes_pass_only_when_the_cards_are_familiar():
    assert np.mean([score("card by card", False, s)["score"] for s in range(4)]) > 0.65
    # One such network is erratic on new cards (only 8 cards, so few independent tries),
    # but on average it gains nothing. This is why intervals also resample networks.
    assert np.mean([score("card by card", True, s)["score"] for s in range(6)]) < 0.55


def test_table_and_move_cancel_exactly():
    _, p = world("dull")
    n = max(p.up.max(), p.down.max()) + 1
    table_of = np.zeros(n, int)
    table_of[p.up], table_of[p.down] = p.table, p.table
    D = np.eye(table_of.max() + 1)[table_of]  # any step that depends only on the table
    assert np.allclose(D[p.up] - D[p.down], 0)
    assert np.all(cross_validated(D, p, False) == 0.5)


def test_betting_odds_alone_score_exactly_half():
    _, p = world("dull")
    w = even_odds(p, base_weights(p))
    for says_up in (p.up_bets_more, ~p.up_bets_more):
        assert (w * says_up).sum() / w.sum() == pytest.approx(0.5)


def test_steps_match_a_direct_sum():
    rng = np.random.default_rng(0)
    X, row, bet = rng.normal(size=(300, 4)), np.repeat(np.arange(3), 100), rng.random(300) < 0.4
    D = steps(X, row, bet, 3)
    for i in range(3):
        assert np.allclose(D[i], X[(row == i) & bet].mean(0) - X[(row == i) & ~bet].mean(0))


def test_every_spot_has_the_same_say():
    _, p = world("dull")
    assert np.allclose(np.bincount(np.unique(p.spot, return_inverse=True)[1], base_weights(p)), 1)


def test_solver_agrees_with_a_standard_library():
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(0)
    E, w = rng.normal(0.2, 1, (200, 6)), rng.random(200)
    sd = np.sqrt((E**2).mean(0))
    m = LogisticRegression(alpha=1.0, fit_intercept=False, tol=1e-10, max_iter=5000)
    m.fit(np.vstack([E, -E]) / sd, np.repeat([1, 0], 200), sample_weight=np.tile(w * 25 / w.sum(), 2))
    assert np.allclose(fit(E, w, 50, 1.0), m.coef_[0] / sd, atol=1e-4)
