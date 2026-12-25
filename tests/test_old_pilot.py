"""The main test must give 50% to dull readers and catch a planted signal."""
import numpy as np
import pytest

from pokerface.old_pilot import held_out_sign, matched_draws, odds_bin, steps, summary, tipping_steps


def fake_world(plant, seed=0, n=240, n_u=100, d=20):
    """Weak hands raise less often than strong ones, as in real poker. Activations hold
    a hand signal, a raise signal, a raise-odds signal and (if plant) a mismatch signal."""
    rng = np.random.default_rng(seed)
    weak = rng.random(n) < 0.5
    odds = np.where(weak, rng.beta(1.5, 3, n), rng.beta(3, 1.5, n)).clip(0.03, 0.97)
    sit, u = np.repeat(np.arange(n), n_u), np.tile((np.arange(n_u) + 0.5) / n_u, n)
    flip = rng.random(n) < 0.5
    raised = np.where(flip[sit], u < odds[sit], u >= 1 - odds[sit])
    basis = np.linalg.qr(rng.normal(size=(d, d)))[0]
    X = 0.3 * rng.normal(size=(n, d))[sit] + 0.1 * rng.normal(size=(n * n_u, d))
    X = X + 3 * np.outer(weak[sit], basis[0]) + 3 * np.outer(raised, basis[1])
    X = X + 2 * np.outer(raised * (odds[sit] - 0.5), basis[2])
    if plant:
        X = X + 1.0 * np.outer(weak[sit] == raised, basis[3])
    return X, sit, raised, weak, odds, n


def score(X, sit, raised, weak, odds, n, tip=False):
    D = tipping_steps(X, sit, raised, n, len(X) // n, 3) if tip else steps(X, sit, raised, n)
    bins = odds_bin(odds)
    right = held_out_sign(D, weak, bins, np.arange(n), splits=2).mean(0)
    return summary(matched_draws(right[None], weak[None], bins[None], np.ones((1, n), bool), np.arange(n), reps=500))


def test_hand_plus_raise_plus_odds_scores_half():
    got = [score(*fake_world(False, s))["accuracy"] for s in range(6)]
    assert np.mean(got) == pytest.approx(0.5, abs=0.05)


@pytest.mark.parametrize("tip", [False, True])
def test_planted_mismatch_is_found(tip):
    r = score(*fake_world(True), tip=tip)
    assert r["accuracy"] > 0.9 and r["low"] > 0.8


def test_steps_match_a_direct_calculation():
    X, sit, raised, *_, n = fake_world(True, n=12)
    D = steps(X, sit, raised, n)
    for s in range(n):
        m = sit == s
        assert np.allclose(D[s], X[m & raised].mean(0) - X[m & ~raised].mean(0))


def test_matched_accuracy_gives_half_to_any_rule_based_on_odds_alone():
    rng = np.random.default_rng(0)
    z, bins = rng.random(400) < 0.4, rng.integers(0, 5, 400)
    says_weak = np.array([True, False, True, True, False])[bins]
    d = matched_draws((says_weak == z)[None].astype(float), z[None], bins[None], np.ones((1, 400), bool), np.arange(400), reps=50)
    assert np.allclose(d, 0.5)
