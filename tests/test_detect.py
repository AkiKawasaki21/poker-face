import numpy as np
import pytest
import torch

from pokerface.detect import assign_folds, crossfit, fit_logistic, per_situation
from pokerface.nets import Ensemble
from pokerface.stats import rate_with_interval


def test_logistic_weights_apply_to_raw_inputs():
    rng = np.random.default_rng(0)
    X = rng.normal(5, [1, 10, 0.1], (2000, 3))
    y = X[:, 0] + 0.1 * X[:, 1] > 5.5
    w, b = fit_logistic(X, y)
    assert ((X @ w + b > 0) == y).mean() > 0.97


def test_folds_never_split_a_situation_and_stay_even():
    strata = np.array([0] * 23 + [1] * 41)
    fold = assign_folds(strata, 5, 0)
    assert np.ptp(np.bincount(fold)) <= 1
    assert all(np.ptp(np.bincount(fold[strata == s], minlength=5)) <= 1 for s in (0, 1))


def test_held_out_detector_cannot_memorise_situations():
    """Random labels per situation: a leaky split would score far above half."""
    rng = np.random.default_rng(0)
    n, k = 200, 20
    sit = np.repeat(np.arange(n), k)
    X = rng.normal(size=(n, 50))[sit] + 0.01 * rng.normal(size=(n * k, 50))
    y = rng.integers(0, 2, n)[sit].astype(bool)
    fold = assign_folds(np.zeros(n, int), 5, 0)[sit]
    right = (crossfit(X, y, np.ones(len(y), bool), fold) > 0) == y
    assert 0.35 < right.mean() < 0.65


def test_interval_ignores_repeated_moves_inside_a_situation():
    rng = np.random.default_rng(0)
    flagged = rng.integers(0, 2, 60).astype(float)
    one = rate_with_interval(flagged, np.ones(60))
    many = rate_with_interval(flagged * 500, np.ones(60) * 500)
    assert one["low"] == pytest.approx(many["low"]) and one["high"] == pytest.approx(many["high"])


def test_interval_covers_the_truth_about_95_percent_of_the_time():
    rng = np.random.default_rng(0)
    hits = 0
    for t in range(300):
        p = rng.beta(2, 2, 80)
        r = rate_with_interval(rng.binomial(20, p).astype(float), np.full(80, 20.0), reps=400, seed=t)
        hits += r["low"] <= 0.5 <= r["high"]
    assert 0.90 < hits / 300 < 0.985


def test_per_situation_counts():
    f, t = per_situation(np.array([1, 0, 1, 1]), np.array([0, 0, 1, 2]), np.array([True, True, True, False]), 3)
    assert f.tolist() == [1, 1, 0] and t.tolist() == [2, 1, 0]


def test_a_seed_gives_the_same_network_alone_or_in_a_group(tmp_path):
    pair, alone = Ensemble.fresh([3, 4], 7, 3), Ensemble.fresh([4], 7, 3)
    x = torch.randn(5, 7)
    assert torch.allclose(pair(x)[1], alone(x)[0], atol=1e-6)
    pair.save(tmp_path)
    assert torch.allclose(Ensemble.load(tmp_path, [4])(x)[0], alone(x)[0], atol=1e-6)
