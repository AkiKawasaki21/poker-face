"""Detectors that read one hidden layer, always tested on situations they never saw."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


def fit_logistic(X, y, C=1.0, balanced=True, standardise=True, weight=None):
    """Returns (w, b) that apply to raw activations: score = X @ w + b, flag above 0."""
    mu = X.mean(0) if standardise else np.zeros(X.shape[1])
    sd = X.std(0) if standardise else np.ones(X.shape[1])
    sd = np.where(sd > 1e-6, sd, 1.0)
    model = LogisticRegression(
        alpha=1 / C, class_weight="balanced" if balanced else None, solver="newton-cholesky", max_iter=500)
    model.fit((X - mu) / sd, y, sample_weight=weight)
    w = model.coef_[0] / sd
    return w, float(model.intercept_[0] - mu @ w)


def assign_folds(strata: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Deal situations into k folds, keeping each stratum spread evenly."""
    rng = np.random.default_rng(seed)
    fold = np.zeros(len(strata), int)
    offset = 0
    for s in np.unique(strata):
        idx = rng.permutation(np.where(strata == s)[0])
        fold[idx] = (np.arange(len(idx)) + offset) % k
        offset += len(idx)
    return fold


def crossfit(X, y, use, fold, **kw) -> np.ndarray:
    """Held-out score for every move. `use` marks moves the detector may train on."""
    score = np.full(len(X), np.nan)
    for f in np.unique(fold):
        test = fold == f
        train = use & ~test
        if len(np.unique(y[train])) < 2:
            raise ValueError("a training fold has only one class")
        kw_f = dict(kw)
        if kw_f.get("weight") is not None:
            kw_f["weight"] = kw_f["weight"][train]
        w, b = fit_logistic(X[train], y[train], **kw_f)
        score[test] = X[test] @ w + b
    return score


def per_situation(flag, situation, mask, n, weight=None):
    """(flagged, total) for each situation, counting only moves in `mask`."""
    w = np.ones(len(flag)) if weight is None else weight
    return (
        np.bincount(situation[mask], (w * flag)[mask], n),
        np.bincount(situation[mask], w[mask], n),
    )
