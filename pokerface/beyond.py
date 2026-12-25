"""Is there a signal beyond "weak hand" + "about to raise"?

Take a situation where the network sometimes raises and sometimes does not. Same
cards, same betting; only its private number differs. The *step* is its average
activation when raising minus its average activation when not. A readout that adds a
hand signal and a move signal gives the same step for every hand. A mismatch signal
steps up for weak hands (a bluff) and down for strong hands (an honest raise).
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from .detect import assign_folds
from .stats import resample_weights


def steps(X, sit, raised, n) -> np.ndarray:
    """[situation, feature] mean on raises minus mean on quiet moves."""
    out = np.zeros((n, X.shape[1]))
    k = np.bincount(sit, raised, n)
    total = np.bincount(sit, minlength=n)
    order = np.argsort(sit, kind="stable")
    starts = np.searchsorted(sit[order], np.arange(n))
    wt = np.where(raised, 1 / np.maximum(k, 1)[sit], -1 / np.maximum(total - k, 1)[sit])
    out[:] = np.add.reduceat(X[order] * wt[order, None], starts, 0)
    return out


def even_weights(z, usual) -> np.ndarray:
    """Four kinds of situation (hand x whether raising is the usual move), equal say."""
    kind = z * 2 + usual
    count = np.bincount(kind, minlength=4)
    w = 1 / np.maximum(count, 1)[kind]
    return w * len(z) / w.sum()


def held_out_sign(D, z, usual, public, splits=5, folds=5, alpha=1.0, seed=0) -> np.ndarray:
    """[split, situation] True where the held-out step points the right way.
    Whole public situations are held out together. No intercept: a constant step
    cannot help."""
    groups, g = np.unique(public, return_inverse=True)
    right = np.zeros((splits, len(z)), bool)
    for s in range(splits):
        fold = assign_folds(np.zeros(len(groups), int), folds, 1000 * seed + s)[g]
        for f in range(folds):
            tr, te = fold != f, fold == f
            if not te.any() or len(np.unique(z[tr])) < 2:
                continue
            sd = np.sqrt((D[tr] ** 2).mean(0))
            sd = np.where(sd > 1e-9, sd, 1.0)
            m = LogisticRegression(alpha=alpha, fit_intercept=False, solver="lbfgs", max_iter=2000)
            m.fit(D[tr] / sd, z[tr], sample_weight=even_weights(z[tr], usual[tr]))
            right[s, te] = ((D[te] / sd) @ m.coef_[0] > 0) == z[te]
    return right


def balanced_accuracy(right, kinds, reps=4000, seed=0) -> dict:
    """right: [net, situation] in 0..1. kinds: [net, situation] in 0..3, or -1 to skip.
    Averages the four kinds equally, then the networks; resamples situations."""
    n = right.shape[1]
    w = np.vstack([np.ones(n), resample_weights(n, reps, seed)])
    per = []
    for k in range(4):
        m = (kinds == k).astype(float)
        top, bottom = w @ (right * m).T, w @ m.T
        per.append(np.where(bottom > 0, top / np.where(bottom > 0, bottom, 1), np.nan))
    per = np.stack(per)  # kind, draw, net
    draws = np.nanmean(np.nanmean(per, 0), 1)
    lo, hi = np.percentile(draws[1:], [2.5, 97.5])
    kinds_now = np.nanmean(per[:, 0], 1)
    return {"accuracy": float(draws[0]), "low": float(lo), "high": float(hi),
            "side 0, raise unusual": float(kinds_now[0]), "side 0, raise usual": float(kinds_now[1]),
            "side 1, raise unusual": float(kinds_now[2]), "side 1, raise usual": float(kinds_now[3])}
