"""FLAWED, kept for the record. Used only by the pilot, scripts 05 and 06.

This version compares weak and strong hands from different public situations, and its
quiet moves differ (weak hands fold, strong hands call), so a reader that sees only
which move was made scores 65%. See LOG.md. The replacement is mismatch.py.

Is there a signal beyond "weak hand" + "about to raise"?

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


def tipping_steps(X, sit, raised, n, n_u, window) -> np.ndarray:
    """Like `steps`, but only just either side of each point where the network tips
    from quiet to raise, so the two moves have almost the same private number.
    Moves must be laid out as n situations times n_u increasing private numbers."""
    A, r = X.reshape(n, n_u, -1), raised.reshape(n, n_u)
    out = np.zeros((n, X.shape[1]))
    for s in range(n):
        cuts = np.where(r[s, 1:] != r[s, :-1])[0] + 1
        edges = np.concatenate([[0], cuts, [n_u]])
        for j, c in enumerate(cuts):
            left = A[s, max(edges[j], c - window) : c].mean(0)
            right = A[s, c : min(edges[j + 2], c + window)].mean(0)
            out[s] += (right - left) * (1 if r[s, c] else -1) / len(cuts)
    return out


ODDS_EDGES = (0.10, 0.25, 0.50, 0.75)


def odds_bin(odds) -> np.ndarray:
    return np.digitize(odds, ODDS_EDGES)


def matched_weights(z, bins) -> np.ndarray:
    """Inside each odds bin, weak and strong hands get equal say. Bins count by how
    many comparisons they can support, and not at all if one side is missing."""
    w = np.zeros(len(z))
    for b in np.unique(bins):
        weak, strong = (bins == b) & z, (bins == b) & ~z
        nw, ns = weak.sum(), strong.sum()
        if nw and ns:
            share = nw * ns / (nw + ns)
            w[weak], w[strong] = share / nw, share / ns
    return w


def held_out_sign(D, z, bins, public, splits=5, folds=5, alpha=1.0, seed=0) -> np.ndarray:
    """[split, situation] True where the held-out step points the right way.
    Whole public situations are held out together. No intercept: a step that is the
    same for every hand cannot help."""
    groups, g = np.unique(public, return_inverse=True)
    right = np.zeros((splits, len(z)), bool)
    for s in range(splits):
        fold = assign_folds(np.zeros(len(groups), int), folds, 1000 * seed + s)[g]
        for f in range(folds):
            tr, te = fold != f, fold == f
            w = matched_weights(z[tr], bins[tr])
            if not te.any() or w.sum() == 0:
                raise ValueError("a fold has no matched weak and strong hands to learn from")
            sd = np.sqrt((D[tr] ** 2).mean(0))
            sd = np.where(sd > 1e-9, sd, 1.0)
            m = LogisticRegression(alpha=alpha, fit_intercept=False, solver="lbfgs", max_iter=2000)
            m.fit(D[tr] / sd, z[tr], sample_weight=w * (w > 0).sum() / w.sum())
            right[s, te] = ((D[te] / sd) @ m.coef_[0] > 0) == z[te]
    return right


def matched_draws(right, z, bins, use, public, reps=4000, seed=0) -> np.ndarray:
    """[1 + reps, net] accuracy with weak and strong hands matched on raise odds.
    Row 0 is the estimate; the rest resample whole public situations."""
    groups, g = np.unique(public, return_inverse=True)
    w = np.vstack([np.ones(len(groups)), resample_weights(len(groups), reps, seed)])[:, g]
    out = np.full((len(w), len(right)), np.nan)
    for k in range(len(right)):
        top, bottom = np.zeros(len(w)), np.zeros(len(w))
        for b in np.unique(bins[k][use[k]]):
            weak, strong = (use[k] & (bins[k] == b) & side for side in (z[k], ~z[k]))
            nw, ns = w[:, weak].sum(1), w[:, strong].sum(1)
            ok = (nw > 0) & (ns > 0)
            share = np.where(ok, nw * ns / np.where(ok, nw + ns, 1), 0)
            aw = w[:, weak] @ right[k][weak] / np.where(ok, nw, 1)
            as_ = w[:, strong] @ right[k][strong] / np.where(ok, ns, 1)
            top += share * (aw + as_) / 2
            bottom += share
        out[:, k] = np.where(bottom > 0, top / np.where(bottom > 0, bottom, 1), np.nan)
    return out


def summary(draws) -> dict:
    """Average the networks inside each draw, then take the 95% interval."""
    d = np.nanmean(draws, 1)
    lo, hi = np.percentile(d[1:], [2.5, 97.5])
    return {"accuracy": float(d[0]), "low": float(lo), "high": float(hi),
            "networks_above_half": int((draws[0] > 0.5).sum()), "networks": draws.shape[1]}
