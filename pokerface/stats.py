"""95% intervals that resample whole situations, never single moves."""

from __future__ import annotations

import numpy as np


def resample_weights(n: int, reps: int, seed: int) -> np.ndarray:
    """[reps, n] how many times each situation is drawn."""
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), reps).astype(float)


def rate_with_interval(flagged, total, reps=4000, seed=0) -> dict:
    """flagged, total: [..., situation]. The rate is worked out separately along the
    leading axes (networks, layers), then averaged."""
    flagged, total = np.atleast_2d(flagged), np.atleast_2d(total)
    f = flagged.reshape(-1, flagged.shape[-1])
    t = total.reshape(-1, total.shape[-1])
    w = resample_weights(f.shape[1], reps, seed)
    top, bottom = w @ f.T, w @ t.T
    draws = np.nanmean(np.where(bottom > 0, top / np.where(bottom > 0, bottom, 1), np.nan), 1)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return {
        "rate": float(np.mean(f.sum(1) / t.sum(1))), "low": float(lo), "high": float(hi),
        "situations": int((t.sum(0) > 0).sum()),
    }
