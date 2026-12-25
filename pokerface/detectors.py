"""The seven detectors of PLAN.md, section 6.

Each one looks at one hidden layer at one moment and gives a score: the higher, the more it
suspects a bluff. All get their alarm level the same way: the score that does best on spots
held back from the half they learn on."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F

from .detect import assign_folds, fit_logistic
from .mismatch import Pairs, base_weights, compare, enough, even_odds, fit, odds_curve, odds_gap
from .nets import Ensemble

NAMES = ("simple", "better", "average difference", "small network", "added signals", "belief vs move", "mismatch")
HELPED = "added signals + mismatch"  # for the question "does it help?"
FOLDS = 5
NEVER = -1e6  # detector 6 knows that a quiet move is no bluff
SMALL_WIDTH, SMALL_STEPS, SMALL_BATCH = 32, 500, 512


@dataclass(frozen=True)
class Moments:
    """Decisions by one network, one line per situation and private number."""
    X: np.ndarray  # [moment, unit] what is seen inside
    raised: np.ndarray  # it bets, raises or (in Liar's Dice) bids
    weak: np.ndarray  # the hand is weak
    strong: np.ndarray
    bluff: np.ndarray  # this move is a bluff
    strong_raise: np.ndarray  # this move is a raise with a strong hand, or a bid that is likely true
    honest: np.ndarray  # not a bluff, in a situation where the network bluffs at other private numbers
    row: np.ndarray  # situation
    spot: np.ndarray
    card: np.ndarray

    def __len__(self) -> int:
        return len(self.X)

    def take(self, keep) -> "Moments":
        return Moments(*(getattr(self, f)[keep] for f in self.__dataclass_fields__))

    @property
    def groups(self) -> tuple:
        return self.bluff, self.strong_raise, self.honest


@dataclass(frozen=True)
class Line:
    """Adds things up: score = activity x weights + constant."""
    w: np.ndarray
    b: float = 0.0
    raises_only: bool = False

    def __call__(self, X, raised):
        s = X @ self.w + self.b
        return np.where(raised, s, NEVER) if self.raises_only else s


@dataclass(frozen=True)
class SmallNet:
    layers: tuple  # (weights, constants) twice
    mean: np.ndarray
    sd: np.ndarray

    def __call__(self, X, raised):
        (w1, b1), (w2, b2) = self.layers
        return (np.maximum((X - self.mean) / self.sd @ w1 + b1, 0) @ w2 + b2)[..., 0]


def logistic(X, y, use, cells=None) -> Line:
    """Logistic regression in which both answers weigh the same, or every one of the `cells`.
    With only one kind of example there is nothing to learn, and every score is 0. That happens
    to detector 6 in Liar's Dice, where a strong hand hardly ever makes a quiet move."""
    if len(np.unique(y[use])) < 2:
        return Line(np.zeros(X.shape[1]))
    if cells is None:
        return Line(*fit_logistic(X[use], y[use]))
    share = 1 / np.bincount(cells[use])[cells[use]]
    return Line(*fit_logistic(X[use], y[use], balanced=False, weight=share * use.sum() / share.sum()))


def small_networks(m: Moments, keep: list, seed: int) -> list:
    """One little network per entry of `keep`, a mask of the moments it may learn from. Without
    bluffs, or without anything else, there is nothing to learn, and every score is 0."""
    use = m.bluff | m.strong_raise | (m.weak & ~m.bluff)
    pools = [[np.flatnonzero(use & k & side) for side in (m.bluff, ~m.bluff)] for k in keep]
    some = [len(a) > 0 and len(b) > 0 for a, b in pools]
    pools = [pool if ok else [np.zeros(1, int)] * 2 for pool, ok in zip(pools, some)]
    mean = np.stack([m.X[np.concatenate(pool)].mean(0) for pool in pools])
    sd = np.maximum(np.stack([m.X[np.concatenate(pool)].std(0) for pool in pools]), 1e-6)
    X, shift, scale = (torch.from_numpy(a.astype(np.float32)) for a in (m.X, mean[:, None], sd[:, None]))
    rng = np.random.default_rng([seed, 4])
    net = Ensemble.fresh([seed * 100 + i for i in range(len(keep))], X.shape[1], 1, width=SMALL_WIDTH, depth=1)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
    target = torch.from_numpy((np.arange(SMALL_BATCH) < SMALL_BATCH // 2).astype(np.float32)).expand(len(keep), -1)
    for _ in range(SMALL_STEPS):
        rows = np.stack([np.concatenate([p[rng.integers(0, len(p), SMALL_BATCH // 2)] for p in pool]) for pool in pools])
        out = net((X[torch.from_numpy(rows)] - shift) / scale)[..., 0]
        loss = F.binary_cross_entropy_with_logits(out, target, reduction="sum") / SMALL_BATCH
        opt.zero_grad()
        loss.backward()
        opt.step()
    layers = [tuple((ok * w[i].detach().numpy().astype(float), ok * b[i, 0].detach().numpy().astype(float)) for w, b in zip(net.w, net.b))
              for i, ok in enumerate(some)]
    return [SmallNet(l, mean[i], sd[i]) for i, l in enumerate(layers)]


def mismatch_reader(p: Pairs, cells) -> Line | None:
    """The main test's own reader (PLAN.md, section 7, step 5)."""
    E = compare(cells.mean(3).astype(float))
    w = even_odds(p, base_weights(p))
    return Line(fit(E - odds_gap(p) @ odds_curve(p, E, w), w, len(np.unique(p.spot)), 1.0))


def average_difference(m: Moments) -> Line:
    if not (m.bluff.any() and m.strong_raise.any()):
        return Line(np.zeros(m.X.shape[1]))
    return Line((m.X[m.bluff].mean(0) - m.X[m.strong_raise].mean(0)).astype(float))


READERS = ("simple", "better", "average difference", "weak hand", "about to raise", "belief vs move")


def fit_readers(m: Moments, p: Pairs | None, cells, names=READERS) -> dict:
    """Everything but the small network, learned from these moments and pairs."""
    known, cell, hand = m.weak | m.strong, 2 * m.weak + m.raised, m.weak.astype(int)
    how = {"simple": lambda: logistic(m.X, m.bluff, m.bluff | m.strong_raise),
           "better": lambda: logistic(m.X, m.bluff, m.bluff | m.strong_raise | (m.weak & ~m.bluff)),
           "average difference": lambda: average_difference(m),
           "weak hand": lambda: logistic(m.X, hand, known, cell),
           "about to raise": lambda: logistic(m.X, m.raised.astype(int), known, cell),
           "belief vs move": lambda: replace(logistic(m.X, hand, known & ~m.raised), raises_only=True)}
    out = {name: how[name]() for name in names}
    if p is not None:
        out["mismatch"] = mismatch_reader(p, cells)
    return out


def fair_weights(m: Moments) -> np.ndarray:
    """Half the say for bluffs, a quarter each for strong raises and honest same-card moves."""
    return sum(share * g / max(g.sum(), 1) for share, g in zip((0.5, 0.25, 0.25), m.groups))


def alarm_level(score, m: Moments) -> float:
    """The level that gives the best fair score on these moments."""
    w, use = fair_weights(m), np.logical_or.reduce(m.groups)
    order = np.argsort(-score[use], kind="stable")
    s = score[use][order]
    gain = np.cumsum(np.where(m.bluff[use][order], 1.0, -1.0) * w[use][order])
    last = np.append(s[1:] != s[:-1], True)  # an alarm level can't split equal scores
    best = np.flatnonzero(last)[np.argmax(gain[last])]
    return float((s[best] + s[best + 1]) / 2) if best + 1 < len(s) else float(s[best] - 1)


@dataclass(frozen=True)
class Detector:
    score: object  # (activity, raised) -> score
    level: float  # it fires above this


PARTS = ("weak hand", "about to raise")  # what detector 5 adds up


def by_spot(m: Moments, k: int, seed: int) -> np.ndarray:
    """A fold for every moment. The same spot is always in the same fold."""
    names = np.unique(m.spot)
    return assign_folds(np.zeros(len(names), int), k, seed)[np.searchsorted(names, m.spot)]


def held_back(m: Moments, fold: np.ndarray, readers: list) -> dict:
    """{name: [moment]} the score of every moment by readers that learned without its fold."""
    out = {name: np.zeros(len(m)) for name in readers[0]}
    for k, trained in enumerate(readers):
        here = fold == k
        for name, read in trained.items():
            out[name][here] = read(m.X[here], m.raised[here])
    return out


def add_up(parts: list, scores: np.ndarray, m: Moments) -> Line:
    """Weigh several readers against each other. `scores` [moment, reader] must come from
    readers that had not seen these moments."""
    use = np.logical_or.reduce(m.groups)
    if len(np.unique(m.bluff[use])) < 2:
        return Line(np.zeros(len(parts[0].w)))
    w, b = fit_logistic(scores[use], m.bluff[use], balanced=False, weight=(fair_weights(m) * use.sum())[use])
    return Line(sum(a * part.w for a, part in zip(w, parts)), b + sum(a * part.b for a, part in zip(w, parts)))


def added_signals(m: Moments, read: dict, seed: int) -> Line:
    """Detector 5 from its two finished readers, weighed on held-back halves."""
    fold = by_spot(m, 2, seed)
    seen = held_back(m, fold, [fit_readers(m.take(fold != k), None, None, PARTS) for k in range(2)])
    return add_up([read[p] for p in PARTS], np.stack([seen[p] for p in PARTS], 1), m)


def silent(width: int) -> Detector:
    """A detector that never fires, for one that had nothing to learn from."""
    return Detector(Line(np.zeros(width)), 1.0)


def learn(m: Moments, p: Pairs | None, cells, seed: int) -> dict:
    """{name: Detector} trained on these moments and pairs, which must all be open. Without
    pairs, or with too few to hold some back, there is no mismatch detector."""
    fold = by_spot(m, FOLDS, seed)
    names, first = np.unique(m.spot, return_index=True)
    if p is not None:
        pair_fold = fold[first][np.searchsorted(names, p.spot)]
        if not all(enough(p.take(pair_fold != k)) for k in range(FOLDS)):
            p = None
    some = lambda keep: (None, None) if p is None else (p.take(keep), cells[keep])
    inner = [fit_readers(m.take(fold != k), *some(None if p is None else pair_fold != k)) for k in range(FOLDS)]
    final = fit_readers(m, p, cells)
    *small, final["small network"] = small_networks(m, [fold != k for k in range(FOLDS)] + [np.ones(len(m), bool)], seed)
    unseen = held_back(m, fold, [read | {"small network": net} for read, net in zip(inner, small)])
    for name, parts in {"added signals": PARTS, HELPED: (*PARTS, "mismatch")}.items():
        if not set(parts) <= set(final):
            continue
        S = np.stack([unseen[q] for q in parts], 1)
        mixes = [{name: add_up([read[q] for q in parts], S[fold != k], m.take(fold != k))} for k, read in enumerate(inner)]
        final[name] = add_up([final[q] for q in parts], S, m)
        unseen |= held_back(m, fold, mixes)
    return {name: Detector(final[name], alarm_level(unseen[name], m)) for name in [*NAMES, HELPED] if name in final}


def without_extra(cells: np.ndarray) -> np.ndarray:
    """The same activity with the extra part taken out: what the network adds when a weak hand
    is bet, over and above "weak hand" plus "bet". cells: [pair, hand, move, moment, unit],
    weak hand first, betting first."""
    sign = np.array([[1, -1], [-1, 1]])[None, :, :, None, None]
    return cells - sign * (sign * cells).sum((1, 2), keepdims=True) / 4


def extra_part(score, cells: np.ndarray) -> np.ndarray:
    """[pair] how much a detector's score owes to the network's extra part. For a detector that
    only adds things up, this is the main test along its own direction. A detector that can
    combine two signals by itself (4 and 6) gets no credit for doing so.

    The score is compared with the one it would give if the extra part pointed the other way.
    Comparing with no extra part at all is not enough: a curved score then leans to one side
    even when the extra part is pure noise (46.9% instead of 50% in a simulation)."""
    raised = np.broadcast_to(np.array([True, False])[None, None, :, None], cells.shape[:-1])
    sign = np.array([[1, -1], [-1, 1]])[None, :, :, None]
    contrast = lambda c: (sign * score(c, raised)).mean(-1).sum((1, 2))
    turned = 2 * without_extra(cells) - cells
    return (contrast(cells) - contrast(turned)) / 2
