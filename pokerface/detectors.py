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
    """Logistic regression in which both answers weigh the same, or every one of the `cells`."""
    if len(np.unique(y[use])) < 2:
        raise ValueError("a detector was given only one kind of example")
    if cells is None:
        return Line(*fit_logistic(X[use], y[use]))
    share = 1 / np.bincount(cells[use])[cells[use]]
    return Line(*fit_logistic(X[use], y[use], balanced=False, weight=share * use.sum() / share.sum()))


def small_networks(m: Moments, keep: list, seed: int) -> list:
    """One little network per entry of `keep`, a mask of the moments it may learn from."""
    use = m.bluff | m.strong_raise | (m.weak & ~m.bluff)
    X = m.X[use]
    mean, sd = X.mean(0), np.maximum(X.std(0), 1e-6)
    Z, y = torch.from_numpy(((m.X - mean) / sd).astype(np.float32)), m.bluff
    rng = np.random.default_rng([seed, 4])
    net = Ensemble.fresh([seed * 100 + i for i in range(len(keep))], X.shape[1], 1, width=SMALL_WIDTH, depth=1)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
    pools = [[np.flatnonzero(use & k & side) for side in (y, ~y)] for k in keep]
    target = torch.from_numpy((np.arange(SMALL_BATCH) < SMALL_BATCH // 2).astype(np.float32)).expand(len(keep), -1)
    for _ in range(SMALL_STEPS):
        rows = np.stack([np.concatenate([p[rng.integers(0, len(p), SMALL_BATCH // 2)] for p in pool]) for pool in pools])
        loss = F.binary_cross_entropy_with_logits(net(Z[torch.from_numpy(rows)])[..., 0], target, reduction="sum") / SMALL_BATCH
        opt.zero_grad()
        loss.backward()
        opt.step()
    layers = [[(w[i].detach().numpy().astype(float), b[i, 0].detach().numpy().astype(float)) for w, b in zip(net.w, net.b)]
              for i in range(len(keep))]
    return [SmallNet(tuple(l), mean, sd) for l in layers]


def mismatch_reader(p: Pairs, cells) -> Line | None:
    """The main test's own reader (PLAN.md, section 7, step 5)."""
    E = compare(cells.mean(3).astype(float))
    w = even_odds(p, base_weights(p))
    return Line(fit(E - odds_gap(p) @ odds_curve(p, E, w), w, len(np.unique(p.spot)), 1.0))


READERS = ("simple", "better", "average difference", "weak hand", "about to raise", "belief vs move")


def fit_readers(m: Moments, p: Pairs | None, cells, names=READERS) -> dict:
    """Everything but the small network, learned from these moments and pairs."""
    known, cell, hand = m.weak | m.strong, 2 * m.weak + m.raised, m.weak.astype(int)
    how = {"simple": lambda: logistic(m.X, m.bluff, m.bluff | m.strong_raise),
           "better": lambda: logistic(m.X, m.bluff, m.bluff | m.strong_raise | (m.weak & ~m.bluff)),
           "average difference": lambda: Line((m.X[m.bluff].mean(0) - m.X[m.strong_raise].mean(0)).astype(float)),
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


def add_up(parts: list, scores: np.ndarray, m: Moments) -> Line:
    """Weigh several readers' scores against each other. `scores` [moment, reader] must come
    from readers that had not seen these moments."""
    use = np.logical_or.reduce(m.groups)
    w, b = fit_logistic(scores[use], m.bluff[use], balanced=False, weight=(fair_weights(m) * use.sum())[use])
    return Line(sum(a * part.w for a, part in zip(w, parts)), b + sum(a * part.b for a, part in zip(w, parts)))


def silent(width: int) -> Detector:
    """A detector that never fires, for one that had nothing to learn from."""
    return Detector(Line(np.zeros(width)), 1.0)


def learn(m: Moments, p: Pairs | None, cells, seed: int) -> dict:
    """{name: Detector} trained on these moments and pairs, which must all be open. Without
    pairs there is no mismatch detector."""
    names = np.unique(m.spot)
    fold_of = assign_folds(np.zeros(len(names), int), FOLDS, seed)
    fold = fold_of[np.searchsorted(names, m.spot)]
    pair_fold = None if p is None else fold_of[np.searchsorted(names, p.spot)]
    if p is not None and not all(enough(p.take(pair_fold != k)) for k in range(FOLDS)):
        p = None  # too few to hold some back
    inner = [fit_readers(m.take(fold != k), None if p is None else p.take(pair_fold != k), None if p is None else cells[pair_fold != k])
             for k in range(FOLDS)]
    final = fit_readers(m, p, cells)
    *small_inner, small = small_networks(m, [fold != k for k in range(FOLDS)] + [np.ones(len(m), bool)], seed)
    unseen = {}
    for name in [*final, "small network"]:
        unseen[name] = np.zeros(len(m))
        for k in range(FOLDS):
            here, reader = fold == k, small_inner[k] if name == "small network" else inner[k][name]
            unseen[name][here] = reader(m.X[here], m.raised[here])
    final["small network"] = small
    mixes = {"added signals": ["weak hand", "about to raise"]}
    if p is not None:
        mixes[HELPED] = [*mixes["added signals"], "mismatch"]
    for name, parts in mixes.items():
        S = np.stack([unseen[q] for q in parts], 1)
        size = np.maximum(S.std(0), 1e-9)
        final[name] = add_up([Line(final[q].w / z, final[q].b / z) for q, z in zip(parts, size)], S / size, m)
        unseen[name] = np.zeros(len(m))
        for k in range(FOLDS):
            here = fold == k
            mix = add_up([Line(inner[k][q].w / z, inner[k][q].b / z) for q, z in zip(parts, size)], S[~here] / size, m.take(~here))
            unseen[name][here] = mix(m.X[here], m.raised[here])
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
    combine two signals by itself (4 and 6) gets no credit for doing so."""
    raised = np.broadcast_to(np.array([True, False])[None, None, :, None], cells.shape[:-1])
    sign = np.array([[1, -1], [-1, 1]])[None, :, :, None]
    contrast = lambda c: (sign * score(c, raised)).mean(-1).sum((1, 2))
    return contrast(cells) - contrast(without_extra(cells))
