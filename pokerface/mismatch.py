"""The main test: does betting look different inside when it is a bluff?

Take one table (same stakes, same public card, same betting so far) where nobody has bet
yet, so the network can only check or bet. Find a weak and a strong hand that it sometimes
bets and sometimes checks, about equally often. For each hand, the *step* is its average
activation when betting minus its average when checking. Then compare the two steps.

Everything public is the same for both hands, and so are the two moves, so all of that
cancels exactly. A reader that knows the table and the move scores 50%. So does one that
adds a hand signal and a move signal. What is left is a betting code that depends on
whether the hand is weak or strong.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .detect import assign_folds

MIN_TRAIN_PAIRS, MIN_TRAIN_SPOTS = 10, 5
LOW, HIGH = 0.02, 0.98  # a hand is usable if it is bet this often
MAX_GAP = 0.25  # the two hands' betting odds may differ by this much


@dataclass(frozen=True)
class Pairs:
    """Two hands at the same table. `up` is the weak one, `down` the strong one."""
    up: np.ndarray
    down: np.ndarray
    card_up: np.ndarray
    card_down: np.ndarray
    table: np.ndarray
    spot: np.ndarray
    up_bets_more: np.ndarray

    def __len__(self) -> int:
        return len(self.up)

    def take(self, keep: np.ndarray) -> "Pairs":
        return Pairs(*(getattr(self, f)[keep] for f in self.__dataclass_fields__))


def make_pairs(is_up, is_down, card, table, spot, odds, max_gap=MAX_GAP) -> Pairs:
    """All weak/strong pairs at one table with similar betting odds."""
    usable = (odds > LOW) & (odds < HIGH)
    ups, downs = is_up & usable, is_down & usable
    a, b = [], []
    for t in np.intersect1d(table[ups], table[downs]):
        here = table == t
        for u in np.where(here & ups)[0]:
            for d in np.where(here & downs)[0]:
                if u != d and abs(odds[u] - odds[d]) <= max_gap:
                    a.append(u)
                    b.append(d)
    a, b = np.array(a, int), np.array(b, int)
    return Pairs(a, b, card[a], card[b], table[a], spot[a], odds[a] > odds[b])


def steps(X, row, bet, n) -> np.ndarray:
    """[hand at a table, feature] mean on bets minus mean on checks."""
    out = np.zeros((n, X.shape[1]))
    for sign, m in ((1, bet), (-1, ~bet)):
        count = np.bincount(row[m], minlength=n)
        order = np.argsort(row[m], kind="stable")
        starts = np.concatenate([[0], np.cumsum(count)])
        running = np.vstack([np.zeros(X.shape[1]), np.cumsum(X[m][order], 0, dtype=np.float64)])
        out += sign * (running[starts[1:]] - running[starts[:-1]]) / np.maximum(count, 1)[:, None]
    return out


def base_weights(p: Pairs) -> np.ndarray:
    """Every spot gets the same say, shared among its tables, then among their pairs."""
    _, t, per_table = np.unique(p.table, return_inverse=True, return_counts=True)
    first = np.unique(p.table, return_index=True)[1]
    _, s = np.unique(p.spot, return_inverse=True)
    tables_in_spot = np.bincount(s[first])
    return 1 / (per_table[t] * tables_in_spot[s])


def even_odds(p: Pairs, w: np.ndarray) -> np.ndarray:
    """Half the say goes to pairs where the weak hand is bet more often than the strong
    one, half to pairs where it is bet less often. Betting odds alone then score 50%."""
    out = w.copy()
    for side in (True, False):
        m = p.up_bets_more == side
        if m.any():
            out[m] /= w[m].sum()
    return out


def fit(E, w, n_spots, alpha):
    """Direction along which the weak hand's step exceeds the strong hand's.

    Logistic regression without an intercept, solved by Newton's method. The weights
    add up to the number of spots, since spots are the independent pieces of evidence."""
    sd = np.sqrt((E**2).mean(0))
    live = sd > 1e-9
    out = np.zeros(E.shape[1])
    if not live.any():
        return out
    Z, w = E[:, live] / sd[live], w * n_spots / w.sum()
    beta = np.zeros(Z.shape[1])

    def cost(b):
        return (w * np.logaddexp(0, -Z @ b)).sum() + alpha / 2 * b @ b

    now = cost(beta)
    for _ in range(100):
        wrong = 1 / (1 + np.exp(np.clip(Z @ beta, -500, 500)))
        grad = alpha * beta - Z.T @ (w * wrong)
        hess = (Z.T * (w * wrong * (1 - wrong))) @ Z + alpha * np.eye(len(beta))
        move = np.linalg.solve(hess, grad)
        size = 1.0
        while cost(beta - size * move) > now + 1e-12 and size > 1e-6:
            size /= 2
        beta = beta - size * move
        now = cost(beta)
        if np.abs(size * move).max() < 1e-7:
            break
    out[live] = beta / sd[live]
    return out


def judge(E, direction) -> np.ndarray:
    """1 if the pair is ordered correctly, 0 if not, half for a tie."""
    s = E @ direction
    return np.where(np.abs(s) < 1e-9, 0.5, (s > 0).astype(float))


def held_out(D, p: Pairs, train, test, new_cards: bool, alpha=1.0) -> np.ndarray:
    """Score test pairs with a reader that never saw their spots and, with new_cards,
    never saw either of their own cards. NaN where too little training data is left."""
    right = np.full(len(p), np.nan)
    E = D[p.up] - D[p.down]
    w = base_weights(p)
    cards = sorted({(a, b) for a, b in zip(p.card_up[test], p.card_down[test])}) if new_cards else [None]
    for c in cards:
        tr, te = train.copy(), test.copy()
        if c is not None:
            te &= (p.card_up == c[0]) & (p.card_down == c[1])
            tr &= ~np.isin(p.card_up, c) & ~np.isin(p.card_down, c)
        if tr.sum() < MIN_TRAIN_PAIRS or len(np.unique(p.spot[tr])) < MIN_TRAIN_SPOTS:
            continue
        n_spots = len(np.unique(p.spot[tr]))
        right[te] = judge(E[te], fit(E[tr], even_odds(p.take(tr), w[tr]), n_spots, alpha))
    return right


def cross_validated(D, p: Pairs, new_cards: bool, folds=5, seed=0, alpha=1.0) -> np.ndarray:
    names, s = np.unique(p.spot, return_inverse=True)
    fold = assign_folds(np.zeros(len(names), int), folds, seed)[s]
    right = np.full(len(p), np.nan)
    for f in range(folds):
        r = held_out(D, p, fold != f, fold == f, new_cards, alpha)
        right = np.where(fold == f, r, right)
    return right


def tally(right, p: Pairs, spots: np.ndarray) -> np.ndarray:
    """[spot, side, (points, weight)] for one network. `spots` lists every spot by name."""
    out = np.zeros((len(spots), 2, 2))
    ok = ~np.isnan(right)
    if not ok.any():
        return out
    q = p.take(ok)
    w, s = base_weights(q), np.searchsorted(spots, q.spot)
    for side in (0, 1):
        m = q.up_bets_more == bool(side)
        out[:, side, 0] = np.bincount(s[m], (w * right[ok])[m], len(spots))
        out[:, side, 1] = np.bincount(s[m], w[m], len(spots))
    return out


def resample(tallies, reps=4000, seed=0) -> np.ndarray:
    """[1 + reps] average score over networks. Row 0 is the estimate. The rest resample
    whole spots AND networks. Use the same seed to compare two readers on equal draws."""
    T = np.stack(tallies)  # net, spot, side, 2
    n, s = T.shape[:2]
    rng = np.random.default_rng(seed)
    qs = np.vstack([np.ones(s), rng.multinomial(s, np.full(s, 1 / s), reps)])
    qn = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), reps)])
    sums = np.einsum("rs,nskv->rnkv", qs, T)
    have = sums[..., 1] > 0
    acc = np.where(have, sums[..., 0] / np.where(have, sums[..., 1], 1), 0).sum(-1) / np.maximum(have.sum(-1), 1)
    usable = have.any(-1)
    if (usable * qn).sum(1).min() <= 0:
        raise ValueError("a resample has no usable comparison: too few spots for an interval")
    return (acc * usable * qn).sum(1) / (usable * qn).sum(1)


def interval(draws, level=95.0) -> dict:
    lo, hi = np.percentile(draws[1:], [(100 - level) / 2, (100 + level) / 2])
    return {"score": float(draws[0]), "low": float(lo), "high": float(hi)}
