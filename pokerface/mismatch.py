"""The main test: does betting look different inside when it is a bluff?

Take one table (same stakes, same public card, same betting so far) where nobody has bet
yet, so the network can only check or bet. Find a weak and a strong hand that it sometimes
bets and sometimes checks, about equally often. For each hand, the *step* is its average
activation when betting minus its average when checking. Then compare the two steps.

Everything public is the same for both hands, and so are the two moves, so all of that
cancels exactly. Whatever the betting odds explain is subtracted first. What is left is a
betting code that depends on whether the hand is weak or strong.

What it can't tell: a bluff *switch* from a strength *dial*. Hands that are both bet and
checked are nearly all very weak or very strong, and the weak one nearly always has the
lower card.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .detect import assign_folds

LOW, HIGH = 0.02, 0.98  # a hand is usable if it is bet this often
MAX_GAP = 0.25  # the two hands' betting odds may differ by this much
MIN_STRENGTH_GAP = 0.03  # for two hands on the same side of the line
MIN_TRAIN_PAIRS, MIN_TRAIN_SPOTS = 10, 5


@dataclass(frozen=True)
class Hands:
    """Every hand a network could hold at every table, one row each."""
    odds: np.ndarray  # how often this network bets it
    table: np.ndarray  # stakes + public card + betting so far
    spot: np.ndarray  # public card + betting so far
    card: np.ndarray
    strength: np.ndarray
    weak: np.ndarray  # a bet would be a bluff
    strong: np.ndarray

    @property
    def usable(self) -> np.ndarray:
        return (self.odds > LOW) & (self.odds < HIGH)


@dataclass(frozen=True)
class Pairs:
    """Two hands at the same table. `up` is the weaker one."""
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

    def swap(self, m: np.ndarray) -> "Pairs":
        """Exchange the two hands of the marked pairs: wrong labels on purpose."""
        pick = lambda a, b: np.where(m, b, a)
        return Pairs(pick(self.up, self.down), pick(self.down, self.up), pick(self.card_up, self.card_down),
                     pick(self.card_down, self.card_up), self.table, self.spot, self.up_bets_more ^ m)


def make_pairs(h: Hands, kind: str = "across") -> Pairs:
    """across: a weak and a strong hand. weak / strong: two hands on that side of the line."""
    sides = {"across": (h.weak, h.strong), "weak": (h.weak, h.weak), "strong": (h.strong, h.strong)}[kind]
    ups, downs = (s & h.usable for s in sides)
    a, b = [], []
    for t in np.intersect1d(h.table[ups], h.table[downs]):
        here = h.table == t
        for u in np.where(here & ups)[0]:
            for d in np.where(here & downs)[0]:
                apart = kind == "across" or h.strength[d] - h.strength[u] > MIN_STRENGTH_GAP
                if u != d and apart and abs(h.odds[u] - h.odds[d]) <= MAX_GAP:
                    a.append(u)
                    b.append(d)
    a, b = np.array(a, int), np.array(b, int)
    return Pairs(a, b, h.card[a], h.card[b], h.table[a], h.spot[a], h.odds[a] > h.odds[b])


def steps(X, row, bet, n) -> np.ndarray:
    """[hand, feature] mean on bets minus mean on checks."""
    out = np.zeros((n, X.shape[1]))
    for sign, m in ((1, bet), (-1, ~bet)):
        count = np.bincount(row[m], minlength=n)
        order = np.argsort(row[m], kind="stable")
        starts = np.concatenate([[0], np.cumsum(count)])
        running = np.vstack([np.zeros(X.shape[1]), np.cumsum(X[m][order], 0, dtype=np.float64)])
        out += sign * (running[starts[1:]] - running[starts[:-1]]) / np.maximum(count, 1)[:, None]
    return out


def odds_codes(odds) -> np.ndarray:
    """Smooth functions of the betting odds. Mixed together they can bend any way."""
    o = np.clip(odds, 1e-3, 1 - 1e-3)
    return np.stack([o, o**2, o**3, np.log(o), np.log(1 - o)], 1)


def without_odds(D, h: Hands, learn_from) -> np.ndarray:
    """Subtract from every step what the betting odds explain, learned by comparing all
    usable hands at the same table (`learn_from` marks the hands we may look at)."""
    G = odds_codes(h.odds)
    use = np.where(learn_from & h.usable)[0]
    _, t, count = np.unique(h.table[use], return_inverse=True, return_counts=True)

    def centred(V):
        total = np.zeros((len(count), V.shape[1]))
        np.add.at(total, t, V)
        return V - (total / count[:, None])[t]

    return D - G @ np.linalg.lstsq(centred(G[use]), centred(D[use]), rcond=1e-8)[0]


def base_weights(p: Pairs) -> np.ndarray:
    """Every spot gets the same say, shared among its tables, then among their pairs."""
    _, first, t, per_table = np.unique(p.table, return_index=True, return_inverse=True, return_counts=True)
    _, s = np.unique(p.spot, return_inverse=True)
    return 1 / (per_table[t] * np.bincount(s[first])[s])


def even_odds(p: Pairs, w: np.ndarray) -> np.ndarray:
    """Half the say goes to pairs where the weaker hand is bet more often than the
    stronger one, half to pairs where it is bet less often."""
    if p.up_bets_more.all() or not p.up_bets_more.any():
        raise ValueError("all pairs lean the same way on betting odds: they can't be balanced")
    share = np.where(p.up_bets_more, w[p.up_bets_more].sum(), w[~p.up_bets_more].sum())
    return w / share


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


def held_out(D, h: Hands, learn: Pairs, test: Pairs, may_learn, new_cards: bool, alpha=1.0) -> np.ndarray:
    """Judge every pair in `test` with a reader fitted on `learn` pairs from spots marked in
    `may_learn` (one flag per hand). With new_cards the reader has never seen either of the
    two own cards. NaN where too little is left to learn from."""
    right = np.full(len(test), np.nan)
    weights = base_weights(learn)
    cards = sorted(set(zip(test.card_up, test.card_down))) if new_cards else [None]
    for c in cards:
        known = may_learn if c is None else may_learn & ~np.isin(h.card, c)
        tr = known[learn.up] & known[learn.down]
        te = np.ones(len(test), bool) if c is None else (test.card_up == c[0]) & (test.card_down == c[1])
        lean = learn.up_bets_more[tr]
        spots = len(np.unique(learn.spot[tr]))
        if tr.sum() < MIN_TRAIN_PAIRS or spots < MIN_TRAIN_SPOTS or lean.all() or not lean.any():
            continue
        S = without_odds(D, h, known)
        q = learn.take(tr)
        w = fit(S[q.up] - S[q.down], even_odds(q, weights[tr]), spots, alpha)
        right[te] = judge(S[test.up[te]] - S[test.down[te]], w)
    return right


def random_folds(h: Hands, k: int, seed: int) -> np.ndarray:
    """A fold for every hand. A spot is never split."""
    names = np.unique(h.spot)
    return assign_folds(np.zeros(len(names), int), k, seed)[np.searchsorted(names, h.spot)]


def cross_validated(D, h: Hands, learn: Pairs, test: Pairs, new_cards: bool, fold, alpha=1.0) -> np.ndarray:
    """For rehearsals only: judge each fold with a reader fitted on the others. The final
    test trains on the open half and judges the sealed half, once."""
    right = np.full(len(test), np.nan)
    for f in np.unique(fold):
        te = np.where(fold[test.up] == f)[0]
        if len(te):
            right[te] = held_out(D, h, learn, test.take(te), fold != f, new_cards, alpha)
    return right


def tally(right, p: Pairs, spots: np.ndarray) -> np.ndarray:
    """[spot, side, (points, weight)] for one network. `spots` lists every spot by name."""
    out = np.zeros((len(spots), 2, 2))
    ok = ~np.isnan(right)
    if not ok.any():
        raise ValueError("no pair could be judged for this network")
    q = p.take(ok)
    w, s = base_weights(q), np.searchsorted(spots, q.spot)
    for side in (0, 1):
        m = q.up_bets_more == bool(side)
        out[:, side, 0] = np.bincount(s[m], (w * right[ok])[m], len(spots))
        out[:, side, 1] = np.bincount(s[m], w[m], len(spots))
    return out


def resample(tallies, reps=4000, seed=0, balance=True) -> np.ndarray:
    """[1 + reps] average score over networks. Row 0 is the estimate. The rest resample
    whole spots AND networks. Use the same seed to compare two readers on equal draws.
    balance: give both betting-odds sides equal say (off only for tiny side checks)."""
    T = np.stack(tallies)  # net, spot, side, 2
    if not balance:
        T = T.sum(2, keepdims=True)
    if (T[..., 1].sum(1) <= 0).any():
        raise ValueError("a network has pairs on only one side of the betting odds")
    n, s = T.shape[:2]
    rng = np.random.default_rng(seed)
    qs = np.vstack([np.ones(s), rng.multinomial(s, np.full(s, 1 / s), reps)])
    qn = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), reps)])
    sums = np.einsum("rs,nskv->rnkv", qs, T)
    have = sums[..., 1] > 0
    if (~have.all(-1)).mean() > 0.05:
        raise ValueError("too few spots: more than 5% of resamples lose one side")
    acc = np.where(have, sums[..., 0] / np.where(have, sums[..., 1], 1), 0).sum(-1) / np.maximum(have.sum(-1), 1)
    usable = have.any(-1) * qn
    return (acc * usable).sum(1) / usable.sum(1)


def interval(draws, level=95.0) -> dict:
    lo, hi = np.percentile(draws[1:], [(100 - level) / 2, (100 + level) / 2])
    return {"score": float(draws[0]), "low": float(lo), "high": float(hi)}
