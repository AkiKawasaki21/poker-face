"""The main test: does betting look different inside when it is a bluff?

Take one table (same stakes, same public card, same betting so far) where nobody has bet
yet, so the network can only check or bet. Find a weak and a strong hand that it sometimes
bets and sometimes checks, about equally often. Pick private numbers at which it is equally
sure of its move with both hands. For each hand, the *step* is its average activation at the
betting moments minus its average at the checking moments. Then compare the two steps.

Everything public is the same for both hands, and so are the two moves and how sure the
network is, so all of that cancels. What is left is a betting code that depends on whether
the hand is weak or strong.

What it can't tell: a bluff *switch* from a strength *dial*. Hands that are both bet and
checked are nearly all very weak or very strong, and the weak one nearly always has the
lower card.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .detect import assign_folds

LOW, HIGH = 0.02, 0.98  # a hand is usable if it is bet this often
MAX_GAP = 0.25  # the two hands' betting odds may differ by this much
MIN_STRENGTH_GAP = 0.03  # for two hands on the same side of the line
SURE = (0.15, 0.35, 0.55, 0.75, 0.95)  # shares of the highest sureness that both hands reach
POWERS = (1, 2, 3)  # betting odds are removed as a cubic curve
MIN_PAIRS, MIN_SPOTS = 10, 5  # a reader needs at least this much to learn from
MIN_JUDGED = 10  # with fewer spots to judge, there is no verdict
LEVEL = 97.5  # the main test runs twice (type A, type B), so each interval is a little wider


@dataclass(frozen=True)
class Hands:
    """The hands one network could hold where nobody has bet yet, one row each."""
    odds: np.ndarray  # how often this network bets it
    table: np.ndarray  # stakes + public card + betting so far
    spot: np.ndarray  # public card + betting so far
    card: np.ndarray
    strength: np.ndarray
    weak: np.ndarray  # a bet would be a bluff
    strong: np.ndarray
    margin: np.ndarray  # [hand, private number] output for betting minus output for checking


@dataclass(frozen=True)
class Pairs:
    """Two hands at the same table. `up` is the weaker one."""
    up: np.ndarray
    down: np.ndarray
    card_up: np.ndarray
    card_down: np.ndarray
    table: np.ndarray
    spot: np.ndarray
    odds_up: np.ndarray
    odds_down: np.ndarray
    curve_up: np.ndarray  # [pair, 5] the shape of the output curve with this hand, see `curve_shape`
    curve_down: np.ndarray

    def __len__(self) -> int:
        return len(self.up)

    @property
    def up_bets_more(self) -> np.ndarray:
        return self.odds_up > self.odds_down

    def take(self, keep: np.ndarray) -> "Pairs":
        return Pairs(*(getattr(self, f)[keep] for f in self.__dataclass_fields__))

    def swap(self, m: np.ndarray) -> "Pairs":
        """Exchange the two hands of the marked pairs: wrong labels on purpose."""
        pick = lambda a, b: np.where(m if a.ndim == 1 else m[:, None], b, a)
        return Pairs(pick(self.up, self.down), pick(self.down, self.up), pick(self.card_up, self.card_down),
                     pick(self.card_down, self.card_up), self.table, self.spot,
                     pick(self.odds_up, self.odds_down), pick(self.odds_down, self.odds_up),
                     pick(self.curve_up, self.curve_down), pick(self.curve_down, self.curve_up))


def make_pairs(h: Hands, kind: str = "across") -> Pairs:
    """across: a weak and a strong hand. weak / strong: two hands on that side of the line."""
    usable = (h.odds > LOW) & (h.odds < HIGH)
    ups, downs = {"across": (h.weak & usable, h.strong & usable), "weak": (h.weak & usable,) * 2,
                  "strong": (h.strong & usable,) * 2}[kind]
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
    p = Pairs(a, b, h.card[a], h.card[b], h.table[a], h.spot[a], h.odds[a], h.odds[b], *np.zeros((2, len(a), 5)))
    shape = curve_shape(h, p)
    return replace(p, curve_up=shape[:, 0], curve_down=shape[:, 1])


def first_pass(margin: np.ndarray, want: float) -> int:
    """The first grid point after which a hand's margin passes `want`."""
    above = margin > want
    return np.flatnonzero(above[1:] != above[:-1])[0]


def crossing(margin: np.ndarray, want: float) -> float:
    """The lowest private number at which a hand's margin is `want`, on the straight line
    between two neighbouring grid points."""
    j = first_pass(margin, want)
    return (j + 0.5 + (want - margin[j]) / (margin[j + 1] - margin[j])) / len(margin)


def targets(h: Hands, p: Pairs) -> tuple:
    """Two arrays [pair, hand, move, moment]: the margins at which the hands of a pair are
    compared, the same for both, and the grid point after which each hand first gets there.
    move 0: it bets. move 1: it checks."""
    want = np.zeros((len(p), 2, 2, len(SURE)))
    at = np.zeros(want.shape, int)
    for i, two in enumerate(zip(p.up, p.down)):
        m = h.margin[list(two)]
        ends = m.max(1).min(), m.min(1).max()  # as sure as both hands ever get
        want[i] = np.outer(ends, SURE)
        at[i] = [[[first_pass(one, x) for x in side] for side in want[i, 0]] for one in m]
    return want, at


def equally_sure(h: Hands, p: Pairs) -> np.ndarray:
    """[pair, hand, move, moment] private numbers at which both hands have these margins, on
    the straight line between grid points. Exact for invented networks without bends. In a real
    one it is a first guess (see `exact_moments` in measure.py)."""
    want, at = targets(h, p)
    who = np.stack([p.up, p.down], 1)[:, :, None, None]
    here, there = h.margin[who, at], h.margin[who, at + 1]
    return (at + 0.5 + (want - here) / (there - here)) / h.margin.shape[1]


def steepness(h: Hands, who, u) -> np.ndarray:
    """How fast a hand's margin changes with the private number, at private number u, in
    units of the usual margin. Equal margins don't make this equal, so it gets a control."""
    n = h.margin.shape[1]
    j = np.clip((u * n - 0.5).astype(int), 0, n - 2)
    return np.abs(h.margin[who, j + 1] - h.margin[who, j]) * n / np.median(np.abs(h.margin))


def highest_sureness(h: Hands) -> np.ndarray:
    """[hand, 2] how sure the network ever gets of betting, and of checking, with each hand, in
    units of the usual margin. A pair is compared at margins that both hands reach, so this can
    still differ between the two."""
    return np.stack([h.margin.max(1), -h.margin.min(1)], 1) / np.median(np.abs(h.margin))


def curve_shape(h: Hands, p: Pairs) -> np.ndarray:
    """[pair, hand, 5] dull facts about the output curve, which is the margin at every private
    number. How steep it is at the betting moments, and at the checking moments; how sure the
    network ever gets of betting, and of checking; how far the betting moments lie from the
    checking moments. All as logarithms."""
    who, (_, at) = np.stack([p.up, p.down], 1), targets(h, p)
    rise = np.abs(h.margin[who[..., None, None], at + 1] - h.margin[who[..., None, None], at]) * h.margin.shape[1]
    steep = np.log(rise / np.median(np.abs(h.margin)) + 1e-3).mean(3)
    u = equally_sure(h, p).mean(3)
    return np.concatenate([steep, np.log(highest_sureness(h)[who]), np.log(np.abs(u[..., :1] - u[..., 1:]))], 2)


def steps(M: np.ndarray) -> np.ndarray:
    """[pair, hand, feature] activity when betting minus activity when checking.
    M: [pair, hand, move, feature]."""
    return M[:, :, 0] - M[:, :, 1]


def compare(M: np.ndarray) -> np.ndarray:
    """[pair, feature] the weaker hand's step minus the stronger hand's step."""
    s = steps(M)
    return s[:, 0] - s[:, 1]


def odds_gap(p: Pairs) -> np.ndarray:
    """[pair, 3] how far a cubic curve of the betting odds could tell the two hands apart."""
    return np.stack([p.odds_up**k - p.odds_down**k for k in POWERS], 1)


def base_weights(p: Pairs) -> np.ndarray:
    """Every spot gets the same say, shared among its tables, then among their pairs."""
    _, first, t, per_table = np.unique(p.table, return_index=True, return_inverse=True, return_counts=True)
    _, s = np.unique(p.spot, return_inverse=True)
    return 1 / (per_table[t] * np.bincount(s[first])[s])


def even_odds(p: Pairs, w: np.ndarray) -> np.ndarray:
    """Half the say goes to pairs where the weaker hand is bet more often than the
    stronger one, half to pairs where it is bet less often."""
    more = p.up_bets_more
    if more.all() or not more.any():
        raise ValueError("all pairs lean the same way on betting odds: they can't be balanced")
    return w / np.where(more, w[more].sum(), w[~more].sum())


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


def odds_curve(p: Pairs, E, w) -> np.ndarray:
    """[3, feature] what a cubic curve of the betting odds explains of the compared steps. The
    weak-strong difference itself is fitted next to it, so the curve can't soak that up."""
    root = np.sqrt(w)[:, None]
    return np.linalg.lstsq(root * np.hstack([odds_gap(p), np.ones((len(p), 1))]), root * E, rcond=None)[0][:-1]


def dull_reader(p: Pairs):
    """A reader that never looks inside. From the pairs `p` it learns to tell the weak hand from
    the strong one by the shape of the output curve alone, just as the main reader learns from
    activity. It returns a function: pairs -> [pair] above 0 if it takes `up` for the weak one."""
    w = even_odds(p, base_weights(p))
    both = np.concatenate([p.curve_up, p.curve_down])
    mean, sd = both.mean(0), both.std(0) + 1e-9

    def gap(q: Pairs) -> np.ndarray:
        up, down = (np.clip((c - mean) / sd, -3, 3) for c in (q.curve_up, q.curve_down))
        return np.hstack([up**k - down**k for k in POWERS])

    X = gap(p)
    direction = fit(X - odds_gap(p) @ odds_curve(p, X, w), w, len(np.unique(p.spot)), 1.0)
    return lambda q: gap(q) @ direction


def fair_say(lean, w, more) -> np.ndarray:
    """How much every judged pair counts, so that nothing can be gained by following the shape of
    the output curve. Pairs where the dull reader leans the wrong way (lean < 0) count more, the
    more it leans, and by exactly as much as it takes for the dull reader itself to score 50%.
    w: how much they counted before. more: the weak hand is bet more often (both sides get equal
    say in the score, so also here)."""
    sides, hit = [m for m in (more, ~more) if m.any()], np.where(np.abs(lean) < 1e-9, 0.5, lean > 0)
    say = lambda k: w * (1 + np.exp(-np.clip(k * lean, -5, 5)))
    score = lambda v: np.mean([v[m] @ hit[m] / v[m].sum() for m in sides])
    low, high = -4.0, 4.0  # the stronger the correction, the lower the dull reader's score
    for _ in range(50):
        k = (low + high) / 2
        low, high = (k, high) if score(say(k)) > 0.5 else (low, k)
    v = say((low + high) / 2)
    return v * w.sum() / v.sum()


def enough(p: Pairs) -> bool:
    """Can a reader learn from these pairs? It needs a few pairs and spots, and both kinds of
    pairs: the weak hand bet more often, and less often."""
    return len(p) >= MIN_PAIRS and len(np.unique(p.spot)) >= MIN_SPOTS and 0 < p.up_bets_more.sum() < len(p)


def held_out(learn: Pairs, E, test: Pairs, F, new_cards: bool, alpha=1.0) -> np.ndarray:
    """Judge the `test` pairs (compared steps F) with readers fitted on the `learn` pairs (E).

    With new_cards there is one reader for every pair of own cards, which has never seen
    either of the two. Before reading, what the betting odds explain is subtracted.

    [pair, 2]: 1 if the pair is ordered correctly, 0 if not; and which way the dull reader of the
    output curve leans, which `tally` needs. NaN where too little is left to learn from."""
    if not (np.isfinite(E).all() and np.isfinite(F).all()):
        raise ValueError("the activity contains missing or infinite values")
    right = np.full((len(test), 2), np.nan)
    for c in sorted(set(zip(test.card_up, test.card_down))) if new_cards else [()]:
        tr = ~np.isin(learn.card_up, c) & ~np.isin(learn.card_down, c)
        te = (test.card_up == c[0]) & (test.card_down == c[1]) if c else np.ones(len(test), bool)
        q, n_spots = learn.take(tr), len(np.unique(learn.spot[tr]))
        if not enough(q):
            continue
        w = even_odds(q, base_weights(q))
        curve = odds_curve(q, E[tr], w)
        direction = fit(E[tr] - odds_gap(q) @ curve, w, n_spots, alpha)
        right[te, 0] = judge(F[te] - odds_gap(test.take(te)) @ curve, direction)
        right[te, 1] = dull_reader(q)(test.take(te))
    return right


def random_folds(spots, names, k: int, seed: int) -> np.ndarray:
    """A fold for every entry of `spots`. The same spot is always in the same fold."""
    return assign_folds(np.zeros(len(names), int), k, seed)[np.searchsorted(names, spots)]


def cross_validated(learn: Pairs, E, test: Pairs, F, new_cards: bool, learn_fold, test_fold) -> np.ndarray:
    """For rehearsals only: judge each fold with readers fitted on the others. The final test
    learns from the open half and judges the sealed half, once."""
    right = np.full((len(test), 2), np.nan)
    for f in np.unique(test_fold):
        tr, te = learn_fold != f, test_fold == f
        right[te] = held_out(learn.take(tr), E[tr], test.take(te), F[te], new_cards)
    return right


def tally(right, p: Pairs, spots: np.ndarray) -> np.ndarray:
    """[spot, side, (points, weight)] for one network, from what `held_out` returns. `spots`
    lists every spot by name. Given only its first column, the scoring is plain: nothing is
    done about the output curve."""
    out = np.zeros((len(spots), 2, 2))
    right, lean = (right, None) if right.ndim == 1 else right.T
    ok = ~np.isnan(right)
    if not ok.any():
        raise ValueError("no pair could be judged for this network")
    q = p.take(ok)
    w, s = base_weights(q), np.searchsorted(spots, q.spot)
    if lean is not None:
        w = fair_say(lean[ok], w, q.up_bets_more)
    for side in (0, 1):
        m = q.up_bets_more == bool(side)
        out[:, side, 0] = np.bincount(s[m], (w * right[ok])[m], len(spots))
        out[:, side, 1] = np.bincount(s[m], w[m], len(spots))
    return out


def draw_sums(T: np.ndarray, reps: int, seed: int) -> np.ndarray:
    """[1 + reps, kind, (points, weight)] summed over networks and spots. Row 0 is everything
    once. The rest draw whole spots AND networks again, with replacement.
    T: [network, spot, kind, (points, weight)]."""
    n, s = T.shape[:2]
    rng = np.random.default_rng(seed)
    qs = np.vstack([np.ones(s), rng.multinomial(s, np.full(s, 1 / s), reps)])
    qn = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), reps)])
    return np.einsum("rn,rnkv->rkv", qn, np.einsum("rs,nskv->rnkv", qs, T))


def resample(tallies, reps=4000, seed=0, balance=True) -> np.ndarray:
    """[1 + reps] score over all networks together. Row 0 is the estimate. The rest resample
    whole spots AND networks. Use the same seed to compare two readers on equal draws.
    balance: give both betting-odds sides equal say (off only for tiny side checks)."""
    T = np.stack(tallies)  # net, spot, side, 2
    T = T[:, T[..., 1].sum((0, 2)) > 0]  # spots with nothing to judge don't count as spots
    if not balance:
        T = T.sum(2, keepdims=True)
    sums = draw_sums(T, reps, seed)
    have = sums[..., 1] > 0
    if not have[0].all() or (~have.all(-1)).mean() > 0.05:
        raise ValueError("too few pairs on one side of the betting odds")
    return np.where(have, sums[..., 0] / np.where(have, sums[..., 1], 1), 0).sum(-1) / np.maximum(have.sum(-1), 1)


def pooled(draws: list, spots: list) -> np.ndarray:
    """One score for several games. Every spot has equal say, whichever game it is from."""
    return np.average(np.stack(draws), axis=0, weights=np.array(spots, float))


def interval(draws, level) -> dict:
    lo, hi = np.percentile(draws[1:], [(100 - level) / 2, (100 + level) / 2])
    return {"score": float(draws[0]), "low": float(lo), "high": float(hi)}


def passes(draws, controls) -> bool:
    """The whole interval lies above 50% and above the score of every control (the dull
    readers and an untrained network), and the score is at least 55%."""
    r = interval(draws, LEVEL)
    return r["score"] >= 0.55 and r["low"] > max([0.5, *(c[0] for c in controls)])


def verdict(new, familiar, controls_new, controls_familiar, spots: int) -> str:
    """The rule of PLAN.md section 7. new, familiar and the controls are draws from `resample`,
    all with the same seed. spots: how many spots were judged."""
    if spots < MIN_JUDGED:
        return "UNCLEAR"
    if passes(new, controls_new):
        return "YES" if new[0] >= 0.65 else "YES, BUT FAINT"
    if passes(familiar, controls_familiar):
        return "CARD BY CARD"
    r = interval(new, LEVEL)
    return "NO" if r["low"] <= 0.5 <= r["high"] < 0.65 else "UNCLEAR"
