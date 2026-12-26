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
MIN_KEPT = 0.5  # and none if weighing the pairs by their output curves costs more than half of their worth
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
    curve_up: np.ndarray  # [pair, 6] the shape of the output curve with this hand, see `curve_shape`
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
    p = Pairs(a, b, h.card[a], h.card[b], h.table[a], h.spot[a], h.odds[a], h.odds[b], *np.zeros((2, len(a), 6)))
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
    """[pair, hand, 6] dull facts about the output curve, which is the margin at every private
    number. How steep it is at the betting moments, at the checking moments, and where the
    network changes its mind; how sure the network ever gets of betting, and of checking; how
    far the betting moments lie from the checking moments. All as logarithms."""
    who, (_, at) = np.stack([p.up, p.down], 1), targets(h, p)
    rise = np.abs(np.diff(h.margin, axis=1)) * h.margin.shape[1] / np.median(np.abs(h.margin))
    steep = np.log(rise[who[..., None, None], at] + 1e-3).mean(3)
    turn = np.diff(h.margin > 0, axis=1)
    mind = np.log((rise * turn).sum(1) / np.maximum(turn.sum(1), 1) + 1e-3)
    u = equally_sure(h, p).mean(3)
    apart = np.log(np.abs(u[..., :1] - u[..., 1:]) + 1e-3)
    return np.concatenate([steep, mind[who][..., None], np.log(highest_sureness(h)[who]), apart], 2)


def curve_in_detail(p: Pairs) -> np.ndarray:
    """[pair, 18] the facts of `curve_shape`, their squares and their products with the betting
    odds, weak minus strong hand. `same_curves` evens out the facts themselves. A reader of this
    would still notice if weak hands had more extreme curves, or if a fact went together with
    the betting odds in another way than for strong hands."""
    facts, odds = np.stack([p.curve_up, p.curve_down], 1), np.stack([p.odds_up, p.odds_down], 1)[..., None]
    even = lambda x: (x - x.mean((0, 1))) / np.maximum(x.std((0, 1)), 1e-9)
    X = np.concatenate([even(facts), even(facts) ** 2, even(facts) * even(odds)], 2)
    return X[:, 0] - X[:, 1]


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


def same_curves(p: Pairs, w) -> np.ndarray:
    """How much every judged pair counts, so that weak and strong hands have the same output curve
    on average: equally steep, equally high and low, equally far apart. Then nothing can be
    gained by following these facts. w: how much the pairs counted before.

    Entropy balancing: of all weights that make the six facts of `curve_shape` equal, the ones
    closest to w. They have the form w * exp(-gap @ pull), and the right `pull` is the bottom of
    a smooth bowl, found by Newton's method. A small penalty (1, with weights adding up to the
    number of spots) keeps it sane in networks with few pairs. The two sides of the betting odds
    have equal say in the score, so also here, and each keeps its total."""
    gap = p.curve_up - p.curve_down
    gap = np.clip(gap / np.maximum(np.sqrt(np.average(gap**2, axis=0, weights=w)), 1e-9), -3, 3)
    sides = [m for m in (p.up_bets_more, ~p.up_bets_more) if m.any()]
    pull, penalty = np.zeros(gap.shape[1]), 1 / len(np.unique(p.spot))

    def tilted(m, pull):
        """The weights of one side, adding up to 1, and the logarithm of what they added up to."""
        a = np.log(w[m] / w[m].sum()) - gap[m] @ pull  # in logarithms, so that nothing can shrink to 0
        v = np.exp(a - a.max())
        return v / v.sum(), a.max() + np.log(v.sum())

    def height(pull):
        return np.mean([tilted(m, pull)[1] for m in sides]) + penalty / 2 * pull @ pull

    for _ in range(50):
        slope, bend = penalty * pull, penalty * np.eye(len(pull))
        for m in sides:
            v = tilted(m, pull)[0]
            mean = v @ gap[m]
            slope = slope - mean / len(sides)
            bend = bend + ((gap[m].T * v) @ gap[m] - np.outer(mean, mean)) / len(sides)
        move, size = np.linalg.solve(bend, slope), 1.0
        while height(pull - size * move) > height(pull) + 1e-12 and size > 1e-6:
            size /= 2
        pull = pull - size * move
        if np.abs(size * move).max() < 1e-9:
            break
    out = np.zeros(len(p))
    for m in sides:
        out[m] = tilted(m, pull)[0] * w[m].sum()
    if not np.isfinite(out).all():
        raise ValueError("these pairs can't be weighed: a fact about an output curve is missing or infinite")
    return out


def worth(right, p: Pairs) -> np.ndarray:
    """[2] how many pairs with equal say the judged pairs are worth, before and after
    `same_curves`. If a lot is lost, the curves of weak and strong hands are so different that a
    few odd pairs decide the score, and even a dull trace can get past the weights (script 13)."""
    q = p.take(~np.isnan(right))
    if not len(q):
        return np.zeros(2)
    w = base_weights(q)
    sides = [m for m in (q.up_bets_more, ~q.up_bets_more) if m.any()]
    return np.array([sum(v[m].sum() ** 2 / (v[m] ** 2).sum() for m in sides) for v in (w, same_curves(q, w))])


def enough(p: Pairs) -> bool:
    """Can a reader learn from these pairs? It needs a few pairs and spots, and both kinds of
    pairs: the weak hand bet more often, and less often."""
    return len(p) >= MIN_PAIRS and len(np.unique(p.spot)) >= MIN_SPOTS and 0 < p.up_bets_more.sum() < len(p)


def held_out(learn: Pairs, E, test: Pairs, F, new_cards: bool, alpha=1.0) -> np.ndarray:
    """Judge the `test` pairs (compared steps F) with readers fitted on the `learn` pairs (E).

    With new_cards there is one reader for every pair of own cards, which has never seen
    either of the two. Before reading, what the betting odds explain is subtracted.
    NaN where too little is left to learn from."""
    if not (np.isfinite(E).all() and np.isfinite(F).all()):
        raise ValueError("the activity contains missing or infinite values")
    right = np.full(len(test), np.nan)
    for c in sorted(set(zip(test.card_up, test.card_down))) if new_cards else [()]:
        tr = ~np.isin(learn.card_up, c) & ~np.isin(learn.card_down, c)
        te = (test.card_up == c[0]) & (test.card_down == c[1]) if c else np.ones(len(test), bool)
        q, n_spots = learn.take(tr), len(np.unique(learn.spot[tr]))
        if not enough(q):
            continue
        w = even_odds(q, base_weights(q))
        curve = odds_curve(q, E[tr], w)
        direction = fit(E[tr] - odds_gap(q) @ curve, w, n_spots, alpha)
        right[te] = judge(F[te] - odds_gap(test.take(te)) @ curve, direction)
    return right


def random_folds(spots, names, k: int, seed: int) -> np.ndarray:
    """A fold for every entry of `spots`. The same spot is always in the same fold."""
    return assign_folds(np.zeros(len(names), int), k, seed)[np.searchsorted(names, spots)]


def cross_validated(learn: Pairs, E, test: Pairs, F, new_cards: bool, learn_fold, test_fold) -> np.ndarray:
    """For rehearsals only: judge each fold with readers fitted on the others. The final test
    learns from the open half and judges the sealed half, once."""
    right = np.full(len(test), np.nan)
    for f in np.unique(test_fold):
        tr, te = learn_fold != f, test_fold == f
        right[te] = held_out(learn.take(tr), E[tr], test.take(te), F[te], new_cards)
    return right


def tally(right, p: Pairs, spots: np.ndarray, fair=True, only=None) -> np.ndarray:
    """[spot, side, (points, weight)] for one network. `spots` lists every spot by name.
    fair: count the pairs so that weak and strong hands have the same output curve on average
    (`same_curves`). Without it, the scoring is plain, as it was planned at STOP 1.
    only: count just these pairs, but with the weights they have among all judged pairs."""
    out = np.zeros((len(spots), 2, 2))
    ok = ~np.isnan(right)
    if not ok.any():
        raise ValueError("no pair could be judged for this network")
    q = p.take(ok)
    w, s = base_weights(q), np.searchsorted(spots, q.spot)
    if fair:
        w = same_curves(q, w)
    if only is not None:
        w = w * only[ok]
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


def resample_part(whole, part, reps=4000, seed=0) -> np.ndarray:
    """[1 + reps, (points, share)] some of the pairs inside the score that `resample` gives for
    `whole`, on the same draws. part: `tally` with `only`. Every pair counts exactly as much as it
    does there, so a part and the rest add up: the shares to 1, the points to the whole score."""
    whole, part = np.stack(whole), np.stack(part)
    judged = whole[..., 1].sum((0, 2)) > 0
    sums = draw_sums(np.concatenate([whole, part], 2)[:, judged], reps, seed)
    total, sides = sums[:, :2, 1], whole.shape[2]
    have = total > 0
    each = np.where(have[..., None], sums[:, sides:] / np.where(have, total, 1)[..., None], 0)
    return each.sum(1) / np.maximum(have.sum(1), 1)[:, None]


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


def wording(higher_card: dict) -> str:
    """What a yes is called (PLAN.md, section 7). It never changes the verdict. higher_card: the
    interval of the main score on the pairs where the weak hand has the higher card. In all other
    pairs "weak hand" and "lower card" are the same thing, so they can't tell the two apart."""
    if higher_card["low"] > 0.5:
        return "an extra signal that depends on hand strength"
    if higher_card["high"] < 0.5:
        return "an extra signal that depends on the own card"
    return "an extra signal, and we can't tell hand strength from card height"


def verdict(new, familiar, controls_new, controls_familiar, spots: int, kept=1.0) -> str:
    """The rule of PLAN.md section 7. new, familiar and the controls are draws from `resample`,
    all with the same seed. spots: how many spots were judged. kept: the share of the pairs'
    `worth` that is left after weighing them."""
    if spots < MIN_JUDGED or kept < MIN_KEPT:
        return "UNCLEAR"
    if passes(new, controls_new):
        return "YES" if new[0] >= 0.65 else "YES, BUT FAINT"
    if passes(familiar, controls_familiar):
        return "CARD BY CARD"
    r = interval(new, LEVEL)
    return "NO" if r["low"] <= 0.5 <= r["high"] < 0.65 else "UNCLEAR"
