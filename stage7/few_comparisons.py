"""Could the main test have missed a faint signal in type A? Two side reports (PLAN.md, section 13, item 29).

They use the frozen code of the main test as it is. The first only adds up stored points of the final test.
The second looks at the first networks on the open half, as stage 4 did before the final test."""

from __future__ import annotations

import pickle

import numpy as np

from pokerface.family import build
from pokerface.final import DULL, MAIN, N_U, judged, points, readers_for
from pokerface.measure import REACHED, look_inside, usable_hands
from pokerface.mismatch import compare, curve_in_detail, interval, make_pairs, worth
from pokerface.moments import hide
from pokerface.report import decide
from pokerface.study import REAL, RUNS, load, ranks_of, sealed_spots, split

LEVEL, BAR = 97.5, 0.8  # of the main test, and of section 7 for planted signals
REPS = 500  # per verdict, as in the outlook of stage 4
DRAWS = 40000  # for the difference, whose interval ends close to zero


# ---------- the difference ----------

def stored(kind: str, name: str, mode: str = "final") -> list:
    """What the final test (or the open half) measured in every network of this type, from the saved files."""
    seeds = REAL.new_seeds if mode == "final" else REAL.seeds
    return [pickle.loads((RUNS / f"measured/real_{mode}/{kind}_{name}_{s}.pkl").read_bytes())["out"] for s in seeds]


def _times(n: int, reps: int, rng) -> np.ndarray:
    """[1 + reps, n] how often each of n things is drawn. Row 0 is everything once."""
    return np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), reps)])


def _scores(points, spots, networks) -> np.ndarray:
    """[draw] the score of one game, worked out as in `resample` (pokerface/mismatch.py), for given draws."""
    sums = np.einsum("rn,rnkv->rkv", networks, np.einsum("rs,nskv->rnkv", spots, points))
    have = sums[..., 1] > 0
    if not have[0].all() or (~have.all(-1)).mean() > 0.05:
        raise ValueError("too few pairs on one side of the betting odds")
    return np.where(have, sums[..., 0] / np.where(have, sums[..., 1], 1), 0).sum(-1) / np.maximum(have.sum(-1), 1)


def difference(low: list, high: list, reps: int = DRAWS) -> dict:
    """The score of `high` minus the score of `low` (lists of games). Every draw takes the same spots for both, out of
    all spots where either has something to judge. The networks are different ones, so they are drawn separately."""
    draws, weights = ([], []), ([], [])
    for g, both in enumerate(zip(low, high)):
        points = [np.stack([n[MAIN, True] for n in networks]) for networks in both]
        there = [p[..., 1].sum((0, 2)) > 0 for p in points]
        either, rng = there[0] | there[1], np.random.default_rng([29, g])
        spots = _times(int(either.sum()), reps, rng)
        for k, p in enumerate(points):
            draws[k].append(_scores(p[:, either], spots, _times(len(p), reps, rng)))
            weights[k].append(int(there[k].sum()))  # each game counts as it does in the score of the final test
    a, b = (np.average(np.stack(d), axis=0, weights=w) for d, w in zip(draws, weights))
    return interval(b - a, LEVEL)


# ---------- few comparisons ----------

def look(kind: str, name: str, seed: int) -> tuple:
    """(comparisons of one first network on the open half, what each reader sees of them, folds, spots to judge).
    The two readers of the output curve are missing: what they see depends on which comparisons there are."""
    net, blank, f = load(kind, name, seed)
    shut, spots = sealed_spots(REAL, build(ranks_of(name)), name), np.unique(f.spot)
    f = hide(f, shut)
    if np.isin(f.spot[f.reach > REACHED], shut).any():
        raise RuntimeError("a sealed spot is still visible")
    folds, to_judge = split(spots, shut, "open")
    rows, h = usable_hands(net, f, N_U)
    p = make_pairs(h)
    M = look_inside(net, f, rows, h, p, readers_for(h, blank))
    return p, {k: compare(m) for k, m in M.items() if k in (MAIN, *DULL)}, folds, to_judge


def comparisons(kind: str, name: str, seed: int) -> int:
    """How many comparisons this network offers on the open half."""
    return len(look(kind, name, seed)[0])


def fewer(p, most: int, rng) -> np.ndarray:
    """Which comparisons are left if hands leave at random until there are no more than `most`."""
    hands, place = np.unique(np.r_[p.up, p.down]), np.zeros(max(p.up.max(), p.down.max()) + 1, int)
    place[hands] = rng.permutation(len(hands))
    there = np.maximum(place[p.up], place[p.down])  # a comparison is there once both of its hands are
    return np.ones(len(p), bool) if len(p) <= most else there < np.sort(there)[most]


def tested(p, E: dict, folds, spots, seed: int) -> dict:
    """What `main_test` in pokerface/final.py measures for the rule: the main reader and the controls."""
    coin, last, out = np.random.default_rng([seed, 5]).random(len(p)) < 0.5, E[MAIN], {}
    E = E | {"output curve": p.curve_up - p.curve_down, "output curve in detail": curve_in_detail(p)}
    for new in (False, True):
        right = {k: judged(p, X, p, X, folds, new) for k, X in E.items()}
        right["shuffled labels"] = judged(p.swap(coin), np.where(coin[:, None], -last, last), p, last, folds, new)
        out |= {(k, new): points(r, p, spots) for k, r in right.items()}
    return out | {"worth": worth(right[MAIN], p)}


def thinned(name: str, seed: int, tries: int) -> tuple:
    """(comparisons of the type A network, of the type B network, what is measured in type B in every try)"""
    import torch
    torch.set_num_threads(1)
    most, (p, E, folds, spots) = comparisons("A", name, seed), look("B", name, seed)
    out = []
    for t in range(tries):
        left = fewer(p, most, np.random.default_rng([29, seed, t]))
        out.append(tested(p.take(left), {k: X[left] for k, X in E.items()}, folds, spots, seed) if left.any() else None)
    return most, len(p), out


def drawn_again(games: list, rng) -> str:
    """The verdict of one try, with spots and networks drawn again, as in the outlook of stage 4."""
    keys, drawn = [(k, new) for k in (MAIN, *DULL) for new in (True, False)], []
    for networks in games:
        networks = [n for n in networks if n is not None]
        there = np.flatnonzero(sum(n[MAIN, True][..., 1].sum(1) for n in networks))
        spots, who = rng.choice(there, len(there)), rng.integers(0, len(networks), len(networks))
        drawn.append([{k: networks[i][k][spots] for k in keys} | {"worth": networks[i]["worth"]} for i in who])
    return decide(drawn, REPS)
