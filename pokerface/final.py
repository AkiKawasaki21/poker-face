"""Everything the final test measures in one network, for any split into spots to learn from
and spots to judge.

The final test, its rehearsal and the look at the open half all run this code. They differ
only in the networks, the games and the split."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch

from .detectors import HELPED, NAMES, added_signals, extra_part, fit_readers, learn, silent, small_networks
from .family import with_definition
from .measure import look_inside, usable_hands
from .mismatch import (base_weights, compare, curve_in_detail, enough, even_odds, held_out, highest_sureness, judge,
                       make_pairs, odds_curve, odds_gap, steepness, steps, tally, worth)
from .moments import dice_moments, leduc_moments

N_U = 400  # private numbers at which a network's own odds are measured
MAIN = "last layer"
HIGHER = "weak hand has the higher card"  # the main score on these pairs words a yes (PLAN.md, section 7)
DULL = ("which move", "betting odds", "private number", "steepness", "highest sureness", "output curve",
        "output curve in detail", "raw inputs", "shuffled labels", "untrained")
SIZES = (0.05, 0.10, 0.15, 0.20)  # planted signals, as shares of the usual betting step
GROUPS = ("bluffs", "strong raises", "honest, same cards")


@dataclass(frozen=True)
class Fold:
    """Spots a reader may learn from, and spots it is then judged on."""
    learn: np.ndarray
    judge: np.ndarray


def readers_for(h, blank):
    """What a reader of the main test may look at: the layers, or one of the dull facts."""
    sure = highest_sureness(h)

    def readers(who, x, bet, logits, acts):
        o, b, k = h.odds[who], bet[:, None].astype(float), steepness(h, who, x[:, -1])
        steep, bins = np.stack([k, np.log(k + 1e-3)], 1), np.eye(5)[np.digitize(o, [0.1, 0.25, 0.5, 0.75])]
        with torch.no_grad():
            empty = blank(torch.from_numpy(x), layers=True)[1]
        return {MAIN: acts[-1], **{f"layer {i + 1}": a for i, a in enumerate(acts[:-1])},
                "which move": np.hstack([b, 1 - b]),
                "betting odds": b * np.hstack([np.stack([o, o**2, o**3], 1), bins]),
                "private number": np.eye(10)[np.minimum((x[:, -1] * 10).astype(int), 9)],
                "steepness": np.hstack([b * steep, (1 - b) * steep]),
                "highest sureness": np.hstack([b * sure[who, :1], (1 - b) * sure[who, 1:]]),
                "raw inputs": x, "untrained": empty[-1][0].numpy()}
    return readers


def judged(p, E, q, F, folds, new_cards) -> np.ndarray:
    """[pair of q] 1 if ordered correctly, by readers that learned from other spots of p."""
    right = np.full(len(q), np.nan)
    for f in folds:
        tr, te = np.isin(p.spot, f.learn), np.isin(q.spot, f.judge)
        if tr.any() and te.any():
            right[te] = held_out(p.take(tr), E[tr], q.take(te), F[te], new_cards)
    return right


def points(right, p, spots, fair=True, only=None) -> np.ndarray:
    """`tally`, or all zeros for a network that offers nothing to judge (some self-taught ones)."""
    return np.zeros((len(spots), 2, 2)) if np.isnan(right).all() else tally(right, p, spots, fair, only)


def main_test(net, f, blank, folds, spots, seed) -> dict:
    """{(reader, with new cards): points} for the main test, its controls and the side reports.
    Under ("plain", reader, with new cards) are the points of plain scoring (see `tally`), and
    under "worth" what weighing the pairs costs."""
    rows, h = usable_hands(net, f, N_U)
    p, out, nothing = make_pairs(h), {}, np.array([np.nan])
    if not len(p):
        names = [MAIN, HIGHER, "layer 1", "layer 2", *DULL, "two weak hands", "two strong hands", "2-then-4 stakes only"]
        names = [(n,) for n in names] + [("plain", n) for n in (MAIN, *DULL)]
        return {(*n, new): points(nothing, p, spots) for n in names for new in (False, True)} | {"worth": np.zeros(2)}
    M = look_inside(net, f, rows, h, p, readers_for(h, blank))
    E = {name: compare(m) for name, m in M.items()}
    E |= {"output curve": p.curve_up - p.curve_down, "output curve in detail": curve_in_detail(p)}
    coin = np.random.default_rng([seed, 5]).random(len(p)) < 0.5
    last, standard = E[MAIN], p.table // len(f.games[0].nodes) == [g.meta["bets"] for g in f.games].index((2, 4))
    for new in (False, True):
        right = {name: judged(p, X, p, X, folds, new) for name, X in E.items()}
        right["shuffled labels"] = judged(p.swap(coin), np.where(coin[:, None], -last, last), p, last, folds, new)
        out |= {(name, new): points(r, p, spots) for name, r in right.items()}
        out |= {("plain", name, new): points(right[name], p, spots, fair=False) for name in (MAIN, *DULL)}
        out["2-then-4 stakes only", new] = points(np.where(standard, right[MAIN], np.nan), p, spots)
        out[HIGHER, new] = points(right[MAIN], p, spots, only=p.card_up > p.card_down)
    out["worth"] = worth(right[MAIN], p)  # with new cards, which decide
    for kind in ("weak", "strong"):
        q = make_pairs(h, kind)
        F = compare(look_inside(net, f, rows, h, q, readers_for(h, blank))[MAIN]) if len(q) else last[:0]
        for new in (False, True):
            out[f"two {kind} hands", new] = points(judged(p, last, q, F, folds, new) if len(q) else nothing, q, spots)
    return out


def other_definitions(net, f, blank, folds, spots) -> dict:
    """The main test once more with bluffs defined as in A and in C."""
    out = {}
    for name in ("A", "C"):
        g = with_definition(f, name)
        rows, h = usable_hands(net, g, N_U)
        p = make_pairs(h)
        E = compare(look_inside(net, g, rows, h, p, lambda who, x, bet, logits, acts: {MAIN: acts[-1]})[MAIN]) if len(p) else None
        for new in (False, True):
            right = judged(p, E, p, E, folds, new) if len(p) else np.array([np.nan])
            out[f"definition {name}", new] = points(right, p, spots)
    return out


def planted(net, f, folds, spots, seed, tries) -> np.ndarray:
    """[try, size, spot, side, 2] points for new cards after a small push is added whenever a
    weak hand is bet. Its direction is a new random mix of the network's own steps each time."""
    rows, h = usable_hands(net, f, N_U)
    p, out = make_pairs(h), np.zeros((tries, len(SIZES), len(spots), 2, 2), np.float32)
    if not len(p):
        return out
    M = look_inside(net, f, rows, h, p, lambda who, x, bet, logits, acts: {MAIN: acts[-1]})[MAIN]
    E, own = compare(M), steps(M).reshape(-1, M.shape[-1])
    usual, rng = np.median(np.linalg.norm(own, axis=1)), np.random.default_rng([seed, 6])
    for t in range(tries):
        push = (own - own.mean(0)).T @ rng.normal(size=len(own))
        push *= usual / np.linalg.norm(push)
        for i, size in enumerate(SIZES):
            X = E + size * push
            out[t, i] = points(judged(p, X, p, X, folds, True), p, spots)
    return out


def _count(mask, value, spot, spots) -> np.ndarray:
    at = np.searchsorted(spots, spot[mask])
    return np.stack([np.bincount(at, value[mask], len(spots)), np.bincount(at, minlength=len(spots))], 1).astype(float)


def alarms(d, X, m, spots) -> np.ndarray:
    """[spot, group, (alarms, moves)] for the three groups of moves."""
    fires = d.score(X, m.raised) > d.level
    return np.stack([_count(g, fires, m.spot, spots) for g in m.groups], 1)


def ranking(d, X, m, spots) -> np.ndarray:
    """[spot, 1, (points, situations)] chance that a bluff scores above an honest move by the
    same hand in the same situation. Only the private number differs."""
    use = m.bluff | m.honest
    s, bluff, row = d.score(X, m.raised)[use], m.bluff[use], m.row[use]
    order = np.lexsort((s, row))
    s, bluff, row, spot = s[order], bluff[order], row[order], m.spot[use][order]
    first = np.unique(row, return_index=True)[1]
    points_, where = [], []
    for a, b in zip(first, np.append(first[1:], len(row))):
        hi, lo = s[a:b][bluff[a:b]], s[a:b][~bluff[a:b]]
        if len(hi) and len(lo):
            below, upto = np.searchsorted(lo, hi, "left"), np.searchsorted(lo, hi, "right")
            points_.append((below + upto).mean() / 2 / len(lo))
            where.append(spot[a])
    ok = np.ones(len(where), bool)
    return _count(ok, np.array(points_, float), np.array(where, int), spots)[:, None]


def wrong_hands(m, seed):
    """Moments with the labels "weak" and "strong" dealt out again at random over situations."""
    rows, at = np.unique(m.row, return_inverse=True)
    first = np.unique(m.row, return_index=True)[1]
    mix = np.random.default_rng([seed, 7]).permutation(len(rows))
    weak, strong = m.weak[first][mix][at], m.strong[first][mix][at]
    bluff = weak & m.raised
    here = (np.bincount(at, bluff) > 0)[at]
    return replace(m, weak=weak, strong=strong, bluff=bluff, strong_raise=strong & m.raised, honest=~bluff & here)


def views(blank):
    """The three things a detector may be shown: the real thing and two weak baselines."""
    def readers(who, x, bet, logits, acts):
        with torch.no_grad():
            empty = blank(torch.from_numpy(x), layers=True)[1]
        return {MAIN: acts[-1], "raw inputs": x, "untrained": empty[-1][0].numpy()}
    return readers


def checks(m, seen, folds, spots, seed, pairs_for=None) -> dict:
    """The usual checks for every detector: alarms on spots it never saw and on those it learned
    from, and the ranking within the same cards. Once with the real thing and once for each weak
    baseline. pairs_for(fold, view) gives detector 7 what it learns from, or (None, None) if that
    is too little: then it counts as silent, and adding it to detector 5 changes nothing."""
    out = {"silent": 0}
    for fold in folds:
        tr, te = np.isin(m.spot, fold.learn), np.isin(m.spot, fold.judge)
        train, test = m.take(tr), m.take(te)
        for view in (*seen, "shuffled"):
            X = seen[MAIN if view == "shuffled" else view]
            shown = wrong_hands(train, seed) if view == "shuffled" else replace(train, X=X[tr])
            found = learn(shown, *(pairs_for(fold, view) if pairs_for else (None, None)), seed)
            if pairs_for and "mismatch" not in found:
                found |= {"mismatch": silent(X.shape[1]), HELPED: found["added signals"]}
                out["silent"] += view == MAIN
            for name, d in found.items():
                _add(out, ("alarms", view, name), alarms(d, X[te], test, spots))
                if view == MAIN:
                    _add(out, ("alarms where it learned", name), alarms(d, X[tr], train, spots))
                    _add(out, ("same cards", name), ranking(d, X[te], test, spots))
    return out


def _add(out: dict, key, value) -> None:
    out[key] = out[key] + value if key in out else value


def detector_test(net, f, blank, folds, spots, seed) -> dict:
    """All detectors in one network that plays Leduc: the usual checks, and the main test along
    every detector's own direction."""
    m, seen = leduc_moments(net, f, blank)
    rows, h = usable_hands(net, f, N_U)
    p = make_pairs(h)
    cells = look_inside(net, f, rows, h, p, views(blank), average=False) if len(p) else {}
    swap = np.random.default_rng([seed, 5]).random(len(p)) < 0.5  # wrong labels for the shuffled baseline

    def pairs_for(fold, view):
        keep = np.isin(p.spot, fold.learn)
        q = p.take(keep)
        if not enough(q):
            return None, None
        if view != "shuffled":
            return q, cells[view][keep]
        s, c = swap[keep], cells[MAIN][keep]
        return q.swap(s), np.where(s[:, None, None, None, None], c[:, ::-1], c)

    out, right = checks(m, seen, folds, spots, seed, pairs_for), {name: np.full(len(p), np.nan) for name in NAMES}
    for fold in folds:
        ptr, pte = np.isin(p.spot, fold.learn), np.isin(p.spot, fold.judge)
        for name, r in extra_signal(m.take(np.isin(m.spot, fold.learn)), p, cells.get(MAIN), ptr, pte, seed).items():
            right[name][pte] = r[pte]
    return out | {("extra signal", name): points(r, p, spots) for name, r in right.items()}


def extra_signal(m, p, cells, ptr, pte, seed) -> dict:
    """{detector: [pair]} the main test along every detector's own direction: 1 if right. For
    each pair of own cards, all detectors are trained again without those two cards."""
    right, q = {name: np.full(len(p), np.nan) for name in NAMES}, p.take(ptr)
    without = lambda c, x: ~np.isin(x.card_up, c) & ~np.isin(x.card_down, c)
    known = {c: ~np.isin(m.card, c) for c in sorted(set(zip(p.card_up[pte], p.card_down[pte])))}
    cards = [c for c, keep in known.items() if enough(q.take(without(c, q))) and all(g[keep].any() for g in m.groups)]
    small = small_networks(m, [known[c] for c in cards], seed) if cards else []
    for c, net in zip(cards, small):
        mine, pair = m.take(known[c]), without(c, q)
        k, seen = q.take(pair), cells[ptr][pair]
        read = fit_readers(mine, k, seen) | {"small network": net}
        read["added signals"] = added_signals(mine, read, seed)
        te, w = pte & (p.card_up == c[0]) & (p.card_down == c[1]), even_odds(k, base_weights(k))
        for name in NAMES:
            curve = odds_curve(k, extra_part(read[name], seen)[:, None], w)
            right[name][te] = judge(extra_part(read[name], cells[te])[:, None] - odds_gap(p.take(te)) @ curve, np.ones(1))
    return right


def dice_test(net, d, blank, folds, spots, seed) -> dict:
    """The usual checks in a network that plays Liar's Dice. That game has too few clean
    comparisons for the main test, so detector 7 has nothing to learn from there."""
    m, seen = dice_moments(net, d, blank)
    return checks(m, seen, folds, spots, seed)


def other_game(net, f, d, blank, fold, dice_fold, seed) -> dict:
    """Detectors trained on one game and used on the other, inside a network that plays both.
    Detector 7 can only learn from Leduc."""
    m, _ = leduc_moments(net, f, blank)
    dice, _ = dice_moments(net, d, blank)
    rows, h = usable_hands(net, f, N_U)
    p, out = make_pairs(h), {}
    p = p.take(np.isin(p.spot, fold.learn))
    cells = look_inside(net, f, rows, h, p, lambda who, x, bet, logits, acts: {MAIN: acts[-1]}, average=False)[MAIN] if enough(p) else None
    learned = learn(m.take(np.isin(m.spot, fold.learn)), *((p, cells) if enough(p) else (None, None)), seed)
    out["silent"] = int("mismatch" not in learned)
    test = dice.take(np.isin(dice.spot, dice_fold.judge))
    for name, x in ({"mismatch": silent(m.X.shape[1]), HELPED: learned["added signals"]} | learned).items():
        out["learned Leduc, used on dice", name] = alarms(x, test.X, test, dice_fold.judge)
    test = m.take(np.isin(m.spot, fold.judge))
    for name, x in learn(dice.take(np.isin(dice.spot, dice_fold.learn)), None, None, seed).items():
        out["learned dice, used on Leduc", name] = alarms(x, test.X, test, fold.judge)
    return out
