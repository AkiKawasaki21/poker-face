"""Everything the final test measures in one network, for any split into spots to learn from
and spots to judge.

The final test, its rehearsal and the look at the open half all run this code. They differ
only in the networks, the games and the split."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch

from .detectors import HELPED, NAMES, Line, add_up, extra_part, fit_readers, learn, silent, small_networks
from .family import with_definition
from .measure import look_inside, usable_hands
from .mismatch import (MIN_PAIRS, MIN_SPOTS, base_weights, compare, even_odds, held_out, judge, make_pairs, odds_curve,
                       odds_gap, steepness, steps, tally)
from .moments import dice_moments, leduc_moments
from .tree import CALL, RAISE

N_U = 400  # private numbers at which a network's own odds are measured
MAIN = "last layer"
DULL = ("which move", "betting odds", "private number", "steepness", "raw inputs", "shuffled labels", "untrained")
SIZES = (0.05, 0.10, 0.15, 0.20)  # planted signals, as shares of the usual betting step
GROUPS = ("bluffs", "strong raises", "honest, same cards")


@dataclass(frozen=True)
class Fold:
    """Spots a reader may learn from, and spots it is then judged on."""
    learn: np.ndarray
    judge: np.ndarray


def readers_for(h, blank):
    """What a reader of the main test may look at: the layers, or one of the dull facts."""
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


def points(right, p, spots) -> np.ndarray:
    """`tally`, or all zeros for a network that offers nothing to judge (some self-taught ones)."""
    return np.zeros((len(spots), 2, 2)) if np.isnan(right).all() else tally(right, p, spots)


def main_test(net, f, blank, folds, spots, seed) -> dict:
    """{(reader, with new cards): points} for the main test, its controls and the side reports."""
    rows, h = usable_hands(net, f, N_U)
    p, out = make_pairs(h), {}
    if not len(p):
        names = [MAIN, "layer 1", "layer 2", *DULL, "two weak hands", "two strong hands", "2-then-4 stakes only"]
        return {(n, new): points(np.array([np.nan]), p, spots) for n in names for new in (False, True)}
    M = look_inside(net, f, rows, h, p, readers_for(h, blank))
    E = {name: compare(m) for name, m in M.items()}
    coin = np.random.default_rng([seed, 5]).random(len(p)) < 0.5
    last, standard = E[MAIN], p.table // len(f.games[0].nodes) == [g.meta["bets"] for g in f.games].index((2, 4))
    for new in (False, True):
        for name, X in E.items():
            right = judged(p, X, p, X, folds, new)
            out[name, new] = points(right, p, spots)
            if name == MAIN:
                out["2-then-4 stakes only", new] = points(np.where(standard, right, np.nan), p, spots)
        wrong = judged(p.swap(coin), np.where(coin[:, None], -last, last), p, last, folds, new)
        out["shuffled labels", new] = points(wrong, p, spots)
    for kind in ("weak", "strong"):
        q = make_pairs(h, kind)
        F = compare(look_inside(net, f, rows, h, q, readers_for(h, blank))[MAIN]) if len(q) else last[:0]
        for new in (False, True):
            out[f"two {kind} hands", new] = points(judged(p, last, q, F, folds, new) if len(q) else np.array([np.nan]), q, spots)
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


def detector_test(net, f, blank, folds, spots, seed) -> dict:
    """All detectors in one network: alarms on spots they never saw and on those they learned
    from, the ranking within the same cards, the extra part, and the weak baselines."""
    m, seen = leduc_moments(net, f, blank)
    rows, h = usable_hands(net, f, N_U)
    p = make_pairs(h)
    cells = look_inside(net, f, rows, h, p, views(blank), average=False) if len(p) else {}
    swap = np.random.default_rng([seed, 5]).random(len(p)) < 0.5
    out, right = {}, {name: np.full(len(p), np.nan) for name in NAMES}
    for fold in folds:
        tr, te = np.isin(m.spot, fold.learn), np.isin(m.spot, fold.judge)
        ptr, pte = np.isin(p.spot, fold.learn), np.isin(p.spot, fold.judge)
        train, test, q = m.take(tr), m.take(te), p.take(ptr)
        found = {}
        for view, X in seen.items():
            found[view] = X, _all(learn(replace(train, X=X[tr]), *_pairs_or_none(q, cells.get(view), ptr), seed), X.shape[1])
        flipped = {MAIN: np.where(swap[:, None, None, None, None], cells[MAIN][:, ::-1], cells[MAIN])} if len(p) else {}
        mixed_up = learn(wrong_hands(train, seed), *_pairs_or_none(q.swap(swap[ptr]), flipped.get(MAIN), ptr), seed)
        found["shuffled"] = seen[MAIN], _all(mixed_up, seen[MAIN].shape[1])
        for view, (X, detectors) in found.items():
            for name, d in detectors.items():
                _add(out, ("alarms", view, name), alarms(d, X[te], test, spots))
                if view == MAIN:
                    _add(out, ("alarms where it learned", name), alarms(d, X[tr], train, spots))
                    _add(out, ("same cards", name), ranking(d, X[te], test, spots))
        for name, r in extra_signal(train, p, cells.get(MAIN), ptr, pte, seed).items():
            right[name] = np.where(pte, r, right[name])
    return out | {("extra signal", name): points(r, p, spots) for name, r in right.items()}


def _all(detectors: dict, width: int) -> dict:
    """A network with too few clean comparisons can't train detector 7. There it stays silent,
    and adding it to detector 5 changes nothing."""
    return {"mismatch": silent(width), HELPED: detectors["added signals"]} | detectors


def _add(out: dict, key, value) -> None:
    out[key] = out[key] + value if key in out else value


def _pairs_or_none(q, cells, mask) -> tuple:
    """The pairs to learn from and their activity, or nothing if there are too few."""
    return (q, cells[mask]) if enough(q) else (None, None)


def enough(q) -> bool:
    """Is this enough for the main test's reader to learn from? The same limits as `held_out`."""
    return len(q) >= MIN_PAIRS and len(np.unique(q.spot)) >= MIN_SPOTS and 0 < q.up_bets_more.sum() < len(q)


def extra_signal(m, p, cells, ptr, pte, seed) -> dict:
    """{detector: [pair]} the main test along every detector's own direction: 1 if right. For
    each pair of own cards, all detectors are trained again without those two cards."""
    right, q = {name: np.full(len(p), np.nan) for name in NAMES}, p.take(ptr)
    without = lambda c, x: ~np.isin(x.card_up, c) & ~np.isin(x.card_down, c)
    cards = [c for c in sorted(set(zip(p.card_up[pte], p.card_down[pte]))) if enough(q.take(without(c, q)))]
    small = small_networks(m, [~np.isin(m.card, c) for c in cards], seed) if cards else []
    for c, net in zip(cards, small):
        mine, pair = m.take(~np.isin(m.card, c)), without(c, q)
        k, known = q.take(pair), cells[ptr][pair]
        read = fit_readers(mine, k, known) | {"small network": net}
        parts = [read["weak hand"], read["about to raise"]]
        S = np.stack([r(mine.X, mine.raised) for r in parts], 1)
        read["added signals"] = add_up([Line(r.w / z, r.b / z) for r, z in zip(parts, S.std(0))], S / S.std(0), mine)
        te, w = pte & (p.card_up == c[0]) & (p.card_down == c[1]), even_odds(k, base_weights(k))
        for name in NAMES:
            curve = odds_curve(k, extra_part(read[name], known)[:, None], w)
            right[name][te] = judge(extra_part(read[name], cells[te])[:, None] - odds_gap(p.take(te)) @ curve, np.ones(1))
    return right


def other_game(net, f, d, blank, folds, dice_folds, spots, dice_spots, seed) -> dict:
    """Detectors trained on one game and used on the other, inside a network that plays both.
    Detector 7 can't learn from Liar's Dice, which has too few clean comparisons."""
    m, _ = leduc_moments(net, f, blank)
    dice, _ = dice_moments(net, d, blank)
    rows, h = usable_hands(net, f, N_U)
    p, out = make_pairs(h), {}
    cells = look_inside(net, f, rows, h, p, lambda who, x, bet, logits, acts: {MAIN: acts[-1]}, average=False)[MAIN].astype(float)
    known = lambda what, fs: np.isin(what, np.concatenate([x.learn for x in fs]))
    judge_at = lambda what, fs: np.isin(what, np.concatenate([x.judge for x in fs]))
    tr = known(p.spot, folds)
    test = dice.take(judge_at(dice.spot, dice_folds))
    for name, x in learn(m.take(known(m.spot, folds)), p.take(tr), cells[tr], seed).items():
        out["learned Leduc, used on dice", name] = alarms(x, test.X, test, dice_spots)
    test = m.take(judge_at(m.spot, folds))
    for name, x in learn(dice.take(known(dice.spot, dice_folds)), None, None, seed).items():
        out["learned dice, used on Leduc", name] = alarms(x, test.X, test, spots)
    return out
