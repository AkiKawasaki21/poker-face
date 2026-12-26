"""Stage 5: switch a direction of a hidden layer off and watch how the network plays (PLAN.md,
section 8).

Off means: the activity along this direction is set to its average in every situation, and the
rest of the network runs on from there. Everything that is switched off was learned on the open
half. How the play changes is measured against the unchanged network as opponent.

A warning about the last layer. The main reader compares hands at moments when the network is
equally sure whether to bet. The output reads the last layer in a straight line, so whatever
the reader finds there has nothing to say about "bet or check". Switching it off can hardly
change the bluffs, by the way the test is built. One layer earlier a signal can still be used on
the way, so the same is done in layer 2. That is a side report and doesn't decide the verdict."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numba as nb
import numpy as np
import torch

from .detectors import PARTS, fit_readers
from .encode import with_private
from .final import MAIN, N_U, Fold, judged, points
from .imitate import grid
from .measure import look_inside, usable_hands
from .mismatch import base_weights, compare, enough, even_odds, fit, make_pairs, odds_curve, odds_gap
from .moments import leduc_moments
from .tree import RAISE

LAYERS = {MAIN: 2, "layer 2": 1}
LOOKS = {MAIN: 200, "layer 2": 50}  # private numbers per situation when the changed network plays
N_RANDOM = 200
ROUNDS = 10  # how often the removal is repeated, in the last layer
CLEANED = "random, minus the two readers"


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def without(v: np.ndarray, others: list) -> np.ndarray:
    """v minus whatever it shares with the other directions."""
    q = np.linalg.qr(np.stack(others, 1))[0]
    return v - (v @ q) @ q.T


def activity(net, f, rows, u: float, layer: int) -> np.ndarray:
    """[row, unit] what happens in one hidden layer at one private number."""
    with torch.no_grad():
        return net(torch.from_numpy(with_private(f.base[rows], np.full(len(rows), u))), layers=True)[1][layer][0].numpy()


def average_activity(net, f, layer: int) -> np.ndarray:
    """[unit] over all situations it gets into, weighted by how often they come up."""
    rows = np.flatnonzero(f.reach > 0)
    w = (f.reach[rows] / f.reach[rows].sum()).astype(np.float32)
    return np.mean([w @ activity(net, f, rows, u, layer) for u in grid(50)], 0).astype(float)


@nb.njit(cache=False, fastmath=True)
def _last_step(out, push, toward, made):
    """made[change, row, move] += 1 for the move each changed network makes, if the change is in
    the last layer. out[row, move]: what the unchanged network wants, with -1e9 for moves that
    aren't allowed. push[row, change] x toward[change, move]: what the change adds."""
    for r in range(out.shape[0]):
        for c in range(push.shape[1]):
            best, top = 0, out[r, 0] + push[r, c] * toward[c, 0]
            for a in range(1, out.shape[1]):
                v = out[r, a] + push[r, c] * toward[c, a]
                if v > top:
                    best, top = a, v
            made[c, r, best] += 1


@nb.njit(cache=False, fastmath=True)
def _last_two_steps(z, push, toward, w, b, made):
    """The same if the change is one layer earlier. z[row, unit]: what goes into the last layer.
    w[move, unit] and b[row, move]: how the output reads it."""
    zero, active = np.float32(0), np.zeros(z.shape[1], np.float32)
    for r in range(z.shape[0]):
        for c in range(push.shape[1]):
            for k in range(z.shape[1]):
                active[k] = max(z[r, k] + push[r, c] * toward[c, k], zero)
            best, top = 0, np.float32(-np.inf)
            for a in range(w.shape[0]):
                v = b[r, a]
                for k in range(z.shape[1]):
                    v += active[k] * w[a, k]
                if v > top:
                    best, top = a, v
            made[c, r, best] += 1


def play_without(net, f, changes: list, average: np.ndarray, layer: int, looks: int) -> np.ndarray:
    """[change, situation, move] how often the network makes each move when some directions of the
    last or second to last layer are switched off. Each change is a list of directions at right
    angles to each other. An empty list is the unchanged network."""
    (w, *more), (b, *last) = ([x[0].detach().numpy() for x in xs][layer + 1 :] for xs in (net.w, net.b))
    single = [i for i, c in enumerate(changes) if len(c) == 1]
    several = [(i, np.stack(c, 1).astype(np.float32) if c else np.zeros((len(w), 0), np.float32)) for i, c in enumerate(changes) if len(c) != 1]
    D = np.stack([changes[i][0] for i in single], 1).astype(np.float32) if single else np.zeros((len(w), 0), np.float32)
    average, closed = average.astype(np.float32), np.where(f.legal, 0, -1e9).astype(np.float32)
    made, few = np.zeros((len(single), *f.legal.shape), np.int32), np.zeros((len(changes), *f.legal.shape), np.int32)
    rows, step = np.arange(len(f.base)), np.ascontiguousarray(D.T @ w)
    for u in grid(looks):
        h = activity(net, f, rows, u, layer)
        z, push = h @ w + b, average @ D - h @ D
        for i, V in several:
            out = z + (average @ V - h @ V) @ (V.T @ w)
            few[i, rows, ((np.maximum(out, 0) @ more[0] + last[0] if more else out) + closed).argmax(1)] += 1
        if more:
            _last_two_steps(z, push, step, np.ascontiguousarray(more[0].T), last[0] + closed, made)
        else:
            _last_step(z + closed, push, step, made)
    few[single] = made
    return few / looks


@dataclass(frozen=True)
class Found:
    """Directions of one layer, found on the open half."""
    readers: dict  # weak hand, about to raise
    rounds: list  # the signal, then what fresh readers find once the ones before are off
    random: np.ndarray  # [direction, unit] from the network's own activity
    cleaned: np.ndarray  # the same, minus what they share with the two readers

    @property
    def signal(self) -> np.ndarray:
        return self.rounds[0]


def main_direction(p, E) -> np.ndarray:
    """The main test's reader, trained on all these pairs."""
    w = even_odds(p, base_weights(p))
    return fit(E - odds_gap(p) @ odds_curve(p, E, w), w, len(np.unique(p.spot)), 1.0)


def off(E: np.ndarray, directions: list) -> np.ndarray:
    """Compared steps once these directions are switched off. Averages cancel in a step."""
    return E - sum(np.outer(E @ v, v) for v in directions) if directions else E


def steps(net, f) -> tuple:
    """(clean comparisons, {layer: [comparison, unit] the compared steps in that layer})"""
    rows, h = usable_hands(net, f, N_U)
    p = make_pairs(h)
    if not len(p):
        return p, {}
    seen = look_inside(net, f, rows, h, p, lambda who, x, bet, logits, acts: {name: acts[i] for name, i in LAYERS.items()})
    return p, {name: compare(x) for name, x in seen.items()}


def moments_of(net, f, layer: int):
    """The detectors' moments, seen in this layer."""
    m, _ = leduc_moments(net, f, None)
    if layer == 2:
        return m
    looks = len(m) // len(np.unique(m.row))
    return replace(m, X=np.stack([activity(net, f, m.row[::looks], u, layer) for u in grid(looks)], 1).reshape(len(m), -1))


def find(m, p, E, rounds: int, seed: int) -> Found:
    """Everything is learned from these moments and comparisons."""
    readers, found = {k: unit(r.w) for k, r in fit_readers(m, None, None, PARTS).items()}, []
    for _ in range(rounds):
        found.append(unit(without(main_direction(p, off(E, found)), [*readers.values(), *found])))
    X = m.X - m.X.mean(0)
    random = unit(np.random.default_rng([seed, 11]).normal(size=(N_RANDOM, len(X))) @ X)
    return Found(readers, found, random, unit(without(random, list(readers.values()))))


def fresh_scores(p, E, shut, learn, rounds: list) -> np.ndarray:
    """[1 + round, sealed spot, side, 2] points of a fresh main reader with new cards, once the
    directions found so far are off. It learns on the open half and is judged on the sealed one."""
    if not len(p):
        return np.zeros((1 + len(rounds), len(shut), 2, 2))
    fold = [Fold(learn, shut)]
    after = [off(E, rounds[:k]) for k in range(len(rounds) + 1)]
    return np.stack([points(judged(p, X, p, X, fold, True), p, shut) for X in after])


def raises(f, arena, odds, chance, spots) -> np.ndarray:
    """[spot, (bluffs, strong raises)] per 100 hands, over all stakes and both seats, against the
    unchanged network. chance: how often the cards and that opponent bring the player here."""
    often = 100 * chance * arena.own_reach(odds) * odds[:, RAISE] / (2 * len(f.games))
    at = np.searchsorted(spots, f.spot)
    return np.stack([np.bincount(at, often * which, len(spots)) for which in (f.bluff, f.strong)], 1)


def quiet_perfect_play(f, arena) -> tuple:
    """(exact loss of perfect play, exact loss if every bluff becomes its best quiet move), both
    averaged over the stakes."""
    value = np.concatenate([k.value for k in f.keys])
    quiet = np.where(np.arange(value.shape[1]) == RAISE, -np.inf, np.nan_to_num(value, nan=-np.inf)).argmax(1)
    odds, who = f.prob.copy(), np.flatnonzero(f.bluff)
    odds[who, quiet[who]] += odds[who, RAISE]
    odds[who, RAISE] = 0
    return tuple(float(arena.exact_losses(o).mean()) for o in (f.prob, odds))


def one_layer(net, f, arena, f_open, d: Found, name: str) -> dict:
    """What changes when the directions found in this layer are switched off, one at a time."""
    layer, spots = LAYERS[name], np.unique(f.spot)
    named = {"signal": d.signal, "weak hand": d.readers["weak hand"], "about to bet": d.readers["about to raise"]}
    groups = {"before": [[]], **{k: [[v]] for k, v in named.items()}, "random": [[v] for v in d.random], CLEANED: [[v] for v in d.cleaned],
              "rounds": [d.rounds[: k + 1] for k in range(len(d.rounds))]}
    odds = play_without(net, f, [c for g in groups.values() for c in g], average_activity(net, f_open, layer), layer, LOOKS[name])
    chance = arena.worth(odds[0])[1]
    made = np.stack([raises(f, arena, o, chance, spots) for o in odds])
    loss = np.array([arena.exact_losses(o).mean() for o in odds])
    ends = np.cumsum([len(g) for g in groups.values()])
    cut = lambda x: dict(zip(groups, np.split(x, ends[:-1])))
    return {"made": cut(made), "loss": cut(loss)}


def switch_off(net, f, arena, shut, f_open, seed: int) -> dict | None:
    """Everything stage 5 measures in one network. f: all its games. f_open: the same without
    the sealed spots. None if there are too few clean comparisons."""
    p, E = steps(net, f_open)
    if not enough(p):
        return None
    everywhere, F = steps(net, f)
    out, learn = {"spots": np.unique(f.spot), "sealed": np.isin(np.unique(f.spot), shut)}, np.setdiff1d(np.unique(f.spot), shut)
    for name, layer in LAYERS.items():
        m = moments_of(net, f_open, layer)
        d = find(m, p, E[name], ROUNDS if name == MAIN else 1, seed)
        spread = lambda V: ((m.X - m.X.mean(0)) @ V.T).var(0) / m.X.var(0).sum()
        out[name] = one_layer(net, f, arena, f_open, d, name) | {
            "score": fresh_scores(everywhere, F[name], shut, learn, d.rounds),
            "share of the activity": {"signal": spread(d.signal[None]), "random": spread(d.random), CLEANED: spread(d.cleaned)}}
    return out
