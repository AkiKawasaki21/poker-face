"""Could the output curve alone fool the main test? The output curve says how much a network
wants to bet a hand at every private number. Its shape differs a little between weak and strong
hands, for dull reasons.

Real output curves of all four network types (open half only), but invented activity: a random
mix of units that know nothing of weak or strong, so the test must not say yes. Two worlds:

  known facts   units respond to how often a hand is bet, to the private number, to how steep the
                output is and to how sure it ever gets
  whole curve   units respond to everything about the curve except where on the line of private
                numbers it sits: 20 levels of sureness and 20 levels of steepness. The weights only
                know six facts, so this shows whether anything gets past them.

Scored the fair way and the plain way (as planned at STOP 1, with the controls of that plan).
Spots are held back in 5 folds.
    18_dull_worlds.py [studies per type and world] [workers]"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from pokerface import final
from pokerface.final import DULL, points
from pokerface.measure import look_inside, usable_hands
from pokerface.mismatch import (LEVEL, compare, cross_validated, curve_in_detail, highest_sureness, interval, make_pairs,
                                random_folds, steepness, verdict, worth)
from pokerface.moments import hide
from pokerface.report import PLANNED, draws_of
from pokerface.stage3 import ranks_of
from pokerface.study import KINDS, REAL, build, load, sealed_spots

ROOT = Path(__file__).resolve().parents[1]
UNITS, WIDTH, FOLDS, REPS, WORLDS = 96, 64, 5, 1000, ("known facts", "whole curve")
SEEN = [n for n in DULL if n != "shuffled labels"]  # the dull readers, all scored on the real curves
nets = {}


def whole_curve(h) -> np.ndarray:
    """[hand, 40] every hand's output curve, sorted: how sure at 20 levels, how steep at 20 levels.
    Sorting drops where on the line the moves sit, which is a coin flip in the copies."""
    usual, every = np.median(np.abs(h.margin)), slice(10, None, 20)
    sure, steep = np.sort(h.margin, 1)[:, every] / usual, np.sort(np.abs(np.diff(h.margin, axis=1)), 1)[:, every] * h.margin.shape[1] / usual
    X = np.hstack([sure, np.log(steep + 1e-3)])
    return (X - X.mean(0)) / X.std(0)


def dull_units(h, rng):
    """100 units for each dull fact. Each responds to it with a random slope and threshold.
    The last 200 respond to a random mix of everything in `whole_curve`."""
    unit = lambda v, slope, shift: np.maximum(v[:, None] * slope * rng.normal(size=100) + shift * rng.normal(size=100), 0)
    even = lambda v: (v - v.mean()) / v.std()

    def readers(who, x, bet, logits, acts):
        b, top = bet[:, None].astype(float), np.log(highest_sureness(h)[who])
        return {"odds": b * unit(h.odds[who], 4, 1), "private number": unit(x[:, -1], 4, 2),
                "steepness": b * unit(even(np.log(steepness(h, who, x[:, -1]) + 1e-3)), 1, 1),
                "sureness, betting": b * unit(even(top[:, 0]), 1, 1), "sureness, checking": b * unit(even(top[:, 1]), 1, 1),
                "whole curve": b * whole[who]}
    X = whole_curve(h)
    X = X @ rng.normal(size=(X.shape[1], 200))
    whole = np.maximum(X / X.std(0) + rng.normal(size=200), 0)
    return readers


def prepare(job):
    """What the studies need from one real network: its pairs, the invented units at the chosen
    moments, and the points of every dull reader."""
    torch.set_num_threads(1)
    kind, name, seed = job
    net, blank, f = load(kind, name, seed)
    f = hide(f, sealed_spots(REAL, build(ranks_of(name)), name))
    rows, h = usable_hands(net, f, final.N_U)
    p, spots = make_pairs(h), np.unique(f.spot)
    fold = random_folds(p.spot, spots, FOLDS, 0)
    inside = lambda readers: {k: compare(M) for k, M in look_inside(net, f, rows, h, p, readers).items()}
    facts = inside(final.readers_for(h, blank)) | {"output curve": p.curve_up - p.curve_down, "output curve in detail": curve_in_detail(p)}
    dull, cost = {}, worth(np.ones(len(p)), p)
    for n in SEEN:
        for new in (True, False):
            right = cross_validated(p, facts[n], p, facts[n], new, fold, fold)
            dull |= {("fair", n, new): points(right, p, spots), ("plain", n, new): points(right, p, spots, fair=False)}
    units = {k: X / np.sqrt((X**2).mean()) for k, X in inside(dull_units(h, np.random.default_rng([seed, 8]))).items()}
    bank = {"whole curve": np.hstack([units[k] for k in ("odds", "private number", "whole curve")]),
            "known facts": np.hstack([X for k, X in units.items() if k != "whole curve"])}
    return kind, name, p, spots, fold, dull, bank, cost


def setup(ready):
    torch.set_num_threads(1)
    for kind, name, *rest in ready:
        nets.setdefault((kind, name), []).append(rest)


def one(job):
    """One study: a new random mix of the units in each network."""
    kind, world, i = job
    games = []
    for g, name in enumerate(REAL.games):
        games.append([])
        for j, (p, spots, fold, dull, bank, _) in enumerate(nets[kind, name]):
            rng, T, X = np.random.default_rng([i, g, j]), dict(dull), bank[world]
            E = X[:, rng.choice(X.shape[1], UNITS, replace=False)] @ rng.normal(size=(UNITS, WIDTH)) / np.sqrt(UNITS)
            E += 0.1 * rng.normal(size=E.shape)
            for new in (True, False):
                right = cross_validated(p, E, p, E, new, fold, fold)
                T |= {("fair", "main", new): points(right, p, spots), ("plain", "main", new): points(right, p, spots, fair=False)}
            games[-1].append(T)
    d, out = {key: draws_of(games, key, REPS) for key in games[0][0]}, {}
    before, after = np.array([np.sum([rest[-1] for rest in nets[kind, name]], 0) for name in REAL.games]).T
    for how, controls in (("fair", SEEN), ("plain", [n for n in PLANNED if n in SEEN])):
        (new, spots), familiar = d[how, "main", True], d[how, "main", False][0]
        out[how] = {"new cards": interval(new, LEVEL), "familiar cards": interval(familiar, LEVEL),
                    "verdict": verdict(new, familiar, *([d[how, n, k][0] for n in controls] for k in (True, False)), sum(spots), (after / before).min() if how == "fair" else 1.0),
                    "without controls": verdict(new, familiar, [], [], sum(spots))}
    return out


if __name__ == "__main__":
    t, n = time.time(), int(sys.argv[1]) if len(sys.argv) > 1 else 40
    workers, res = int(sys.argv[2]) if len(sys.argv) > 2 else 3, {"studies per type and world": n, "types": {}}
    with ProcessPoolExecutor(workers) as pool:
        ready = list(pool.map(prepare, [(k, name, s) for k in KINDS for name in REAL.games for s in REAL.seeds]))
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(ready,)) as pool:
        done = list(pool.map(one, [(k, w, i) for k in KINDS for w in WORLDS for i in range(n)]))
    for a, (kind, world) in enumerate((k, w) for k in KINDS for w in WORLDS):
        for how in ("plain", "fair"):
            mine = [d[how] for d in done[a * n : (a + 1) * n]]
            count = lambda key: {v: sum(d[key] == v for d in mine) for v in sorted({d[key] for d in mine})}
            mean = lambda cards: {k: float(np.mean([d[cards][k] for d in mine])) for k in ("score", "low", "high")}
            r = {"new cards": mean("new cards"), "familiar cards": mean("familiar cards"), "verdicts": count("verdict"), "verdicts without controls": count("without controls")}
            res["types"].setdefault(kind, {}).setdefault(world, {})[f"{how} scoring"] = r
            show = lambda x: f"{100 * x['score']:.0f}% [{100 * x['low']:.0f}, {100 * x['high']:.0f}]"
            print(f"curves of type {kind}, {world}, {how:5s} scoring: new cards {show(r['new cards'])}, familiar {show(r['familiar cards'])}   {r['verdicts']}   without controls {r['verdicts without controls']}")
    (ROOT / "results/18_dull_worlds.json").write_text(json.dumps(res, indent=1))
    print(f"{time.time() - t:.0f}s")
