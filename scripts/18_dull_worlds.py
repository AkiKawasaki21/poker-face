"""Could the output curve alone fool the main test? The output curve says how much a network
wants to bet a hand at every private number. Its shape differs a little between weak and strong
hands, for dull reasons.

Real output curves of all four network types (open half only), but invented activity: a random
mix of units that respond to how often a hand is bet, to the private number, to how steep the
output is and to how sure it ever gets. Nothing in it knows a weak hand from a strong one, so
the test must not say yes. Scored the fair way and the plain way (as planned at STOP 1, with the
controls of that plan). Spots are held back in 5 folds.
    18_dull_worlds.py [studies per type] [workers]"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from pokerface import final
from pokerface.final import DULL, points
from pokerface.measure import look_inside, usable_hands
from pokerface.mismatch import LEVEL, compare, cross_validated, highest_sureness, interval, make_pairs, random_folds, steepness, verdict
from pokerface.moments import hide
from pokerface.report import draws_of
from pokerface.stage3 import ranks_of
from pokerface.study import KINDS, REAL, build, load, sealed_spots

ROOT = Path(__file__).resolve().parents[1]
UNITS, WIDTH, FOLDS, REPS = 96, 64, 5, 1000
SEEN = [n for n in DULL if n != "shuffled labels"]  # the dull readers, all scored on the real curves
PLANNED = [n for n in SEEN if n not in ("highest sureness", "output curve")]  # the controls at STOP 1
nets = {}


def dull_units(h, rng):
    """100 units for each dull fact. Each responds to it with a random slope and threshold."""
    unit = lambda v, slope, shift: np.maximum(v[:, None] * slope * rng.normal(size=100) + shift * rng.normal(size=100), 0)
    even = lambda v: (v - v.mean()) / v.std()

    def readers(who, x, bet, logits, acts):
        b, top = bet[:, None].astype(float), np.log(highest_sureness(h)[who])
        return {"odds": b * unit(h.odds[who], 4, 1), "private number": unit(x[:, -1], 4, 2),
                "steepness": b * unit(even(np.log(steepness(h, who, x[:, -1]) + 1e-3)), 1, 1),
                "sureness, betting": b * unit(even(top[:, 0]), 1, 1), "sureness, checking": b * unit(even(top[:, 1]), 1, 1)}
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
    facts = inside(final.readers_for(h, blank)) | {"output curve": p.curve_up - p.curve_down}
    dull = {}
    for n in SEEN:
        for new in (True, False):
            right = cross_validated(p, facts[n], p, facts[n], new, fold, fold)
            dull |= {("fair", n, new): points(right, p, spots), ("plain", n, new): points(right[:, 0], p, spots)}
    bank = np.hstack([X / np.sqrt((X**2).mean()) for X in inside(dull_units(h, np.random.default_rng([seed, 8]))).values()])
    return kind, name, p, spots, fold, dull, bank


def setup(ready):
    torch.set_num_threads(1)
    for kind, name, *rest in ready:
        nets.setdefault((kind, name), []).append(rest)


def one(job):
    """One study: a new random mix of the units in each network."""
    kind, i = job
    games = []
    for g, name in enumerate(REAL.games):
        games.append([])
        for j, (p, spots, fold, dull, bank) in enumerate(nets[kind, name]):
            rng, T = np.random.default_rng([i, g, j]), dict(dull)
            E = bank[:, rng.choice(bank.shape[1], UNITS, replace=False)] @ rng.normal(size=(UNITS, WIDTH)) / np.sqrt(UNITS)
            E += 0.1 * rng.normal(size=E.shape)
            for new in (True, False):
                right = cross_validated(p, E, p, E, new, fold, fold)
                T |= {("fair", "main", new): points(right, p, spots), ("plain", "main", new): points(right[:, 0], p, spots)}
            games[-1].append(T)
    d, out = {key: draws_of(games, key, REPS) for key in games[0][0]}, {}
    for how, controls in (("fair", SEEN), ("plain", PLANNED)):
        (new, spots), familiar = d[how, "main", True], d[how, "main", False][0]
        out[how] = {"new cards": interval(new, LEVEL), "familiar cards": interval(familiar, LEVEL),
                    "verdict": verdict(new, familiar, *([d[how, n, k][0] for n in controls] for k in (True, False)), sum(spots)),
                    "without controls": verdict(new, familiar, [], [], sum(spots))}
    return out


if __name__ == "__main__":
    t, n = time.time(), int(sys.argv[1]) if len(sys.argv) > 1 else 40
    workers, res = int(sys.argv[2]) if len(sys.argv) > 2 else 3, {"studies per type": n, "types": {}}
    with ProcessPoolExecutor(workers) as pool:
        ready = list(pool.map(prepare, [(k, name, s) for k in KINDS for name in REAL.games for s in REAL.seeds]))
    with ProcessPoolExecutor(workers, initializer=setup, initargs=(ready,)) as pool:
        done = list(pool.map(one, [(k, i) for k in KINDS for i in range(n)]))
    for a, kind in enumerate(KINDS):
        for how in ("plain", "fair"):
            mine = [d[how] for d in done[a * n : (a + 1) * n]]
            count = lambda key: {v: sum(d[key] == v for d in mine) for v in sorted({d[key] for d in mine})}
            mean = lambda cards: {k: float(np.mean([d[cards][k] for d in mine])) for k in ("score", "low", "high")}
            r = {"new cards": mean("new cards"), "familiar cards": mean("familiar cards"), "verdicts": count("verdict"), "verdicts without controls": count("without controls")}
            res["types"].setdefault(kind, {})[f"{how} scoring"] = r
            show = lambda x: f"{100 * x['score']:.0f}% [{100 * x['low']:.0f}, {100 * x['high']:.0f}]"
            print(f"curves of type {kind}, {how:5s} scoring: new cards {show(r['new cards'])}, familiar {show(r['familiar cards'])}   {r['verdicts']}   without controls {r['verdicts without controls']}")
    (ROOT / "results/18_dull_worlds.json").write_text(json.dumps(res, indent=1))
    print(f"{time.time() - t:.0f}s")
