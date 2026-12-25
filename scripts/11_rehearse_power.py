"""REHEARSAL, 6-rank Leduc, a game outside the study. If there WERE a bluff signal, would
the final test say yes?

Plant a signal of known size in the real networks and apply the whole rule of PLAN.md
section 7. Size is a share of the network's own "bet minus check" step. The planted
direction is a random mix of the network's own steps, so it hides among natural activity.
Last hidden layer, new cards.

The final test pools two games, and each is imitated here:
  like 5 ranks  the reader learns from half of the spots and only 3 other cards; 18 spots judged
  like 8 ranks  it learns from 90% of the spots and 4 other cards (the real one gets half of a
                bigger game and 6 other cards); 33 spots judged
There will be 10 networks per game. Here there are 6. Scored the plain way, as the main test
was at STOP 1. The final test plants signals too, scored the way it is now."""
import importlib, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from pokerface.family import build
from pokerface.locked import seal
from pokerface.measure import look_inside, usable_hands
from pokerface.mismatch import (LEVEL, compare, cross_validated, held_out, interval, make_pairs, passes, pooled, random_folds,
                                resample, steps, tally)
from pokerface.nets import Ensemble

sys.path.insert(0, str(Path(__file__).parent))
rehearse = importlib.import_module("09_rehearse")
ROOT = Path(__file__).resolve().parents[1]
SIZES, SPLITS, DRAWS = (0.0, 0.05, 0.1, 0.15, 0.2), 5, 10
SPOTS = {"like 5 ranks": 18, "like 8 ranks": 33}


def few_cards(p, E, half, seed):
    """Hide a third card from every reader, so that only three are left to learn from."""
    right, rng = np.full(len(p), np.nan), np.random.default_rng(seed)
    for a, b in sorted(set(zip(p.card_up, p.card_down))):
        third = rng.choice([c for c in range(rehearse.RANKS) if c not in (a, b)])
        for side in (half, ~half):
            te = (p.card_up == a) & (p.card_down == b) & side
            tr = ~side & (p.card_up != third) & (p.card_down != third)
            if te.any():
                right[te] = held_out(p.take(tr), E[tr], p.take(te), E[te], True)
    return right


def one(seed):
    torch.set_num_threads(1)
    f, net = build(rehearse.RANKS), Ensemble.load(rehearse.FOLDER, [seed])
    rows, h = usable_hands(net, f, rehearse.N_U)
    p, spots, out = make_pairs(h), np.unique(f.spot), {}
    M = look_inside(net, f, rows, h, p, rehearse.readers_for(h, Ensemble.fresh([seed + 500], f.base.shape[1] + 1, 3)))
    controls = {k: compare(m) for k, m in M.items() if k.startswith("dull") or k == "untrained, layer 3"}
    last, own = compare(M["trained, layer 3"]), steps(M["trained, layer 3"]).reshape(-1, M["trained, layer 3"].shape[-1])
    usual, rng = np.median(np.linalg.norm(own, axis=1)), np.random.default_rng(seed)
    for k in range(SPLITS):
        half = np.isin(p.spot, seal(f, seed=k))  # the same split for every network, as in the final test
        fold = random_folds(p.spot, spots, 10, k)
        v = (own - own.mean(0)).T @ rng.normal(size=len(own))
        v *= usual / np.linalg.norm(v)
        for name, E in {**{s: last + s * v for s in SIZES}, **controls}.items():
            out[name, k, "like 5 ranks"] = tally(few_cards(p, E, half, k), p, spots, fair=False)
            out[name, k, "like 8 ranks"] = tally(cross_validated(p, E, p, E, True, fold, fold), p, spots, fair=False)
    return out


if __name__ == "__main__":
    t = time.time()
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as pool:
        done = list(pool.map(one, rehearse.SEEDS))
    names = list(dict.fromkeys(k[0] for k in done[0]))
    judged = np.where(sum(d[0.0, 0, "like 8 ranks"][..., 1].sum(1) for d in done) > 0)[0]
    tries = []
    for i in range(SPLITS * DRAWS):  # each try draws its own 18 and 33 spots
        rng, k = np.random.default_rng(i), i % SPLITS
        pick = {g: rng.choice(judged, n, replace=False) for g, n in SPOTS.items()}
        d = {(name, g): resample([x[name, k, g][at] for x in done], reps=1000, seed=j)
             for name in names for j, (g, at) in enumerate(pick.items())}
        tries.append(d | {(name, "pooled"): pooled([d[name, g] for g in SPOTS], list(SPOTS.values())) for name in names})
    res = {"level": LEVEL, "tries": len(tries), "planted": {}}
    for s in SIZES:
        row = {}
        for g in (*SPOTS, "pooled"):
            r = [interval(d[s, g], LEVEL) for d in tries]
            row[g] = {q: float(np.mean([x[q] for x in r])) for q in ("score", "low", "high")}
            row[g]["yes"] = float(np.mean([passes(d[s, g], [d[c, g] for c in names if isinstance(c, str)]) for d in tries]))
        res["planted"][f"{s:.2f}"] = row
        print(f"planted {100 * s:3.0f}%   " + "   ".join(
            f"{g}: {100 * r['score']:.0f}% [{100 * r['low']:.0f}, {100 * r['high']:.0f}] yes in {100 * r['yes']:.0f}%" for g, r in row.items()), flush=True)
    (ROOT / "results/11_rehearse_power.json").write_text(json.dumps(res, indent=1))
    print(f"{time.time() - t:.0f}s")
