"""REHEARSAL, 6-rank Leduc, a game outside the study. If there WERE a bluff signal, would
the main test find it, and how sharp will the final test be?

Plant a signal of known size in the real networks and run the test as planned: learn on
one half of the spots, judge the other. Size is a share of the network's own "bet minus
check" step. The planted direction is a random mix of the network's own steps, so it hides
among natural activity. Last hidden layer, new cards, one split of the spots per try."""
import importlib, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from pokerface.family import build
from pokerface.locked import seal
from pokerface.measure import last_layer, steps_of, usable_hands
from pokerface.mismatch import cross_validated, interval, make_pairs, resample, tally
from pokerface.nets import Ensemble

sys.path.insert(0, str(Path(__file__).parent))
rehearse = importlib.import_module("09_rehearse")
ROOT = Path(__file__).resolve().parents[1]
SIZES, TRIES, LEVEL = (0.0, 0.05, 0.1, 0.15, 0.2, 0.4), 8, 97.5


def one(seed):
    torch.set_num_threads(1)
    f, net = build(rehearse.RANKS), Ensemble.load(rehearse.FOLDER, [seed])
    rows, h = usable_hands(net, f, rehearse.N_U)
    D = steps_of(net, f, rows, rehearse.N_U, last_layer)["last layer"]
    pairs, spots, out = make_pairs(h), np.unique(f.spot), {}
    seen = np.unique(np.concatenate([pairs.up, pairs.down]))
    usual = np.median(np.linalg.norm(D[seen], axis=1))
    rng = np.random.default_rng(seed)
    for k in range(TRIES):
        half = np.isin(h.spot, seal(f, seed=k))  # the same split for every network, as in the final test
        v = (D[seen] - D[seen].mean(0)).T @ rng.normal(size=len(seen))
        v *= usual / np.linalg.norm(v)
        for size in SIZES:
            planted = D + size * np.outer(h.weak, v)
            out[size, k] = tally(cross_validated(planted, h, pairs, pairs, True, half), pairs, spots)
    return out, len(np.unique(pairs.spot))


if __name__ == "__main__":
    t = time.time()
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as pool:
        done = list(pool.map(one, rehearse.SEEDS))
    res = {"level": LEVEL, "tries": TRIES, "planted": {}}
    for size in SIZES:
        tries = [interval(resample([d[size, k] for d, _ in done], reps=2000), LEVEL) for k in range(TRIES)]
        r = {q: float(np.mean([x[q] for x in tries])) for q in ("score", "low", "high")}
        r["found"] = float(np.mean([x["low"] > 0.5 and x["score"] >= 0.55 for x in tries]))
        res["planted"][f"{size:.2f}"] = r
        print(f"planted {100 * size:3.0f}% of the betting step: score {100 * r['score']:3.0f}%, usual interval "
              f"[{100 * r['low']:.0f}, {100 * r['high']:.0f}], found in {100 * r['found']:.0f}% of tries", flush=True)
    # How sharp will the final test be? Scale this game's interval to the sealed spots.
    spots = np.mean([n for _, n in done])
    base = res["planted"]["0.00"]
    half_width = (base["high"] - base["low"]) / 2
    sealed = json.loads((ROOT / "results/07_seal_and_size.json").read_text())
    each = [half_width * np.sqrt(spots / sealed[g]["sealed"]["spots"]) for g in ("leduc5", "leduc8")]
    res["expected"] = {"spots here": spots, "plus or minus here": half_width, "5 ranks": each[0], "8 ranks": each[1],
                       "both games pooled": float(np.hypot(*each) / 2)}
    print("97.5% interval, plus or minus points:", {k: round(100 * v, 1) for k, v in res["expected"].items() if k != "spots here"})
    (ROOT / "results/11_rehearse_planted.json").write_text(json.dumps(res, indent=1))
    print(f"{time.time() - t:.0f}s")
