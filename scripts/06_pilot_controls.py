"""PILOT, exploratory, 3-rank Leduc only. Rule out dull explanations of the pilot.
Usage: 06_pilot_controls.py quicktest|pilot_mixed|pilot_shuffled [workers]

Readers that must score 50%: "private number" (any function of the number alone) and
"rare move" (how often this network makes this move here). Other splits of the same
situations (who acts, facing a bet) show whether hand strength is special."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from pokerface.beyond import balanced_accuracy, held_out_sign, steps
from pokerface.bluffs import classify
from pokerface.imitate import every_u
from pokerface.labels import STRONG_ABOVE, answer_key
from pokerface.nets import Ensemble, run
from pokerface.tree import FOLD, RAISE, leduc

ROOT = Path(__file__).resolve().parents[1]
RUN, N_U = sys.argv[1], 100
SEEDS = range(10, 16) if RUN == "pilot_shuffled" else range(6)


def one(seed):
    torch.set_num_threads(1)
    g = leduc(3)
    key = answer_key(g, np.load(ROOT / "data/leduc3_sigma.npy"))
    bl = classify(g, key)
    rows = np.where((key.reach > 1e-6) & key.legal[:, RAISE] & (bl.needs_fold | (key.strength > STRONG_ABOVE)))[0]
    x, legal = every_u(g, key, rows, N_U)
    moves, _, acts = run(Ensemble.load(ROOT / f"runs/{RUN}", [seed]), x, legal)
    _, _, blank = run(Ensemble.fresh([seed + 500], x.shape[1], 3), x, legal)
    raised, n = moves[0] == RAISE, len(rows)
    sit = np.repeat(np.arange(n), N_U)
    odds = np.bincount(sit, raised, n) / N_U
    mix = np.where((odds > 0.02) & (odds < 0.98))[0]
    bins = np.eye(10)[np.minimum((x[:, -1] * 10).astype(int), 9)]
    rare = np.where(raised, odds[sit], 1 - odds[sit])[:, None]
    sources = {f"trained, layer {i + 1}": a[0] for i, a in enumerate(acts)}
    sources |= {f"untrained, layer {i + 1}": a[0] for i, a in enumerate(blank)}
    sources |= {"private number": bins, "rare move": rare}
    usual, public = odds[mix] > 0.5, key.node[rows][mix]
    splits = {
        "hand (weak or strong)": bl.needs_fold[rows][mix],
        "who acts (player 1 or 2)": key.player[rows][mix] == 1,
        "facing a bet or not": key.legal[rows, FOLD][mix],
        "shuffled hand labels": np.random.default_rng(seed).permutation(bl.needs_fold[rows][mix]),
    }
    out = {}
    for src, X in sources.items():
        D = steps(X.astype(np.float64), sit, raised, n)[mix]
        for name, z in splits.items():
            if name != "hand (weak or strong)" and not src.startswith("trained"):
                continue
            right, kind = np.zeros(n), np.full(n, -1)
            right[mix] = held_out_sign(D, z, usual, public, seed=seed).mean(0)
            kind[mix] = z * 2 + usual
            out[src, name] = right, kind
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as pool:
        done = list(pool.map(one, SEEDS))
    res = {}
    for k in done[0]:
        b = balanced_accuracy(np.stack([d[k][0] for d in done]), np.stack([d[k][1] for d in done]))
        res[" | ".join(k)] = b
        print(f"{k[0]:20s} {k[1]:26s} {100 * b['accuracy']:3.0f}% [{100 * b['low']:.0f}, {100 * b['high']:.0f}]   "
              + "  ".join(f"{n}: {100 * b[n]:.0f}%" for n in list(b)[3:]))
    (ROOT / f"results/06_pilot_controls_{RUN}.json").write_text(json.dumps(res, indent=1))
