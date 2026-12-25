"""PILOT, exploratory, 3-rank Leduc only. Is there a signal for the mismatch between
hand and move, once every dull explanation is ruled out?
Usage: 06_pilot_controls.py quicktest|pilot_mixed|pilot_shuffled [workers]

Weak and strong hands are compared only at equal raise odds. These must score 50%:
"private number" (any function of the number alone), "raise odds" (any function of how
often this network raises here), "untrained" and "shuffled hand labels". The splits
"who acts" and "facing a bet" show whether hand strength is special."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from pokerface.old_pilot import held_out_sign, matched_draws, odds_bin, steps, summary, tipping_steps
from pokerface.bluffs import classify
from pokerface.imitate import every_u
from pokerface.labels import STRONG_ABOVE, answer_key
from pokerface.nets import Ensemble, run
from pokerface.solutions import leduc_solution
from pokerface.tree import FOLD, RAISE

ROOT = Path(__file__).resolve().parents[1]
RUN, N_U, WINDOW = sys.argv[1], 500, 5
SEEDS = range(10, 16) if RUN == "pilot_shuffled" else range(6)
HAND = "hand (weak or strong)"


def one(seed):
    torch.set_num_threads(1)
    g, sigma = leduc_solution(3)
    key = answer_key(g, sigma)
    bl = classify(g, key)
    p = key.prob[:, RAISE]
    rows = np.where((key.reach > 1e-6) & (p > 0.005) & (p < 0.995) & (bl.needs_fold | (key.strength > STRONG_ABOVE)))[0]
    x, legal = every_u(g, key, rows, N_U)
    moves, _, acts = run(Ensemble.load(ROOT / f"runs/{RUN}", [seed]), x, legal)
    _, _, blank = run(Ensemble.fresh([seed + 500], x.shape[1], 3), x, legal)
    raised, n = moves[0] == RAISE, len(rows)
    sit = np.repeat(np.arange(n), N_U)
    odds = np.bincount(sit, raised, n) / N_U
    mix = np.where((odds > 0.02) & (odds < 0.98))[0]
    bins, weak = odds_bin(odds), bl.needs_fold[rows]
    number = np.eye(10)[np.minimum((x[:, -1] * 10).astype(int), 9)]
    sources = {f"trained, layer {i + 1}": a[0] for i, a in enumerate(acts)}
    sources |= {f"untrained, layer {i + 1}": a[0] for i, a in enumerate(blank)}
    sources |= {"private number": number}
    splits = {HAND: weak, "who acts (player 1 or 2)": key.player[rows] == 1, "facing a bet or not": key.legal[rows, FOLD],
              "shuffled hand labels": np.random.default_rng(seed).permutation(weak)}
    out = {}

    def record(name, D, z, alpha=1.0):
        right, use = np.zeros(n), np.zeros(n, bool)
        right[mix] = held_out_sign(D[mix], z[mix], bins[mix], key.node[rows][mix], alpha=alpha, seed=seed).mean(0)
        use[mix] = True
        out[name] = right, z, bins, use

    for src, X in sources.items():
        X = X.astype(np.float64)
        whole = steps(X, sit, raised, n)
        tip = tipping_steps(X, sit, raised, n, N_U, WINDOW)
        record((src, HAND, "whole step"), whole, weak)
        record((src, HAND, "tipping step"), tip, weak)
        if src == "trained, layer 3":
            for a in (10.0, 100.0):
                record((src, HAND, f"whole step, alpha {a:.0f}"), whole, weak, a)
                record((src, HAND, f"tipping step, alpha {a:.0f}"), tip, weak, a)
        if src.startswith("trained"):
            for name, z in splits.items():
                if name != HAND:
                    record((src, name, "whole step"), whole, z)
    record(("raise odds", HAND, "bins"), np.eye(5)[bins], weak)
    return out, key.node[rows]


if __name__ == "__main__":
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as pool:
        done = list(pool.map(one, SEEDS))
    res, keep = {}, {}
    for k in done[0][0]:
        cols = [np.stack([d[0][k][i] for d in done]) for i in range(4)]
        draws = matched_draws(*cols, public=done[0][1])
        res[" | ".join(k)] = b = summary(draws)
        keep[" | ".join(k)] = draws
        print(f"{k[0]:20s} {k[1]:26s} {k[2]:26s} {100 * b['accuracy']:3.0f}% [{100 * b['low']:.0f}, {100 * b['high']:.0f}]"
              f"   {b['networks_above_half']}/{b['networks']} networks above half")
    (ROOT / f"results/06_pilot_controls_{RUN}.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(ROOT / f"runs/06_draws_{RUN}.npz", **keep)
