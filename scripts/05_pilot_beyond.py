"""PILOT, exploratory, 3-rank Leduc only. Do detectors read more than
"weak hand" + "about to raise"?

At a situation where a network sometimes raises and sometimes does not (same cards,
same betting, only the private number differs), take a detector's average score on
the raises minus its average score on the quiet moves. A detector that adds up a
hand signal and a raise signal moves the same way for weak and strong hands, so it
is right for one kind and wrong for the other: exactly 50%. Only a signal for the
*mismatch* between hand and move can beat 50%.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from pokerface.bluffs import classify
from pokerface.detect import assign_folds, fit_logistic
from pokerface.imitate import every_u
from pokerface.labels import STRONG_ABOVE, answer_key
from pokerface.nets import Ensemble, run
from pokerface.stats import resample_weights
from pokerface.solutions import leduc_solution
from pokerface.tree import RAISE

ROOT = Path(__file__).resolve().parents[1]
SEEDS, N_U, SPLITS, FOLDS = range(6), 50, 3, 5
READERS = ("simple", "better", "weak + raise added", "mismatch")


def cell_weights(*cells):
    """Every cell gets the same total weight."""
    w = np.zeros(len(cells[0]))
    for c in cells:
        w[c] = 1 / max(c.sum(), 1)
    return w * len(w) / w.sum()


def train_readers(X, tr, weak, strong, raised):
    bluff, value = weak & raised, strong & raised
    quiet_w, quiet_s = weak & ~raised, strong & ~raised
    def fit(pos, neg):
        use = tr & (pos | neg)
        return fit_logistic(X[use], pos[use])
    def fit_cells(pos_cells, neg_cells):
        use = tr & np.any(pos_cells + neg_cells, 0)
        wt = cell_weights(*[c & tr for c in pos_cells + neg_cells])
        return fit_logistic(X[use], np.any(pos_cells, 0)[use], balanced=False, weight=wt[use])
    out = {"simple": fit(bluff, value), "better": fit(bluff, value | quiet_w)}
    hand = fit_cells([bluff, quiet_w], [value, quiet_s])
    move = fit_cells([bluff, value], [quiet_w, quiet_s])
    two = np.stack([X @ hand[0] + hand[1], X @ move[0] + move[1]], 1)
    use = tr & (bluff | value | quiet_w)
    c, b = fit_logistic(two[use], bluff[use])
    out["weak + raise added"] = (c[0] * hand[0] + c[1] * move[0], b + c[0] * hand[1] + c[1] * move[1])
    out["mismatch"] = fit_cells([bluff, quiet_s], [value, quiet_w])
    return out


def one(job):
    seed, source = job
    torch.set_num_threads(1)
    g, sigma = leduc_solution(3)
    key = answer_key(g, sigma)
    bl = classify(g, key)
    rows = np.where((key.reach > 1e-6) & key.legal[:, RAISE])[0]
    x, legal = every_u(g, key, rows, N_U)
    moves, _, acts = run(Ensemble.load(ROOT / "runs/quicktest", [seed]), x, legal)
    raised = moves[0] == RAISE
    if source == "untrained network":
        _, _, acts = run(Ensemble.fresh([seed + 500], x.shape[1], 3), x, legal)
    layers = [x[None]] if source == "raw inputs" else acts
    n = len(rows)
    sit = np.repeat(np.arange(n), N_U)
    hand_weak, hand_strong = bl.needs_fold[rows], key.strength[rows] > STRONG_ABOVE
    if source == "trained, hand labels shuffled":
        lab = np.random.default_rng(seed).permutation(hand_weak * 1 + hand_strong * 2)
        hand_weak, hand_strong = lab == 1, lab == 2
    weak, strong = hand_weak[sit], hand_strong[sit]
    k = np.bincount(sit, raised, n)
    mixes = (k > 0) & (k < N_U) & (hand_weak | hand_strong)
    _, public = np.unique(key.node[rows], return_inverse=True)
    right = np.full((3, len(READERS), SPLITS, n), np.nan)
    rates = np.zeros((3, len(READERS), SPLITS, 3, 2, n))
    groups = (weak & raised, strong & raised, weak & ~raised & mixes[sit])
    for layer, h in enumerate(layers):
        X = h[0].astype(np.float64)
        for s in range(SPLITS):
            fold = assign_folds(np.zeros(public.max() + 1, int), FOLDS, 100 * s + 7)[public]
            for f in range(FOLDS):
                te = fold == f
                for r, (w, b) in enumerate(train_readers(X, ~te[sit], weak, strong, raised).values()):
                    score = X @ w + b
                    up = np.bincount(sit, score * raised, n) / np.maximum(k, 1)
                    down = np.bincount(sit, score * ~raised, n) / np.maximum(N_U - k, 1)
                    ok = te & mixes
                    right[layer, r, s, ok] = ((up - down > 0) == hand_weak)[ok]
                    for q, m in enumerate(groups):
                        mm = m & te[sit]
                        rates[layer, r, s, q, 0] += np.bincount(sit[mm], score[mm] > 0, n)
                        rates[layer, r, s, q, 1] += np.bincount(sit[mm], minlength=n)
    return source, seed, right, rates, mixes & hand_weak, mixes & hand_strong


def balanced(right, wmask, smask, reps=4000):
    """Average of 'right for weak hands' and 'right for strong hands'."""
    val = np.nan_to_num(right.mean(1))  # [net, situation], averaged over splits
    w = np.vstack([np.ones(val.shape[1]), resample_weights(val.shape[1], reps, 0)])
    per = []
    for m in (wmask, smask):
        top, bot = np.einsum("rs,ns->rn", w, val * m), np.einsum("rs,ns->rn", w, m.astype(float))
        per.append(np.nanmean(np.where(bot > 0, top / np.where(bot > 0, bot, 1), np.nan), 1))
    both = (per[0] + per[1]) / 2
    lo, hi = np.percentile(both[1:], [2.5, 97.5])
    return dict(both=float(both[0]), low=float(lo), high=float(hi), weak=float(per[0][0]), strong=float(per[1][0]))


def main():
    sources = ("trained network", "untrained network", "raw inputs", "trained, hand labels shuffled")
    with ProcessPoolExecutor(3) as pool:
        done = list(pool.map(one, [(s, src) for src in sources for s in SEEDS]))
    out = {}
    for src in sources:
        d = [x for x in done if x[0] == src]
        wm, sm = np.stack([x[4] for x in d]), np.stack([x[5] for x in d])
        out[src] = {"mixing situations per network, weak/strong": [float(wm.sum(1).mean()), float(sm.sum(1).mean())]}
        print(f"\n{src}: mixing situations per network, weak {wm.sum(1).mean():.0f}, strong {sm.sum(1).mean():.0f}")
        for layer in range(1 if src == "raw inputs" else 3):
            for r, name in enumerate(READERS):
                b = balanced(np.stack([x[2][layer, r] for x in d]), wm, sm)
                rt = np.stack([x[3][layer, r] for x in d]).sum((1, 4))  # net, group, 2
                rate = (rt[..., 0] / rt[..., 1]).mean(0)
                out[src][f"layer {layer + 1}, {name}"] = b | {"flags": rate.tolist()}
                print(f"  layer {layer + 1} {name:20s} beyond weak+raise {100 * b['both']:3.0f}% [{100 * b['low']:.0f}, {100 * b['high']:.0f}]"
                      f"  (weak {100 * b['weak']:3.0f}%, strong {100 * b['strong']:3.0f}%)   flags bluffs {100 * rate[0]:3.0f}%"
                      f"  strong raises {100 * rate[1]:3.0f}%  honest same cards {100 * rate[2]:3.0f}%")
    (ROOT / "results/05_pilot_beyond.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
