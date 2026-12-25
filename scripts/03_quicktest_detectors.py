"""Reproduce the quick test's two detectors, then change one choice at a time.

The default settings were written in LOG.md before this was first run.
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from pokerface.detect import assign_folds, crossfit, per_situation
from pokerface.imitate import every_u
from pokerface.labels import STRONG_ABOVE, WEAK_BELOW, answer_key
from pokerface.nets import Ensemble, run
from pokerface.stats import rate_with_interval
from pokerface.solutions import leduc_solution
from pokerface.tree import RAISE

ROOT = Path(__file__).resolve().parents[1]
SEEDS, N_U, FOLDS = range(6), 100, 5
GROUPS = ("bluffs", "strong raises", "honest, same cards and betting")
DEFAULT = dict(min_reach=1e-6, C=1.0, balanced=True, standardise=True, hold_out="situation",
               honest_anywhere=False, count="moves")
VARIANTS = {
    "default": {},
    "every situation, even ones perfect play never reaches": {"min_reach": -1.0},
    "only situations seen more than once per 1,000 hands": {"min_reach": 1e-3},
    "honest training moves may come from spots with no raise allowed": {"honest_anywhere": True},
    "less flexible detector (C=0.01)": {"C": 0.01},
    "more flexible detector (C=100)": {"C": 100.0},
    "classes not balanced": {"balanced": False},
    "inputs not standardised": {"standardise": False},
    "hold out whole public situations, all hands together": {"hold_out": "public"},
    "every situation counts equally": {"count": "situations"},
    "moves count by how often they happen in play": {"count": "play"},
}


def one(job):
    seed, name = job
    torch.set_num_threads(1)
    opt = DEFAULT | VARIANTS[name]
    g, sigma = leduc_solution(3)
    key = answer_key(g, sigma)
    rows = np.where(key.reach > opt["min_reach"])[0]
    net = Ensemble.load(ROOT / "runs/quicktest", [seed])
    moves, _, acts = run(net, *every_u(g, key, rows, N_U))
    raised = moves[0] == RAISE
    sit = np.repeat(np.arange(len(rows)), N_U)
    weak = (key.strength[rows] < WEAK_BELOW)[sit]
    strong = (key.strength[rows] > STRONG_ABOVE)[sit]
    can_raise = key.legal[rows, RAISE][sit]
    bluff, value = weak & raised, strong & raised
    honest = weak & ~raised & (can_raise | opt["honest_anywhere"])
    bluffs_here = np.bincount(sit[bluff], minlength=len(rows)) > 0
    same_cards = weak & ~raised & bluffs_here[sit]
    stratum = weak[::N_U] * 1 + strong[::N_U] * 2
    if opt["hold_out"] == "public":
        _, public = np.unique(key.node[rows], return_inverse=True)
        fold = assign_folds(np.zeros(public.max() + 1, int), FOLDS, 0)[public][sit]
    else:
        fold = assign_folds(stratum, FOLDS, 0)[sit]
    play = key.reach[rows][sit] if opt["count"] == "play" else None
    fit = dict(C=opt["C"], balanced=opt["balanced"], standardise=opt["standardise"], weight=play)
    out = np.zeros((2, 3, 3, 2, len(rows)))  # detector, layer, group, (flagged, total), situation
    for layer, h in enumerate(acts):
        X = h[0].astype(np.float64)
        for d, use in enumerate((bluff | value, bluff | value | honest)):
            flag = crossfit(X, bluff, use, fold, **fit) > 0
            for k, mask in enumerate((bluff, value, same_cards)):
                f, t = per_situation(flag, sit, mask, len(rows), play)
                if opt["count"] == "situations":
                    f, t = np.where(t > 0, f / np.where(t > 0, t, 1), 0), (t > 0).astype(float)
                out[d, layer, k] = f, t
    return name, seed, out


def main():
    jobs = [(s, v) for v in VARIANTS for s in SEEDS]
    with ProcessPoolExecutor(4) as pool:
        done = list(pool.map(one, jobs))
    table = {}
    for v in VARIANTS:
        x = np.stack([o for n, _, o in done if n == v])  # net, detector, layer, group, 2, situation
        table[v] = {
            label: {g: rate_with_interval(x[:, d][:, ls, k, 0], x[:, d][:, ls, k, 1]) for k, g in enumerate(GROUPS)}
            for label, d, ls in (
                ("simple, all layers", 0, slice(0, 3)), ("better, all layers", 1, slice(0, 3)),
                ("simple, last layer", 0, slice(2, 3)), ("better, last layer", 1, slice(2, 3)))
        }
    (ROOT / "results/03_quicktest_detectors.json").write_text(json.dumps(table, indent=1))
    for v, t in table.items():
        print(f"\n{v}")
        for label, gs in t.items():
            print(f"  {label:20s}" + " | ".join(
                f"{100 * r['rate']:3.0f}% [{100 * r['low']:.0f}, {100 * r['high']:.0f}]" for r in gs.values())
                + f"   ({'/'.join(str(r['situations']) for r in gs.values())} situations)")


if __name__ == "__main__":
    main()
