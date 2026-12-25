"""REHEARSAL, 6-rank Leduc, a game outside the study. What do the quick test's two
detectors read? Their usual checks, then the main test applied to each detector's own
direction. Last hidden layer. Everything is measured on spots the detector never saw."""
import importlib, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from pokerface.detect import assign_folds, fit_logistic
from pokerface.family import build
from pokerface.mismatch import interval, judge, make_pairs, resample, steps, tally
from pokerface.nets import Ensemble
from pokerface.stats import rate_with_interval
from pokerface.tree import FOLD, RAISE

sys.path.insert(0, str(Path(__file__).parent))
rehearse = importlib.import_module("09_rehearse")
ROOT = Path(__file__).resolve().parents[1]
FOLDS, N_FIT = 5, 24
GROUPS = ("bluffs", "strong raises", "honest, same cards")


def one(seed):
    torch.set_num_threads(1)
    f = build(rehearse.RANKS)
    net = Ensemble.load(rehearse.FOLDER, [seed])
    rows = np.where(f.legal[:, RAISE] & (f.reach > 1e-6) & (f.bluff | f.strong))[0]
    _, moves, _, acts = rehearse.play(net, f, rows, N_FIT)
    X, raised, row = acts[2][0].astype(np.float64), moves[0] == RAISE, np.repeat(np.arange(len(rows)), N_FIT)
    weak, strong = f.bluff[rows][row], f.strong[rows][row]
    bluffs_here = np.bincount(row, raised & weak, len(rows)) > 0
    groups = (weak & raised, strong & raised, weak & ~raised & bluffs_here[row])
    p_bet = f.prob[:, RAISE]
    use = np.where(~f.legal[:, FOLD] & (f.reach > 1e-6) & (p_bet > 0.005) & (p_bet < 0.995) & (f.bluff | f.strong))[0]
    _, m2, _, a2 = rehearse.play(net, f, use, rehearse.N_U)
    r2, bet = np.repeat(np.arange(len(use)), rehearse.N_U), m2[0] == RAISE
    D = steps(a2[2][0].astype(np.float64), r2, bet, len(use))
    pairs = make_pairs(f.bluff[use], f.strong[use], f.hand[use], f.table[use], f.spot[use], np.bincount(r2, bet, len(use)) / rehearse.N_U)
    spots = np.unique(f.spot)
    fold = assign_folds(np.zeros(len(spots), int), FOLDS, seed)
    of_row, of_pair = np.searchsorted(spots, f.spot[rows]), np.searchsorted(spots, pairs.spot)
    out = {}
    for name, train in (("simple", groups[0] | groups[1]), ("better", (weak | strong) & (raised | weak))):
        flagged, right = np.zeros((3, 2, len(spots))), np.full(len(pairs), np.nan)
        rises = np.zeros((2, 2, len(spots)))  # does the alarm go up when betting? weak hands, strong hands
        for k in range(FOLDS):
            te = fold[of_row][row] == k
            w, b = fit_logistic(X[train & ~te], groups[0][train & ~te])
            score = X @ w + b
            for g, mask in enumerate(groups):
                mm = mask & te
                flagged[g, 0] += np.bincount(of_row[row[mm]], score[mm] > 0, len(spots))
                flagged[g, 1] += np.bincount(of_row[row[mm]], minlength=len(spots))
            tp = fold[of_pair] == k
            right[tp] = judge(D[pairs.up[tp]] - D[pairs.down[tp]], w)
            for s, side in enumerate((pairs.up, pairs.down)):
                hands = np.unique(side[tp])
                at = np.searchsorted(spots, f.spot[use][hands])
                rises[s, 0] += np.bincount(at, D[hands] @ w > 0, len(spots))
                rises[s, 1] += np.bincount(at, minlength=len(spots))
        out[name] = flagged, tally(right, pairs, spots), rises
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as pool:
        done = list(pool.map(one, rehearse.SEEDS))
    res = {}
    show = lambda r, k="rate": f"{100 * r[k]:.0f}% [{100 * r['low']:.0f}, {100 * r['high']:.0f}]"
    for name in ("simple", "better"):
        fl = np.stack([d[name][0] for d in done])
        up = np.stack([d[name][2] for d in done])
        res[name] = {g: rate_with_interval(fl[:, i, 0], fl[:, i, 1]) for i, g in enumerate(GROUPS)}
        res[name]["main test, familiar cards"] = interval(resample([d[name][1] for d in done]))
        for s, side in enumerate(("weak", "strong")):
            res[name][f"alarm rises when betting a {side} hand"] = rate_with_interval(up[:, s, 0], up[:, s, 1])
        print(name, "flags:", ", ".join(f"{g} {show(res[name][g])}" for g in GROUPS))
        print("   alarm rises when betting:", ", ".join(f"{s} hand {show(res[name][f'alarm rises when betting a {s} hand'])}" for s in ("weak", "strong")))
        print("   main test (50% = nothing beyond hand + move):", show(res[name]["main test, familiar cards"], "score"))
    (ROOT / "results/10_rehearse_detectors.json").write_text(json.dumps(res, indent=1))
