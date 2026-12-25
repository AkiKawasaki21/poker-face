"""REHEARSAL, 6-rank Leduc, a game outside the study. What do the quick test's two
detectors read? Their usual checks, then the main test applied to each detector's own
direction. Last hidden layer. Learned on one half of the spots, measured on the other."""
import importlib, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from pokerface.detect import fit_logistic
from pokerface.family import build
from pokerface.locked import seal
from pokerface.measure import REACHED, last_layer, play, steps_of, usable_hands
from pokerface.mismatch import interval, judge, make_pairs, resample, tally, without_odds
from pokerface.nets import Ensemble
from pokerface.stats import rate_with_interval
from pokerface.tree import RAISE

sys.path.insert(0, str(Path(__file__).parent))
rehearse = importlib.import_module("09_rehearse")
ROOT = Path(__file__).resolve().parents[1]
N_FIT = 24
GROUPS = ("bluffs", "strong raises", "honest, same cards")


def one(seed):
    torch.set_num_threads(1)
    f, net = build(rehearse.RANKS), Ensemble.load(rehearse.FOLDER, [seed])
    spots, shut = np.unique(f.spot), seal(f, seed=seed)
    count = lambda at, w=None: np.bincount(np.searchsorted(spots, at), w, len(spots))
    # every situation where a raise is allowed, for the usual checks
    rows = np.where(f.legal[:, RAISE] & (f.reach > REACHED) & (f.bluff | f.strong))[0]
    _, moves, _, acts = play(net, f, rows, N_FIT)
    X, raised, row = acts[2][0].astype(np.float64), moves[0] == RAISE, np.repeat(np.arange(len(rows)), N_FIT)
    weak, strong, spot = f.bluff[rows][row], f.strong[rows][row], f.spot[rows][row]
    bluffs_here = np.bincount(row, raised & weak, len(rows)) > 0
    groups = (weak & raised, strong & raised, weak & ~raised & bluffs_here[row])
    # the hands it both bets and checks, for the main test
    use, h = usable_hands(net, f, rehearse.N_U)
    D = steps_of(net, f, use, rehearse.N_U, last_layer)["last layer"]
    pairs, out = make_pairs(h), {}
    for name, train in (("simple", groups[0] | groups[1]), ("better", (weak | strong) & (raised | weak))):
        flagged, right = np.zeros((3, 2, len(spots))), np.full(len(pairs), np.nan)
        rises = np.zeros((2, 2, len(spots)))  # does the alarm go up when betting? weak hands, strong hands
        for half in (False, True):
            learn, learn_hands = np.isin(spot, shut) == half, np.isin(h.spot, shut) == half
            w, b = fit_logistic(X[train & learn], groups[0][train & learn])
            fires = X @ w + b > 0
            for g, mask in enumerate(groups):
                m = mask & ~learn
                flagged[g] += count(spot[m], fires[m]), count(spot[m])
            te = ~learn_hands[pairs.up]
            S = without_odds(D, h, learn_hands)
            right[te] = judge(S[pairs.up[te]] - S[pairs.down[te]], w)
            for s, side in enumerate((pairs.up, pairs.down)):
                hands = np.unique(side[te])
                rises[s] += count(h.spot[hands], D[hands] @ w > 0), count(h.spot[hands])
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
