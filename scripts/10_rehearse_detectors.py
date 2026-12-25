"""REHEARSAL, 6-rank Leduc, a game outside the study. What do the quick test's two
detectors read? Their usual checks, then the main test applied to each detector's own
direction. Last hidden layer. Learned on one half of the spots, measured on the other.
New cards: a separate detector for every pair of own cards, trained without those cards."""
import importlib, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from pokerface.detect import fit_logistic
from pokerface.family import build
from pokerface.locked import seal
from pokerface.measure import REACHED, last_layer, look_inside, play, usable_hands
from pokerface.mismatch import base_weights, compare, even_odds, interval, judge, make_pairs, odds_curve, odds_gap, resample, steps, tally
from pokerface.nets import Ensemble
from pokerface.stats import rate_with_interval
from pokerface.tree import RAISE

sys.path.insert(0, str(Path(__file__).parent))
rehearse = importlib.import_module("09_rehearse")
ROOT = Path(__file__).resolve().parents[1]
N_FIT = 16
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
    weak, strong, spot, card = f.bluff[rows][row], f.strong[rows][row], f.spot[rows][row], f.hand[rows][row]
    bluffs_here = np.bincount(row, raised & weak, len(rows)) > 0
    groups = (weak & raised, strong & raised, weak & ~raised & bluffs_here[row])
    # the hands it both bets and checks, for the main test
    use, h = usable_hands(net, f, rehearse.N_U)
    pairs, out = make_pairs(h), {}
    M = look_inside(net, f, use, h, pairs, last_layer)["last layer"]
    E, step = compare(M), steps(M)
    for name, train in (("simple", groups[0] | groups[1]), ("better", (weak | strong) & (raised | weak))):
        flagged, right = np.zeros((3, 2, len(spots))), np.full((2, len(pairs)), np.nan)  # familiar, new cards
        rises = np.zeros((2, 2, len(spots)))  # does the alarm go up when betting? weak hands, strong hands
        for half in (False, True):
            learn, open_pairs = np.isin(spot, shut) == half, np.isin(pairs.spot, shut) == half
            for c in [()] + sorted(set(zip(pairs.card_up[~open_pairs], pairs.card_down[~open_pairs]))):
                known = train & learn & ~np.isin(card, c)
                w, b = fit_logistic(X[known], groups[0][known])
                seen = open_pairs & ~np.isin(pairs.card_up, c) & ~np.isin(pairs.card_down, c)
                q = pairs.take(seen)
                curve = odds_curve(q, E[seen], even_odds(q, base_weights(q)))
                mine = ~open_pairs & ((pairs.card_up == c[0]) & (pairs.card_down == c[1]) if c else True)
                right[int(bool(c)), mine] = judge(E[mine] - odds_gap(pairs.take(mine)) @ curve, w)
                if c:
                    continue
                fires = X @ w + b > 0
                for g, mask in enumerate(groups):
                    m = mask & ~learn
                    flagged[g] += count(spot[m], fires[m]), count(spot[m])
                for s in (0, 1):
                    rises[s] += count(pairs.spot[mine], step[mine, s] @ w > 0), count(pairs.spot[mine])
        out[name] = flagged, [tally(r, pairs, spots, fair=False) for r in right], rises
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
        for i, c in enumerate(("familiar", "new")):
            res[name][f"main test, {c} cards"] = interval(resample([d[name][1][i] for d in done]), 95)
        for s, side in enumerate(("weak", "strong")):
            res[name][f"alarm rises when betting a {side} hand"] = rate_with_interval(up[:, s, 0], up[:, s, 1])
        print(name, "flags:", ", ".join(f"{g} {show(res[name][g])}" for g in GROUPS))
        print("   alarm rises when betting:", ", ".join(f"{s} hand {show(res[name][f'alarm rises when betting a {s} hand'])}" for s in ("weak", "strong")))
        print("   main test (50% = nothing beyond hand + move):", ", ".join(f"{c} cards {show(res[name][f'main test, {c} cards'], 'score')}" for c in ("familiar", "new")))
    (ROOT / "results/10_rehearse_detectors.json").write_text(json.dumps(res, indent=1))
