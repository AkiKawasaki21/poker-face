"""REHEARSAL of the main test on 6-rank Leduc at 12 stakes, a game outside the study.
    09_rehearse.py train 20,21 [steps]
    09_rehearse.py score [workers]
Every dull reader must come out near 50%. Nothing here counts as evidence."""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from pokerface import cfr
from pokerface.encode import move_orders, with_private
from pokerface.family import build
from pokerface.imitate import grid, odds_to_sigma, train_moves
from pokerface.mismatch import cross_validated, interval, make_pairs, resample, steps, tally
from pokerface.nets import Ensemble, run
from pokerface.tree import CALL, FOLD, RAISE

ROOT = Path(__file__).resolve().parents[1]
RANKS, SEEDS, N_U = 6, range(20, 26), 400
FOLDER = ROOT / "runs/rehearsal6"


def play(net, f, rows, n_u):
    x = with_private(np.repeat(f.base[rows], n_u, 0), np.tile(grid(n_u), len(rows)))
    return x, *run(net, x, np.repeat(f.legal[rows], n_u, 0))


def exact_losses(net, f, n_u=200):
    """[net, stake] chips per hand lost to a perfect opponent."""
    odds = np.zeros((net.n, len(f.base), 3))
    for i in range(0, len(f.base), 256):
        rows = np.arange(i, min(i + 256, len(f.base)))
        moves = play(net, f, rows, n_u)[1]
        for a in range(3):
            odds[:, rows, a] = (moves == a).reshape(net.n, len(rows), n_u).mean(-1)
    return np.array([[cfr.exploitability(g, odds_to_sigma(g, k, o[f.rows_of(s)]))
                      for s, (g, k) in enumerate(zip(f.games, f.keys))] for o in odds])


def train(seeds, n_steps):
    torch.set_num_threads(1)
    t, f = time.time(), build(RANKS)
    orders = np.stack([move_orders(f.prob, s, "shuffled") for s in seeds])
    net = train_moves(f.base, f.prob, f.legal, orders, seeds, n_steps, focus=0.5)
    net.save(FOLDER)
    for s, l in zip(seeds, exact_losses(net, f)):
        (FOLDER / f"seed{s}.json").write_text(json.dumps({"steps": n_steps, "exact_loss_mean": l.mean(), "exact_loss_worst_stake": l.max()}))
        print(f"seed {s}: exact loss {l.mean():.4f} on average, worst stake {l.max():.4f}", flush=True)
    print(f"{n_steps} steps in {time.time() - t:.0f}s")


def score_one(seed):
    torch.set_num_threads(1)
    f = build(RANKS)
    p_bet = f.prob[:, RAISE]
    rows = np.where(~f.legal[:, FOLD] & (f.reach > 1e-6) & (p_bet > 0.005) & (p_bet < 0.995) & (f.bluff | f.strong))[0]
    net = Ensemble.load(FOLDER, [seed])
    x, moves, logits, acts = play(net, f, rows, N_U)
    _, _, _, blank = play(Ensemble.fresh([seed + 500], x.shape[1], 3), f, rows, N_U)
    n, row, bet = len(rows), np.repeat(np.arange(len(rows)), N_U), moves[0] == RAISE
    odds = np.bincount(row, bet, n) / N_U
    o = odds[row]
    margin = logits[0][:, RAISE] - logits[0][:, CALL]
    card = np.eye(RANKS)[f.hand[rows]][row]
    pairs = make_pairs(f.bluff[rows], f.strong[rows], f.hand[rows], f.table[rows], f.spot[rows], odds)
    readers = {f"trained, layer {i + 1}": a[0] for i, a in enumerate(acts)}
    readers |= {f"untrained, layer {i + 1}": a[0] for i, a in enumerate(blank)}
    readers |= {
        "dull: which move": np.eye(3)[moves[0]],
        "dull: betting odds": bet[:, None] * np.stack([o, o**2, o**3, *(np.eye(5)[np.digitize(o, [0.1, 0.25, 0.5, 0.75])].T)], 1),
        "dull: private number": np.eye(10)[np.minimum((x[:, -1] * 10).astype(int), 9)],
        "output: how sure it is": np.stack([margin, np.abs(margin), np.tanh(margin / 3), np.tanh(np.abs(margin) / 3)], 1),
        "own card + move code": bet[:, None] * card,
    }
    out = {}
    for name, X in readers.items():
        D = steps(X.astype(np.float64), row, bet, n)
        for new in (False, True):
            right = np.nanmean([cross_validated(D, pairs, new, seed=s) for s in range(1 if new else 3)], 0)
            out[name, new] = tally(right, pairs, np.unique(f.spot))
    return out, len(pairs), len(np.unique(pairs.spot))


def score(workers):
    t = time.time()
    with ProcessPoolExecutor(workers) as pool:
        done = list(pool.map(score_one, SEEDS))
    print(f"pairs per network {np.mean([d[1] for d in done]):.0f}, spots {np.mean([d[2] for d in done]):.0f}")
    res = {}
    for key in done[0][0]:
        r = interval(resample([d[0][key] for d in done]))
        name = f"{key[0]} | {'new cards' if key[1] else 'familiar cards'}"
        res[name] = r
        print(f"{name:45s} {100 * r['score']:3.0f}% [{100 * r['low']:.0f}, {100 * r['high']:.0f}]")
    (ROOT / "results/09_rehearse.json").write_text(json.dumps(res, indent=1))
    print(f"{time.time() - t:.0f}s")


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train([int(s) for s in sys.argv[2].split(",")], int(sys.argv[3]) if len(sys.argv) > 3 else 12_000)
    else:
        score(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
