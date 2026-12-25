"""REHEARSAL of the main test on 6-rank Leduc at 12 stakes, a game outside the study.
    09_rehearse.py train 20,21 [steps]
    09_rehearse.py score [workers]
Same split as the final test: learn on one half of the spots, judge the other half (here
both ways round, and for 3 different splits). Dull readers must come out near 50%.
Nothing here counts as evidence. Scored the plain way, as the main test was at STOP 1."""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from pokerface.encode import move_orders
from pokerface.family import build
from pokerface.imitate import train_moves
from pokerface.locked import seal
from pokerface.measure import exact_losses, last_layer, look_inside, usable_hands
from pokerface.mismatch import (compare, cross_validated, curve_in_detail, highest_sureness, interval, make_pairs, resample,
                                steepness, tally, verdict, worth)
from pokerface.nets import Ensemble
from pokerface.tree import CALL, RAISE

ROOT = Path(__file__).resolve().parents[1]
RANKS, SEEDS, N_U, SPLITS = 6, range(20, 26), 400, 3
FOLDER = ROOT / "runs/rehearsal6"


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


def readers_for(h, blank):
    """Everything a reader might look at: the real layers, an untrained network, dull facts,
    and two codes we know the answer for."""
    def readers(who, x, bet, logits, acts):
        o, b = h.odds[who], bet[:, None].astype(float)
        k = steepness(h, who, x[:, -1])
        steep = np.stack([k, np.log(k + 1e-3)], 1)
        with torch.no_grad():
            empty = blank(torch.from_numpy(x), layers=True)[1]
        return ({f"trained, layer {i + 1}": a for i, a in enumerate(acts)}
                | {f"untrained, layer {i + 1}": a[0].numpy() for i, a in enumerate(empty)}
                | {"dull: which move": np.hstack([b, 1 - b]),
                   "dull: betting odds": b * np.hstack([np.stack([o, o**2, o**3], 1), np.eye(5)[np.digitize(o, [0.1, 0.25, 0.5, 0.75])]]),
                   "dull: private number": np.eye(10)[np.minimum((x[:, -1] * 10).astype(int), 9)],
                   "dull: steepness": np.hstack([b * steep, (1 - b) * steep]),
                   "dull: raw inputs": x,
                   "known: a betting code per card": b * np.eye(RANKS)[h.card[who]],
                   "known: a strength dial": b * h.strength[who][:, None],
                   "how sure": (logits[:, RAISE] - logits[:, CALL])[:, None]})
    return readers


def score_one(seed, folder=FOLDER, fair=False):
    """fair: with the weights and the controls that joined the main test later (PLAN.md, section 7, step 8)."""
    torch.set_num_threads(1)
    f, net = build(RANKS), Ensemble.load(folder, [seed])
    rows, h = usable_hands(net, f, N_U)
    p, spots = make_pairs(h), np.unique(f.spot)
    M = look_inside(net, f, rows, h, p, readers_for(h, Ensemble.fresh([seed + 500], f.base.shape[1] + 1, 3)))
    sure = M.pop("how sure")
    E = {k: compare(m) for k, m in M.items()}
    if fair:
        top = highest_sureness(h)
        E |= {"dull: highest sureness": top[p.up] - top[p.down], "dull: output curve": p.curve_up - p.curve_down, "dull: output curve in detail": curve_in_detail(p)}
    halves = [seal(f, seed=s) for s in range(SPLITS)]
    coin = np.random.default_rng(seed).random(len(p)) < 0.5
    out = {}

    def judge(name, learn, X, test, F, new):
        right = np.stack([cross_validated(learn, X, test, F, new, np.isin(learn.spot, half), np.isin(test.spot, half)) for half in halves])
        kept = ~np.isnan(right)
        out[name, new] = tally(np.where(kept.any(0), np.nansum(right, 0) / np.maximum(kept.sum(0), 1), np.nan), test, spots, fair)

    last, size = E["trained, layer 3"], lambda q: (len(q), len(np.unique(q.spot)))
    counts = {"across": size(p), "lower card": float((p.card_up < p.card_down).mean()),
              "largest gap in sureness": float(np.abs(sure[:, 0] - sure[:, 1]).max() / np.median(np.abs(h.margin)))}
    for new in (False, True):
        for name, X in E.items():
            judge(name, p, X, p, X, new)
        judge("dull: shuffled labels", p.swap(coin), np.where(coin[:, None], -last, last), p, last, new)
    if fair:
        counts["worth"] = worth(np.ones(len(p)), p).tolist()
    for k in ("weak", "strong"):
        q = make_pairs(h, k)
        F, counts[k] = compare(look_inside(net, f, rows, h, q, last_layer)["last layer"]), size(q)
        for new in (False, True):
            judge(f"same side: two {k} hands", p, last, q, F, new)
    return out, counts


def summarise(done) -> dict:
    """Pool the networks: scores with 95% intervals, and the verdict by the final rule."""
    counts = {k: np.mean([d[1][k] for d in done], 0).tolist() for k in done[0][1]}
    counts["largest gap in sureness"] = max(d[1]["largest gap in sureness"] for d in done)
    res = {"pairs and spots per network": counts}
    draws = {k: resample([d[0][k] for d in done], balance=not k[0].startswith("same side")) for k in done[0][0]}
    for (name, new), d in draws.items():
        res[f"{name} | {'new cards' if new else 'familiar cards'}"] = interval(d, 95)
    controls = {new: [d for (name, n), d in draws.items() if n == new and (name.startswith("dull") or name == "untrained, layer 3")] for new in (False, True)}
    main, (before, after) = {new: draws["trained, layer 3", new] for new in (False, True)}, counts.get("worth", (1.0, 1.0))
    res["verdict by the final rule"] = verdict(main[True], main[False], controls[True], controls[False], int(counts["across"][1]), after / before)
    for new, c in ((False, "familiar"), (True, "new")):
        res[f"last layer minus steepness | {c} cards"] = interval(main[new] - draws["dull: steepness", new], 95)
    return res


def score(workers):
    t = time.time()
    with ProcessPoolExecutor(workers) as pool:
        done = list(pool.map(score_one, SEEDS))
    res = summarise(done)
    print(json.dumps(res["pairs and spots per network"]))
    for name in dict.fromkeys(k[0] for k in done[0][0]):  # familiar cards, then new cards
        cells = [res[f"{name} | {c} cards"] for c in ("familiar", "new")]
        print(f"{name:34s}" + "   ".join(f"{100 * r['score']:3.0f}% [{100 * r['low']:.0f}, {100 * r['high']:.0f}]".ljust(16) for r in cells))
    print("verdict by the final rule:", res["verdict by the final rule"])
    (ROOT / "results/09_rehearse.json").write_text(json.dumps(res, indent=1))
    print(f"{time.time() - t:.0f}s")


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train([int(s) for s in sys.argv[2].split(",")], int(sys.argv[3]) if len(sys.argv) > 3 else 12_000)
    else:
        score(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
