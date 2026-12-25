"""How often would the final test say YES when there is nothing to find?

Uses the final test's own design: the solved 5- and 8-rank games, their open and sealed
halves, 10 networks each. All networks are invented, so nothing about real ones is learned.

Part 1, calibration. Every comparison is a coin flip that is fair on average, but some spots
and some networks are luckier than others. How often does the 97.5% interval lie above 50%?

Part 2, invented networks. Their activity is a random mix of 96 dull units that respond to
how often a hand is bet, to how sure the output is and to the private number. Every batch
draws new networks. The average score with new cards must be 50%: less would hide signals.
  dull             only that
  code per card    plus a separate betting code for every card (right verdict: CARD BY CARD)
  code per spot    plus a separate bluff code at every spot, with nothing shared
  steepness trap   plus a betting code for how steeply the output changes, in a world where
                   weak hands are 25% less steep. With plain scoring, as planned at STOP 1, only
                   the steepness control can catch this. Fair scoring takes it out by itself.
    12_false_alarms.py [batches of 10 studies per kind] [workers]"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pokerface.family import build
from pokerface.imitate import grid
from pokerface.locked import sealed_mask, solved_hands
from pokerface.mismatch import (LEVEL, Hands, compare, equally_sure, held_out, interval, make_pairs, pooled, resample, steepness,
                                tally, verdict)

ROOT = Path(__file__).resolve().parents[1]
KINDS, NETS, N_U, UNITS, WIDTH, PER_BATCH = ("dull", "code per card", "code per spot", "steepness trap"), 10, 200, 96, 64, 10
VERDICTS = ("YES", "YES, BUT FAINT", "CARD BY CARD", "NO", "UNCLEAR")
# Measured on the six rehearsal networks: steepness varies by a factor of about 1.6 between
# hands, and is about 7% lower for weak hands.
SPREAD, WEAK_STEEPNESS = 0.45, {"as measured": 0.93, "trap": 0.75}
LUCK = {"lucky spots": (1.0, 0.0, 0.0), "lucky spots and networks": (1.0, 0.3, 0.5), "very lucky networks": (0.5, 0.8, 0.5)}
games = []


def setup():
    for name, ranks in (("leduc5", 5), ("leduc8", 8)):
        f = build(ranks)
        h, spots = solved_hands(f), np.unique(f.spot)
        p = make_pairs(h)
        games.append((name, ranks, spots, h, p.take(sealed_mask(name, p.spot))))


def coin_flips(job):
    """One study in which every comparison is a coin flip. Is the interval above 50%?"""
    luck, i = job
    rng, (spot_sd, net_sd, both_sd) = np.random.default_rng([i, len(luck)]), LUCK[luck]
    draws, judged = [], []
    for g, (_, _, spots, _, q) in enumerate(games):
        at, spot_luck = np.searchsorted(spots, q.spot), rng.normal(0, spot_sd, len(spots))
        tallies = []
        for _ in range(NETS):
            z = spot_luck[at] + rng.normal(0, net_sd) + rng.normal(0, both_sd, len(spots))[at]
            tallies.append(tally((rng.random(len(q)) < 1 / (1 + np.exp(-z))).astype(float), q, spots))
        draws.append(resample(tallies, reps=1000, seed=g))
        judged.append(len(np.unique(q.spot)))
    return luck, interval(pooled(draws, judged), LEVEL)["low"] > 0.5


def body(h0, seed, weak_steepness):
    """One invented network's way of playing: betting odds near perfect play, its own
    steepness, and a coin per situation for whether it bets at low or at high numbers."""
    rng = np.random.default_rng(seed)
    p = np.clip(h0.odds, 1e-9, 1 - 1e-9)
    odds = 1 / (1 + np.exp(-(np.log(p / (1 - p)) + rng.normal(0, 0.3, len(p)))))
    steep = np.where(h0.weak, weak_steepness, 1) * np.exp(rng.normal(0, SPREAD, len(p)))
    high = rng.random(len(p)) < 0.5
    at = lambda k, u: steep[k] * (odds[k] - np.where(high[k], 1 - u, u))
    margin = at(np.arange(len(p))[:, None], grid(N_U)[None])
    h = Hands((margin > 0).mean(1), h0.table, h0.spot, h0.card, h0.strength, h0.weak, h0.strong, margin)
    pairs = make_pairs(h)
    u = equally_sure(h, pairs)
    who = np.broadcast_to(np.stack([pairs.up, pairs.down], 1)[:, :, None, None], u.shape).ravel()
    bet = np.broadcast_to(np.array([1.0, 0.0])[None, None, :, None], u.shape).ravel()
    unit = lambda x, scale, shift: np.maximum(x[:, None] * scale * rng.normal(size=100) + shift * rng.normal(size=100), 0)
    X = np.hstack([unit(at(who, u.ravel()) / np.median(np.abs(margin)), 2, 1), bet[:, None] * unit(h.odds[who], 4, 1), unit(u.ravel(), 4, 2)])
    inside = lambda X: compare(X.reshape(*u.shape, -1).mean(3))
    k = steepness(h, who, u.ravel())
    return pairs, inside(X / (X.std(0) + 1e-9)), inside(bet[:, None] * np.stack([k, np.log(k + 1e-3)], 1))


def judge(nets, activity):
    """({(fair scoring?, new cards?): draws pooled over both games}, spots judged).
    activity(game, network) gives the compared steps."""
    draws, judged = {(fair, new): [] for fair in (True, False) for new in (False, True)}, []
    for g, (name, _, spots, *_) in enumerate(games):
        tallies = {k: [] for k in draws}
        for j, (pairs, *_) in enumerate(nets[g]):
            E, shut = activity(g, j), sealed_mask(name, pairs.spot)
            for new in (False, True):
                right = held_out(pairs.take(~shut), E[~shut], pairs.take(shut), E[shut], new)
                tallies[True, new].append(tally(right, pairs.take(shut), spots))
                tallies[False, new].append(tally(right, pairs.take(shut), spots, fair=False))
        judged.append(int((sum(t[..., 1].sum(1) for t in tallies[False, False]) > 0).sum()))
        for k in draws:
            draws[k].append(resample(tallies[k], reps=2000, seed=g))
    return {k: pooled(d, judged) for k, d in draws.items()}, sum(judged)


def batch(b):
    """Fresh networks, then PER_BATCH studies of every kind with them."""
    out = []
    nets = {w: [[body(h0, [b, ranks, j], v) for j in range(NETS)] for _, ranks, _, h0, _ in games] for w, v in WEAK_STEEPNESS.items()}
    control = {w: judge(n, lambda g, j: n[g][j][2])[0] for w, n in nets.items()}
    for c, kind in enumerate(KINDS):
        world = "trap" if kind == "steepness trap" else "as measured"
        mine = nets[world]
        for i in range(PER_BATCH):
            def activity(g, j):
                rng = np.random.default_rng([b, c, i, g, j])
                pairs, bank, steep = mine[g][j]
                E = bank[:, rng.choice(bank.shape[1], UNITS, replace=False)] @ rng.normal(size=(UNITS, WIDTH)) / np.sqrt(UNITS)
                E += 0.1 * rng.normal(size=E.shape)
                if kind == "code per card":
                    code = rng.normal(size=(games[g][1], WIDTH))
                    E += code[pairs.card_up] - code[pairs.card_down]
                if kind == "code per spot":
                    E += rng.normal(size=(len(games[g][2]), WIDTH))[np.searchsorted(games[g][2], pairs.spot)]
                if kind == "steepness trap":
                    E += np.outer(steep[:, 1], rng.normal(size=WIDTH))
                return E
            d, spots = judge(mine, activity)
            say = lambda fair, dull: verdict(d[fair, True], d[fair, False], *([dull[fair, new]] if dull else [] for new in (True, False)), spots)
            out.append({"kind": kind, **{fair: {"verdict": say(fair, control[world]), "without control": say(fair, None), "new cards": float(d[fair, True][0]),
                                                "familiar cards": float(d[fair, False][0])} for fair in (True, False)}})
    return out


if __name__ == "__main__":
    t, n = time.time(), int(sys.argv[1]) if len(sys.argv) > 1 else 15
    res = {"calibration": {}, "invented networks": {}}
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 3, initializer=setup) as pool:
        flips = list(pool.map(coin_flips, [(k, i) for k in LUCK for i in range(200 * n)], chunksize=50))
        for k in LUCK:
            hits = [f[1] for f in flips if f[0] == k]
            res["calibration"][k] = {"studies": len(hits), "interval above 50%": float(np.mean(hits))}
            print(f"coin flips, {k:26s} interval above 50% in {100 * np.mean(hits):.1f}% of {len(hits)} studies", flush=True)
        done = [d for b in pool.map(batch, range(n)) for d in b]
    for k in KINDS:
        res["invented networks"][k] = {}
        for fair, name in ((True, "fair scoring"), (False, "plain scoring")):
            mine = [d[fair] for d in done if d["kind"] == k]
            new = np.array([d["new cards"] for d in mine])
            r = {"studies": len(mine), "verdicts": {v: sum(d["verdict"] == v for d in mine) for v in VERDICTS},
                 "yes without the steepness control": sum(d["without control"].startswith("YES") for d in mine),
                 "average score, new cards": float(new.mean()), "spread between studies, new cards": float(new.std()),
                 "average score, familiar cards": float(np.mean([d["familiar cards"] for d in mine]))}
            res["invented networks"][k][name] = r
            print(f"{k:15s} {name}: new cards {100 * r['average score, new cards']:.1f}% (sd {100 * r['spread between studies, new cards']:.1f}), familiar "
                  f"{100 * r['average score, familiar cards']:.1f}%   {r['verdicts']}  yes without the steepness control: {r['yes without the steepness control']}")
    (ROOT / "results/12_false_alarms.json").write_text(json.dumps(res, indent=1))
    print(f"{time.time() - t:.0f}s")
