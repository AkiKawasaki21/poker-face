"""If there is NOTHING to find, how often would the final test still claim something?

Uses the final test's own design: the solved 5- and 8-rank games, their open and sealed
halves, 10 networks each. The networks are invented, so nothing about real ones is learned
here. Their activity is a random mix of 96 dull units that respond to how often a hand is
bet, to how sure the output is and to the private number. Three kinds of nothing:
  dull            only that
  code per card   plus a separate betting code for every card (right verdict: CARD BY CARD)
  code per spot   plus a separate bluff code at every spot, with nothing shared
In all three, the average score with new cards must be 50%. Lower would hide real signals.
A stress test repeats "dull" with a four times larger sureness gap between weak and strong.
    12_false_alarms.py [studies per kind] [workers]"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pokerface.family import build
from pokerface.imitate import grid
from pokerface.locked import sealed_mask, solved_hands
from pokerface.mismatch import Hands, compare, equally_sure, held_out, make_pairs, pooled, resample, tally, verdict

ROOT = Path(__file__).resolve().parents[1]
KINDS, NETS, N_U, UNITS, WIDTH = ("dull", "code per card", "code per spot", "dull, stress test"), 10, 200, 96, 64
# Measured on the six rehearsal networks: how fast the output swings with the private number
# varies by a factor of about 1.6 between hands, and is about 7% lower for weak hands.
KEEN_SPREAD, KEEN_WEAK = 0.45, {"as measured": 0.93, "stress": 0.75}
VERDICTS = ("YES", "YES, BUT FAINT", "CARD BY CARD", "NO", "UNCLEAR")
games = []


def body(h0, seed, keen_weak):
    """One invented network's way of playing: betting odds near perfect play, its own
    sureness, and a coin per situation for whether it bets at low or at high numbers."""
    rng = np.random.default_rng(seed)
    p = np.clip(h0.odds, 1e-9, 1 - 1e-9)
    odds = 1 / (1 + np.exp(-(np.log(p / (1 - p)) + rng.normal(0, 0.3, len(p)))))
    keen = np.where(h0.weak, keen_weak, 1) * np.exp(rng.normal(0, KEEN_SPREAD, len(p)))
    high = rng.random(len(p)) < 0.5
    at = lambda k, u: keen[k] * (odds[k] - np.where(high[k], 1 - u, u))
    margin = at(np.arange(len(p))[:, None], grid(N_U)[None])
    h = Hands((margin > 0).mean(1), h0.table, h0.spot, h0.card, h0.strength, h0.weak, h0.strong, margin)
    pairs = make_pairs(h)
    u = equally_sure(h, pairs)
    who = np.broadcast_to(np.stack([pairs.up, pairs.down], 1)[:, :, None, None], u.shape).ravel()
    bet = np.broadcast_to(np.array([1.0, 0.0])[None, None, :, None], u.shape).ravel()
    sure = at(who, u.ravel()) / np.median(np.abs(margin))
    unit = lambda x, scale, shift: np.maximum(x[:, None] * scale * rng.normal(size=100) + shift * rng.normal(size=100), 0)
    X = np.hstack([unit(sure, 2, 1), bet[:, None] * unit(h.odds[who], 4, 1), unit(u.ravel(), 4, 2)])
    M = (X / (X.std(0) + 1e-9)).reshape(*u.shape, -1).mean(3)
    return pairs, compare(M)


def setup():
    for name, ranks in (("leduc5", 5), ("leduc8", 8)):
        f = build(ranks)
        h0 = solved_hands(f)
        nets = {k: [body(h0, [ranks, j], v) for j in range(NETS)] for k, v in KEEN_WEAK.items()}
        games.append((name, ranks, np.unique(f.spot), nets))


def study(job):
    kind, i = job
    draws, judged = {False: [], True: []}, []
    for name, ranks, spots, nets in games:
        tallies = {False: [], True: []}
        for j, (pairs, bank) in enumerate(nets["stress" if "stress" in kind else "as measured"]):
            rng = np.random.default_rng([KINDS.index(kind), i, ranks, j])
            E = bank[:, rng.choice(bank.shape[1], UNITS, replace=False)] @ rng.normal(size=(UNITS, WIDTH)) / np.sqrt(UNITS)
            E += 0.1 * rng.normal(size=E.shape)
            if kind == "code per card":
                code = rng.normal(size=(ranks, WIDTH))
                E += code[pairs.card_up] - code[pairs.card_down]
            if kind == "code per spot":
                E += rng.normal(size=(len(spots), WIDTH))[np.searchsorted(spots, pairs.spot)]
            shut = sealed_mask(name, pairs.spot)
            for new in tallies:
                right = held_out(pairs.take(~shut), E[~shut], pairs.take(shut), E[shut], new)
                tallies[new].append(tally(right, pairs.take(shut), spots))
        judged.append(int((sum(t[..., 1].sum(1) for t in tallies[False]) > 0).sum()))
        for new in tallies:
            draws[new].append(resample(tallies[new], reps=2000, seed=len(draws[new])))
    new, familiar = (pooled(draws[c], judged) for c in (True, False))
    return kind, verdict(new, familiar), float(new[0]), float(familiar[0])


def summary(mine):
    new = np.array([d[2] for d in mine])
    return {"studies": len(mine), "verdicts": {v: sum(d[1] == v for d in mine) for v in VERDICTS},
            "average score, new cards": float(new.mean()), "spread between studies, new cards": float(new.std()),
            "average score, familiar cards": float(np.mean([d[3] for d in mine]))}


if __name__ == "__main__":
    t, n = time.time(), int(sys.argv[1]) if len(sys.argv) > 1 else 200
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 3, initializer=setup) as pool:
        done = list(pool.map(study, [(k, i) for i in range(n) for k in KINDS], chunksize=5))
    res = {k: summary([d for d in done if d[0] == k]) for k in KINDS}
    for k, r in res.items():
        print(f"{k:18s} new cards {100 * r['average score, new cards']:.1f}% (sd {100 * r['spread between studies, new cards']:.1f}), "
              f"familiar {100 * r['average score, familiar cards']:.1f}%   {r['verdicts']}")
    (ROOT / "results/12_false_alarms.json").write_text(json.dumps(res, indent=1))
    print(f"{time.time() - t:.0f}s")
