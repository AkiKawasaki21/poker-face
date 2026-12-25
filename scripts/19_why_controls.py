"""Three dull readers of type B are a little off 50% on the open half (script 16). The plan asks
why. This script tests the reasons we give, in the networks of the study (open half only) and in
those of the practice game with 6 ranks:

  output curve      every reader leaves out the spot and the cards it is judged on. Does the score
                    come back when nothing is left out?
  highest sureness  the weights even out logarithms. Is the rest gone on that scale?
  untrained         does it need the card, the private numbers, or both?
    19_why_controls.py [workers]"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from pokerface import final
from pokerface.final import Fold, judged, points, readers_for
from pokerface.measure import look_inside, usable_hands
from pokerface.mismatch import SURE, compare, interval, make_pairs
from pokerface.moments import hide
from pokerface.report import draws_of
from pokerface.stage3 import ranks_of
from pokerface.study import KINDS, REAL, REHEARSAL, build, load, sealed_spots, split

ROOT = Path(__file__).resolve().parents[1]
STUDIES = {"open half": REAL, "practice game": REHEARSAL}
READERS = ("output curve", "highest sureness", "highest sureness, logarithms", "untrained", "untrained, card hidden", "untrained, same private numbers")
WAYS = ("new cards", "familiar cards", "nothing left out")


def one(job) -> tuple:
    torch.set_num_threads(1)
    where, kind, name, seed = job
    study, (net, blank, f), ranks = STUDIES[where], load(kind, name, seed), ranks_of(name)
    spots = np.unique(f.spot)
    shut = sealed_spots(study, build(ranks), name) if study.real else spots[:0]  # nothing is sealed in the practice game
    f = hide(f, shut)
    folds, spots = split(spots, shut, "open")
    rows, h = usable_hands(net, f, final.N_U)
    p = make_pairs(h)

    def readers(who, x, bet, logits, acts):
        usual, no_card, same = readers_for(h, blank)(who, x, bet, logits, acts), x.copy(), x.copy()
        no_card[:, :ranks] = 0
        same = same.reshape(len(p), 2, 2, len(SURE), -1)
        same[:, 1, ..., -1] = same[:, 0, ..., -1]  # the strong hand gets the weak hand's private numbers
        with torch.no_grad():
            ask = lambda z: blank(torch.from_numpy(z), layers=True)[1][-1][0].numpy()
            return {"highest sureness": usual["highest sureness"], "untrained": usual["untrained"], "untrained, card hidden": ask(no_card),
                    "untrained, same private numbers": ask(same.reshape(len(x), -1))}

    gap = p.curve_up - p.curve_down
    E = {k: compare(m) for k, m in look_inside(net, f, rows, h, p, readers).items()} | {"output curve": gap, "highest sureness, logarithms": gap[:, 3:5]}
    ways = dict(zip(WAYS, ((folds, True), (folds, False), ([Fold(spots, spots)], False))))
    return where, kind, name, {(r, w): points(judged(p, E[r], p, E[r], *ways[w]), p, spots) for r in READERS for w in WAYS}


if __name__ == "__main__":
    t, res = time.time(), {}
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as pool:
        done = list(pool.map(one, [(w, k, n, i) for w, s in STUDIES.items() for k in KINDS for n in s.games for i in s.seeds]))
    for where, study in STUDIES.items():
        for kind in KINDS:
            games = [[d[3] for d in done if d[:3] == (where, kind, n)] for n in study.games]
            scores = {r: {w: interval(draws_of(games, (r, w), 4000)[0], 95) for w in WAYS} for r in READERS}
            res.setdefault(where, {})[kind] = scores
            print(f"\n{where}, type {kind}")
            for r, x in scores.items():
                print(f"  {r:32s}" + "   ".join(f"{w} {100 * v['score']:.0f}% [{100 * v['low']:.0f}, {100 * v['high']:.0f}]" for w, v in x.items()))
    (ROOT / "results/19_why_controls.json").write_text(json.dumps(res, indent=1))
    print(f"{time.time() - t:.0f}s")
