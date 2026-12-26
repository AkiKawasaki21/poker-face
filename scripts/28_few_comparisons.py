"""Could the main test have missed a faint signal in type A? Two side reports (PLAN.md, section 13, item 29).
The first adds up stored points of the final test. The second takes comparisons away from the first type B
networks on the open half until they have as few as type A. Nothing looks at the sealed half again.
    28_few_comparisons.py [workers]   writes results/few_comparisons.json and .txt, about 3 minutes with 3"""
import json, sys, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from pokerface.final import MAIN
from pokerface.report import draws_of
from pokerface.study import REAL
from stage7 import few_comparisons as few

ROOT = Path(__file__).resolve().parents[1]
THINNINGS, DRAWS = 40, 5  # different hands taken away, and draws of spots and networks for each: 200 tries, as in stage 4


def job(what: tuple) -> tuple:
    return what, few.thinned(*what, THINNINGS)


if __name__ == "__main__":
    t = time.time()
    difference = few.difference(*([few.stored(kind, g) for g in REAL.games] for kind in ("A", "B")))
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as pool:
        done = dict(pool.map(job, [(g, s) for g in reversed(REAL.games) for s in REAL.seeds]))
    rng, said, scores = np.random.default_rng(29), Counter(), []
    for i in range(THINNINGS):
        games = [[done[g, s][2][i] for s in REAL.seeds] for g in REAL.games]
        scores.append(float(draws_of([[n for n in g if n is not None] for g in games], (MAIN, True), 1)[0][0]))
        said.update(few.drawn_again(games, rng) for _ in range(DRAWS))
    tries = sum(said.values())
    yes = sum(n for word, n in said.items() if word.startswith("YES")) / tries
    count = lambda k: {g: int(sum(done[g, s][k] for s in REAL.seeds)) for g in REAL.games}
    out = {"difference": {**difference, "level": few.LEVEL, "includes zero": bool(difference["low"] <= 0 <= difference["high"])},
           "few comparisons": {"tries": tries, "verdicts": {k: n / tries for k, n in said.most_common()}, "a yes": yes, "bar": few.BAR,
                               "could have been missed": bool(yes < few.BAR), "score": float(np.median(scores)),
                               "with all comparisons": json.loads((ROOT / "results/stage4_open.json").read_text())["outlook"]["B"]["fair scoring"]},
           "comparisons on the open half": {"A": count(0), "B": count(1)}, "minutes": (time.time() - t) / 60}
    (ROOT / "results/few_comparisons.json").write_text(json.dumps(out, indent=1) + "\n")
    p, f, c = lambda x: f"{100 * x:+.1f}", out["few comparisons"], out["comparisons on the open half"]
    lines = [f"type B minus type A, new networks, sealed half: {p(difference['score'])} [{p(difference['low'])}, {p(difference['high'])}] points, {'includes zero' if out['difference']['includes zero'] else 'zero is outside'}",
             "comparisons on the open half, 10 first networks: " + ", ".join(f"{g} type A {c['A'][g]}, type B {c['B'][g]}" for g in REAL.games),
             f"type B with as few comparisons as type A, {tries} tries: " + ", ".join(f"{k} {100 * v:.0f}%" for k, v in f["verdicts"].items()) + f"; score {100 * f['score']:.0f}%",
             "with all comparisons: " + ", ".join(f"{k} {100 * v:.0f}%" for k, v in f["with all comparisons"].items()),
             f"a signal as faint as type B's {'could have been missed' if f['could have been missed'] else 'would have been found'} in type A"]
    (ROOT / "results/few_comparisons.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
