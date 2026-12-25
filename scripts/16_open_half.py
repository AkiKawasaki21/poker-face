"""Stage 4, open half only: the main test, its controls and all detectors, learned and judged
inside the open half. The sealed spots are removed before anything looks inside a network.
Exploration: nothing here decides, and the final test may still say something else. How likely
that is, the outlook at the end tries to say.
    16_open_half.py [workers]"""
import json, sys, time
from collections import Counter
from pathlib import Path

import numpy as np

from pokerface.final import DULL, MAIN
from pokerface.report import PLANNED, decide, show, summarise
from pokerface.study import REAL, run

ROOT = Path(__file__).resolve().parents[1]
# Why a control lies off 50%, found out before the sealed run (PLAN.md, section 7). Script 19 tested
# these reasons. (type, control, "new cards" or "familiar cards"): reason
WHY = {
    ("B", "output curve", "new cards"):
        "Harmless: it leans the wrong way. Every reader leaves out the cards it judges, but the weights even out all cards together. "
        "So what the judged cards lack, the others have. This pulls dull traces below 50%, in all eight groups of networks we checked. "
        "It is gone when nothing is left out.",
    ("B", "highest sureness", "familiar cards"):
        "A small rest. The weights even out logarithms, and this reader sees the plain scale. On logarithms it is gone.",
    ("B", "untrained", "familiar cards"):
        "A faint fingerprint of the own card, which any network carries. It only helps with cards the reader knows, and it is gone with "
        "the card hidden. The practice game shows it too."}


def outlook(games: list, tries=200) -> dict:
    """How often would each verdict come out if the sealed half were just like the open half?
    Every try draws whole spots and networks again and applies the full rule to them, once with
    fair and once with plain scoring."""
    ways = {"fair scoring": ((), DULL), "plain scoring": (("plain",), PLANNED)}
    keys = [(*scoring, n, new) for scoring, controls in ways.values() for n in (MAIN, *controls) for new in (True, False)]
    rng, said = np.random.default_rng(0), []
    for _ in range(tries):
        drawn = []
        for networks in games:
            judged = np.flatnonzero(sum(n[MAIN, True][..., 1].sum(1) for n in networks))  # spots with something to judge
            spots, who = rng.choice(judged, len(judged)), rng.integers(0, len(networks), len(networks))
            drawn.append([{k: networks[i][k][spots] for k in keys} | {"worth": networks[i]["worth"]} for i in who])
        said.append([decide(drawn, 500, *way) for way in ways.values()])
    share = lambda words: {word: n / tries for word, n in Counter(words).most_common()}
    return {**{how: share(x) for how, x in zip(ways, zip(*said))}, "yes with both": float(np.mean([all(w.startswith("YES") for w in x) for x in said]))}


if __name__ == "__main__":
    t = time.time()
    measured = run(REAL, "open", int(sys.argv[1]) if len(sys.argv) > 1 else 3)
    result = summarise(REAL, "open", measured)
    off = [(kind, name, cards) for kind, m in result["main"].items() for name, c in m["controls"].items()
           for cards, x in (("new cards", c), ("familiar cards", c["familiar cards"])) if x["low"] > 0.5 or x["high"] < 0.5]
    result["controls off 50%"] = {", ".join(k): WHY.get(k, "") for k in off}
    result["outlook"] = {k: outlook([measured[k, g] for g in REAL.games]) for k in ("A", "B")}
    (ROOT / "results/stage4_open.json").write_text(json.dumps(result, indent=1))
    show(result)
    for k, x in result["outlook"].items():
        for how in ("fair scoring", "plain scoring"):
            print(f"if the sealed half is like the open half, type {k}, {how}: " + ", ".join(f"{word} {100 * p:.0f}%" for word, p in x[how].items()))
        print(f"  a yes with both: {100 * x['yes with both']:.0f}%")
    for k in off:
        print("control off 50%: type " + ", ".join(k) + ". " + WHY.get(k, "NOT EXPLAINED YET"))
    print(f"{(time.time() - t) / 60:.0f} minutes")
