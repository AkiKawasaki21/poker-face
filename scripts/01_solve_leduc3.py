"""Solve standard Leduc and have OpenSpiel score the result."""
import json, time
from pathlib import Path
import numpy as np
from pokerface import cfr, openspiel_bridge as osb
from pokerface.tree import leduc

ROOT = Path(__file__).resolve().parents[1]
ITERS = 20_000
g = leduc(3)
t = time.time()
sigma = cfr.solve(g, ITERS)
secs = time.time() - t
out = {
    "game": g.name, "iterations": ITERS, "seconds": round(secs, 1),
    "information_sets": int(len(g.decision_ids) * g.n_hands),
    "game_value_player1": cfr.game_value(g, sigma),
    "exploitability_ours": cfr.exploitability(g, sigma),
    "exploitability_openspiel": osb.openspiel_exploitability(*osb.leduc_policy(g, sigma)),
    "random_play_openspiel": osb.openspiel_exploitability(*osb.leduc_policy(g, cfr.uniform(g))),
}
(ROOT / "data").mkdir(exist_ok=True)
np.save(ROOT / "data/leduc3_sigma.npy", sigma)
(ROOT / "results/01_solve_leduc3.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
