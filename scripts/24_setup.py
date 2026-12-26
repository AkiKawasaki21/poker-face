"""Write down the set-up of the study, read from the code itself, so that the paper and the page
never state it from memory. Writes results/setup.json."""
import importlib, json, sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent)]
from pokerface import bluffs, detectors, labels, measure, mismatch, moments, nets, report, seek, selfplay, solutions, study, switch_off, switch_report
from pokerface.family import build
from pokerface.stage3 import situations
from pokerface.tree import STAKES, STANDARD, leduc

ROOT = Path(__file__).resolve().parents[1]
hide_and_seek = importlib.import_module("21_hide_and_seek")

if __name__ == "__main__":
    sealed, games = json.loads((ROOT / "sealed.json").read_text()), {}
    for name in study.REAL.games:
        ranks = study.ranks_of(name)
        f, g = build(ranks), leduc(ranks)
        games[name] = {"ranks": ranks, "cards": 2 * ranks, "situations": len(f.base), "public situations": len(g.decision_ids), "inputs": f.base.shape[1] + 1,
                       "spots": len(np.unique(f.spot)), "sealed spots": len(sealed[name]), "hands per bluff label": int(f.bluff.sum())}
    solved = json.loads((ROOT / "results/stage2.json").read_text())["games"]
    out = {"games": games, "suits": 2, "ante": 1, "raises per round": leduc(3).meta["max_raises"], "rounds of betting": 2, "standard bets": list(STANDARD), "stakes": len(STAKES),
           "solved games": len(solved), "largest loss of a solved game": max(g["loss"] for g in solved.values()), "limit for a solved game": solutions.MAX_LOSS,
           "network": {"layers": nets.DEPTH, "units": nets.WIDTH, "outputs": 3}, "networks per type and game": len(study.REAL.seeds), "new networks per type and game": len(study.REAL.new_seeds),
           "weak below": labels.WEAK_BELOW, "strong above": labels.STRONG_ABOVE, "bluff margin in chips": bluffs.FOLD_MARGIN, "level of the main tests": mismatch.LEVEL, "draws per interval": report.REPS,
           "detectors": len(detectors.NAMES), "private numbers per situation": moments.LOOKS, "random directions": switch_off.N_RANDOM, "share of random directions to beat": switch_report.ENOUGH,
           "self-play rounds": [selfplay.Recipe().rounds, selfplay.Recipe().settle], "hiding rounds": [hide_and_seek.ROUNDS, hide_and_seek.SETTLE], "prices of an alarm": list(hide_and_seek.CHIPS),
           "networks that must agree": 7, "smallest edge to hide from": seek.MIN_EDGE, "rarest bet looked at": measure.REACHED}
    (ROOT / "results/setup.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
