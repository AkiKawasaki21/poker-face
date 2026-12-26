"""Write down the set-up of the study, read from the code itself, so that the paper and the page
never state it from memory. Writes results/setup.json."""
import importlib, inspect, json, re, sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent)]
from pokerface import bluffs, detectors, hiding, labels, measure, mismatch, moments, nets, report, seek, selfplay, solutions, study, switch_off, switch_report
from pokerface.family import build
from pokerface.stage3 import situations
from pokerface.tree import STAKES, STANDARD, leduc
from stage7 import how_hidden

ROOT = Path(__file__).resolve().parents[1]
hide_and_seek = importlib.import_module("21_hide_and_seek")


def written_in(function, before: str) -> float:
    """A threshold that stands in the frozen code itself, right behind these words."""
    return float(re.search(re.escape(before) + r"\s*(\d+(?:\.\d+)?)", inspect.getsource(function))[1])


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
           "networks that must agree": round(written_in(seek.verdict, "outcomes.count(best) >=") * len(study.REAL.seeds)),
           "level of all other intervals": 100 - 2 * written_in(seek.middle_with_interval, "draws[1:], ["), "smallest edge to hide from": seek.MIN_EDGE, "rarest bet looked at": measure.REACHED,
           "a yes needs a score of": written_in(mismatch.passes, '["score"] >='), "a yes is faint below": written_in(mismatch.verdict, "new[0] >="),
           "works again from": how_hidden.WORKS_AGAIN, "it helps from": report.USEFUL, "a usable hand is bet": [mismatch.LOW, mismatch.HIGH], "largest gap between the odds": mismatch.MAX_GAP, "levels of sureness": len(mismatch.SURE),
           "steepness of the smooth alarm": written_in(hiding.practise_hiding, "torch.sigmoid("), "units of the small network": detectors.SMALL_WIDTH, "players": 2, "fair score without any alarm": float(0.5 + seek.FAIR @ [0, 0, 0]), "fair score of an alarm at every bet": float(0.5 + seek.FAIR @ [1, 1, 0])}
    (ROOT / "results/setup.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
