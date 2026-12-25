"""Solve every game the project uses, and have OpenSpiel score the smallest one.
Solutions go to data/ (not in git). Existing ones are kept: empty data/ to start afresh.
    01_solve_games.py [workers]"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from pokerface import cfr, openspiel_bridge as osb
from pokerface.solutions import PASSES, STAKES, dice_solution, leduc_name, leduc_solution

ROOT = Path(__file__).resolve().parents[1]
RANKS = (3, 5, 6, 8)


def solve(job):
    g, sigma = dice_solution() if job == "liars_dice" else leduc_solution(*job)
    return ("liars_dice" if job == "liars_dice" else leduc_name(*job)), cfr.exploitability(g, sigma)


if __name__ == "__main__":
    t = time.time()
    jobs = ["liars_dice"] + [(r, s) for r in RANKS for s in STAKES]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as pool:
        loss = dict(pool.map(solve, jobs))
    g, sigma = leduc_solution(3)
    out = {
        "passes": PASSES,
        "exact loss, chips per hand": loss,
        "worst exact loss": max(loss.values()),
        "3 ranks, standard stakes": {
            "information_sets": int(len(g.decision_ids) * g.n_hands),
            "game_value_player1": cfr.game_value(g, sigma),
            "exploitability_ours": cfr.exploitability(g, sigma),
            "exploitability_openspiel": osb.openspiel_exploitability(*osb.leduc_policy(g, sigma)),
            "random_play_openspiel": osb.openspiel_exploitability(*osb.leduc_policy(g, cfr.uniform(g)))}}
    (ROOT / "results/01_solve_games.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["3 ranks, standard stakes"], indent=1))
    print(f"{len(loss)} games solved or found, worst exact loss {max(loss.values()):.7f} chips per hand, {time.time() - t:.0f}s")
