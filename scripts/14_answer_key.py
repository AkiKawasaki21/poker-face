"""Stage 2, the answer key: strength, perfect odds, value of every move and the bluff labels,
for every decision in all 26 games. Each game is checked three ways (PLAN.md, section 4):
OpenSpiel scores our strategy, a linear program solves the game again, and at least 50 random
situations are recomputed card by card.
    14_answer_key.py [workers]"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np

from pokerface import cfr, openspiel_bridge as osb
from pokerface.bluffs import classify
from pokerface.dice_key import bid_key
from pokerface.labels import answer_key
from pokerface.lp import solve_value
from pokerface.slow_check import dice_situation, leduc_labels, leduc_situation
from pokerface.solutions import DATA, STAKES, dice_solution, leduc_name, leduc_solution

ROOT = Path(__file__).resolve().parents[1]
MIN_ROWS = 50


def check_leduc(g, sigma, key, labels, rng):
    """(situations recomputed, largest error, labels that differ)"""
    at = {(n, h): r for r, (n, h) in enumerate(zip(key.node, key.hand))}
    before = [i for i in g.decision_ids if g.nodes[i].board < 0]
    after = [i for i in g.decision_ids if g.nodes[i].board >= 0]
    worst, wrong, rows = 0.0, 0, 0
    for node in [*rng.choice(before, 2, replace=False), *rng.permutation(after)]:
        slow = leduc_situation(g, sigma, node)
        for h, truth in leduc_labels(g, sigma, node, slow).items():
            r, v = at[node, h], slow[h]
            pairs = [(key.strength[r], v["win"]), (key.reach[r], v["reach"]), (key.opp_reach[r], v["opp_reach"])]
            pairs += [(key.value[r, a], v["value", a]) for a in g.nodes[node].actions]
            pairs += [(key.value_no_fold[r], v["no fold"])] if "no fold" in v else []
            worst = max(worst, *(abs(a - b) for a, b in pairs))
            wrong += tuple(bool(x[r]) for x in (labels.weak_raise, labels.needs_fold, labels.false_story)) != tuple(map(bool, truth))
            rows += 1
        if rows >= MIN_ROWS:
            return rows, worst, wrong


def check_dice(g, sigma, key, rng):
    worst, wrong, rows = 0.0, 0, 0
    here = np.stack([key.node, key.hand], 1)
    for node, die in rng.permutation(np.unique(here, axis=0)):
        slow = dice_situation(g, sigma, node, die)
        for r in np.where((key.node == node) & (key.hand == die))[0]:
            worst = max(worst, abs(key.true[r] - slow["true"][key.bid[r]]), abs(key.reach[r] - slow["reach"]))
            wrong += bool(key.bluff[r]) != slow["bluff"][key.bid[r]]
        rows += 1
        if rows >= MIN_ROWS:
            return rows, worst, wrong


def one(job):
    rng = np.random.default_rng(2026)
    if job == "liars_dice":
        g, sigma = dice_solution()
        key = bid_key(g, sigma, 1e-9)
        table = osb.dice_table(g, sigma)
        rows, worst, wrong = check_dice(g, sigma, key, rng)
        saved = {f.name: getattr(key, f.name) for f in fields(key)} | {"strong": key.strong, "bluff": key.bluff}
        size = {"decisions": len(np.unique(np.stack([key.node, key.hand]), axis=1).T)}
    else:
        g, sigma = leduc_solution(*job)
        key = answer_key(g, sigma)
        labels = classify(g, key)
        table = osb.leduc_table(g, sigma) if job[0] != 3 else (None, None)
        rows, worst, wrong = check_leduc(g, sigma, key, labels, rng)
        saved = asdict(key) | {"A_weak_raise": labels.weak_raise, "B_needs_a_fold": labels.needs_fold, "C_false_story": labels.false_story}
        mass = key.reach * key.prob[:, 2]
        size = {"decisions": len(key.node)} | {f"bluffs per 100 hands, definition {d}": float(100 * mass[x].sum())
                                               for d, x in zip("ABC", (labels.weak_raise, labels.needs_fold, labels.false_story))}
    name = "liars_dice" if job == "liars_dice" else ("leduc3" if job[0] == 3 else leduc_name(*job))
    if job != "liars_dice" and job[0] == 3:  # the one size OpenSpiel has as a game of its own
        loss2 = osb.openspiel_exploitability(*osb.leduc_policy(g, sigma))
        value2 = osb.score(*osb.leduc_table(g, sigma))[1]
    else:
        loss2, value2 = osb.score(*table)
    np.savez_compressed(DATA / f"key_{name}.npz", **saved)
    return name, {"value": cfr.game_value(g, sigma), "loss": cfr.exploitability(g, sigma), "second_method": "OpenSpiel, linear program",
                  "loss_second": loss2, "value_openspiel": value2, "value_second": solve_value(g),
                  "slow_rows": rows, "slow_max_error": worst, "slow_labels_wrong": wrong} | size


if __name__ == "__main__":
    t = time.time()
    jobs = ["liars_dice", (3, (2, 4))] + [(r, s) for r in (8, 5) for s in STAKES]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as pool:
        games = dict(pool.map(one, jobs))
    (ROOT / "results/stage2.json").write_text(json.dumps({"games": games}, indent=1))
    worst = lambda f: max(f(r) for r in games.values())
    print(f"{len(games)} games. Worst exact loss {worst(lambda r: r['loss']):.2e} chips per hand")
    print(f"largest disagreement on that loss with OpenSpiel {worst(lambda r: abs(r['loss'] - r['loss_second'])):.1e}, on the value of the game "
          f"with OpenSpiel {worst(lambda r: abs(r['value'] - r['value_openspiel'])):.1e} and the linear program {worst(lambda r: abs(r['value'] - r['value_second'])):.1e}")
    print(f"card by card: {sum(r['slow_rows'] for r in games.values())} situations, largest error {worst(lambda r: r['slow_max_error']):.1e}, "
          f"labels that differ: {sum(r['slow_labels_wrong'] for r in games.values())}")
    print(f"{time.time() - t:.0f}s")
