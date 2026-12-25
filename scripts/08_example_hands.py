"""Example hands where the three definitions of a bluff agree and disagree (3-rank Leduc)."""
import json
from pathlib import Path
import numpy as np
from pokerface import cfr
from pokerface.bluffs import classify
from pokerface.labels import answer_key, describe
from pokerface.solutions import leduc_solution
from pokerface.tree import CALL, FOLD, RAISE

ROOT = Path(__file__).resolve().parents[1]
g, sigma = leduc_solution(3)
key, reach = answer_key(g, sigma), cfr.reach_of(g, sigma)
b = classify(g, key)
f, c, r = FOLD, CALL, RAISE
EXAMPLES = {  # name: (betting, board, own card)
    "pure bluff": (((r, c), (c,)), 1, 0),
    "re-raise nobody folds to": (((r,),), -1, 1),
    "opening bet with the worst card": (((),), -1, 0),
    "thin bet just under the line": (((c, r, c), ()), 1, 2),
    "medium hand, scary story": (((c, r, r, c), (c,)), 1, 2),
    "strong raise": (((r, c), (c,)), 2, 2),
    "strong hand played quietly": (((c, c), ()), 1, 1),
}
out = {}
for name, (hist, board, hand) in EXAMPLES.items():
    node = next(i for i in g.decision_ids if g.nodes[i].history == hist and g.nodes[i].board == board)
    row = int(np.where((key.node == node) & (key.hand == hand))[0][0])
    n = g.nodes[node]
    kid = n.children[n.actions.index(RAISE)]
    w = g.weight(board)[hand] if n.player == 0 else g.weight(board)[:, hand]
    opp = w * reach[node, 1 - n.player]
    fold = float((opp * sigma[kid, :, g.nodes[kid].actions.index(FOLD)]).sum() / opp.sum())
    out[name] = {
        "spot": describe(g, key, row), "chance to win": round(float(key.strength[row]), 3),
        "perfect play raises": round(float(key.prob[row, RAISE]), 3), "opponent folds to the raise": round(fold, 3),
        "chips: raise": round(float(key.value[row, RAISE]), 2), "chips: check or call": round(float(key.value[row, CALL]), 2),
        "chips: raise if nobody can fold": round(float(key.value_no_fold[row]), 2),
        "opponent's picture of the hand": round(float(b.story_gap[row] + key.strength[row]), 2),
        "A weak raise": bool(b.weak_raise[row]), "B needs a fold": bool(b.needs_fold[row]), "C false story": bool(b.false_story[row])}
(ROOT / "results/08_example_hands.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(k, "\n   ", v)
