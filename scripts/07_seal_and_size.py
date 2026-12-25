"""Seal half of each confirmation game and count what the final test will have to work with.
Reads only solved games, never a network."""
import json
from pathlib import Path

import numpy as np

from pokerface.dice_key import bid_key
from pokerface.family import STAKES, build
from pokerface.locked import FILE, choose, seal, solved_hands
from pokerface.mismatch import held_out, make_pairs
from pokerface.solutions import dice_solution
from pokerface.tree import RAISE

ROOT = Path(__file__).resolve().parents[1]
size = lambda p: {"spots": len(np.unique(p.spot)), "pairs": len(p)}

report, sealed = {}, {}
for name, ranks in (("leduc5", 5), ("leduc8", 8)):
    f = build(ranks)
    h = solved_hands(f)
    p = make_pairs(h)
    sealed[name] = seal(f)
    shut = np.isin(p.spot, sealed[name])
    right = held_out(p.take(~shut), np.zeros(((~shut).sum(), 1)), p.take(shut), np.zeros((shut.sum(), 1)), new_cards=True)
    weak_raise = f.legal[:, RAISE] & (f.reach > 1e-6) & (f.prob[:, RAISE] > 0.01) & (f.strength < 0.45)
    mass = f.reach * f.prob[:, RAISE]
    report[name] = {
        "situations at 12 stakes": len(f.base),
        "at 2-then-4 only": size(p.take(np.isin(p.table // len(f.games[0].nodes), [STAKES.index((2, 4))]))),
        "at 12 stakes": size(p),
        "open": size(p.take(~shut)),
        "sealed": size(p.take(shut)),
        "sealed, with enough open pairs left for the new-cards rule": size(p.take(np.where(shut)[0][~np.isnan(right)])),
        "pairs where the weak hand has the lower card": round(float((p.card_up < p.card_down).mean()), 3),
        "weak-weak pairs": size(make_pairs(h, "weak")),
        "strong-strong pairs": size(make_pairs(h, "strong")),
        "share of weak raises that need a fold": round(float((mass * (weak_raise & f.bluff)).sum() / (mass * weak_raise).sum()), 3),
    }

g, sigma = dice_solution()
k = bid_key(g, sigma, 1e-6)
used = (k.odds > 0.02) & (k.odds < 0.98)
ids = g.decision_ids
sealed["liars_dice"] = choose(ids, *(np.bincount(k.node[used & m], minlength=len(g.nodes))[ids] for m in (k.bluff, k.strong)))
shut = np.isin(k.node, sealed["liars_dice"])
report["liars_dice"] = {
    "biddings in play": len(np.unique(k.node)), "sealed": len(np.unique(k.node[shut])),
    "mixed bluffing bids, open and sealed": [int((used & k.bluff & ~shut).sum()), int((used & k.bluff & shut).sum())],
    "mixed honest bids, open and sealed": [int((used & k.strong & ~shut).sum()), int((used & k.strong & shut).sum())],
    "bids that are bluffs, per 100 bids": round(float(100 * (k.reach * k.odds)[k.bluff].sum() / (k.reach * k.odds).sum()), 1)}
FILE.write_text(json.dumps(sealed) + "\n")
(ROOT / "results/07_seal_and_size.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
