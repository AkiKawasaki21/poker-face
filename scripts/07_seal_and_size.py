"""Seal half of each confirmation game and work out how sharp the final test can be.
Reads only solved games, and the rehearsal's interval widths. Never a network trained
on a confirmation game."""
import json
from pathlib import Path
import numpy as np
from pokerface.dice_key import bid_key
from pokerface.family import STAKES, build
from pokerface.locked import FILE, choose
from pokerface.mismatch import make_pairs
from pokerface.tree import FOLD, RAISE, liars_dice

ROOT = Path(__file__).resolve().parents[1]


def pairs_of(f, stakes=None):
    ok = ~f.legal[:, FOLD] & (f.reach > 1e-6)
    if stakes is not None:
        ok &= np.isin(f.stake, stakes)
    return make_pairs(f.bluff & ok, f.strong & ok, f.hand, f.table, f.spot, f.prob[:, RAISE])


report, sealed = {}, {}
rehearsal = json.loads((ROOT / "results/09_rehearse.json").read_text())
last = [rehearsal[f"trained, layer 3 | {c} cards"] for c in ("new", "familiar")]
rehearsal_spots = len(np.unique(pairs_of(build(6)).spot))
errors = {}
for name, ranks in (("leduc5", 5), ("leduc8", 8)):
    f = build(ranks)
    p, own = pairs_of(f), pairs_of(f, [STAKES.index((2, 4))])
    nodes = np.unique(f.spot)
    count = np.bincount(np.searchsorted(nodes, p.spot), minlength=len(nodes))
    tables = np.bincount(np.searchsorted(nodes, [s for _, s in {(t, s) for t, s in zip(p.table, p.spot)}]), minlength=len(nodes))
    sealed[name] = choose(nodes, count, tables)
    shut = np.isin(p.spot, sealed[name])
    weak_a = f.legal[:, RAISE] & (f.reach > 1e-6) & (f.prob[:, RAISE] > 0.01) & (np.concatenate([k.strength for k in f.keys]) < 0.45)
    mass = f.reach * f.prob[:, RAISE]
    report[name] = {
        "situations at 12 stakes": len(f.base),
        "at 2-then-4 only": {"spots": int(len(np.unique(own.spot))), "pairs": len(own)},
        "at 12 stakes": {"spots": int(len(np.unique(p.spot))), "pairs": len(p)},
        "open": {"spots": int(len(np.unique(p.spot[~shut]))), "pairs": int((~shut).sum())},
        "sealed": {"spots": int(len(np.unique(p.spot[shut]))), "pairs": int(shut.sum())},
        "share of weak raises that need a fold": round(float((mass * (weak_a & f.bluff)).sum() / (mass * weak_a).sum()), 3),
    }
    for c, r in zip(("new", "familiar"), last):
        se = (r["high"] - r["low"]) / 3.92 * np.sqrt(rehearsal_spots / report[name]["sealed"]["spots"])
        errors[name, c] = se
        report[name][f"expected 95% interval, {c} cards, plus or minus points"] = round(196 * se, 1)
for c in ("new", "familiar"):
    e = np.hypot(errors["leduc5", c], errors["leduc8", c]) / 2
    report[f"both games, {c} cards"] = {"95% interval, plus or minus points": round(196 * e, 1), "97.5% interval, plus or minus points": round(224 * e, 1)}

g = liars_dice()
k = bid_key(g, np.load(ROOT / "data/liars_dice_sigma.npy"), 1e-6)
used = (k.odds > 0.02) & (k.odds < 0.98)
ids = g.decision_ids
sealed["liars_dice"] = choose(ids, *(np.bincount(k.node[used & m], minlength=len(g.nodes))[ids] for m in (k.bluff, k.strong)))
shut = np.isin(k.node, sealed["liars_dice"])
report["liars_dice"] = {
    "biddings in play": int(len(np.unique(k.node))), "sealed": int(len(np.unique(k.node[shut]))),
    "mixed bluffing bids, open and sealed": [int((used & k.bluff & ~shut).sum()), int((used & k.bluff & shut).sum())],
    "mixed honest bids, open and sealed": [int((used & k.strong & ~shut).sum()), int((used & k.strong & shut).sum())],
    "bids that are bluffs, per 100 bids": round(float(100 * (k.reach * k.odds)[k.bluff].sum() / (k.reach * k.odds).sum()), 1)}
FILE.write_text(json.dumps(sealed) + "\n")
(ROOT / "results/07_seal_and_size.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
