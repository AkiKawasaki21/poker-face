"""Seal half of each confirmation game and work out how sharp the final test can be.
Reads only the solved games, never a network. A usable comparison is a spot where
perfect play makes the claim (raise, or a given bid) between 2% and 98% of the time."""
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from pokerface.beyond import odds_bin
from pokerface.bluffs import classify
from pokerface.dice_key import bid_key
from pokerface.labels import STRONG_ABOVE, answer_key
from pokerface.locked import FILE, choose
from pokerface.tree import RAISE, leduc, liars_dice

ROOT = Path(__file__).resolve().parents[1]
MIN_REACH = 1e-6


def pairs_worth(z, odds, claim):
    """Matched weak/strong comparisons these spots are worth, after overlap weighting
    on raise odds and on which claim it is."""
    if z.all() or not z.any():
        return 0.0
    X = np.concatenate([np.eye(5)[odds_bin(odds)], np.eye(13)[claim]], 1)
    e = LogisticRegression(alpha=1e-3, max_iter=5000).fit(X, z).predict_proba(X)[:, 1]
    w = np.where(z, 1 - e, e)
    return float(1 / sum((w[s] ** 2).sum() / w[s].sum() ** 2 for s in (z, ~z)))


def usable(name):
    if name == "liars_dice":
        g = liars_dice()
        k = bid_key(g, np.load(ROOT / "data/liars_dice_sigma.npy"), MIN_REACH)
        m = (k.odds > 0.02) & (k.odds < 0.98) & (k.bluff | k.strong)
        extra = {"bids that are bluffs, per 100 bids": float(100 * (k.reach * k.odds)[k.bluff].sum() / (k.reach * k.odds).sum()),
                 "weak bids that are not bluffs by definition B": int(((k.true < 0.45) & ~k.bluff & (k.odds > 0.01)).sum())}
        return g, k.node[m], k.bluff[m], k.odds[m], k.bid[m], extra
    g = leduc(int(name[5:]))
    k = answer_key(g, np.load(ROOT / f"data/{name}_sigma.npy"))
    p = k.prob[:, RAISE]
    bluff = classify(g, k).needs_fold
    m = (k.reach > MIN_REACH) & (p > 0.02) & (p < 0.98) & (bluff | (k.strength > STRONG_ABOVE))
    return g, k.node[m], bluff[m], p[m], np.zeros(m.sum(), int), {}


pilot = [json.loads((ROOT / f"results/06_pilot_controls_{r}.json").read_text())["trained, layer 3 | hand (weak or strong) | whole step"]
         for r in ("pilot_mixed", "pilot_shuffled")]
g3 = usable("leduc3")
pairs3 = pairs_worth(g3[2], g3[3], g3[4])
spread = np.mean([(p["high"] - p["low"]) / 3.92 for p in pilot]) * np.sqrt(pairs3)  # pilot noise per matched pair
sealed, report = {}, {"leduc3 (exploration only)": {"weak": int(g3[2].sum()), "strong": int((~g3[2]).sum()), "matched pairs": round(pairs3, 1)}}
errors = []
for name in ("leduc5", "leduc8", "liars_dice"):
    g, node, weak, odds, claim, extra = usable(name)
    ids = g.decision_ids
    sealed[name] = choose(ids, *(np.bincount(node[s], minlength=len(g.nodes))[ids] for s in (weak, ~weak)))
    shut = np.isin(node, sealed[name])
    report[name] = extra | {
        half: {"weak": int((weak & m).sum()), "strong": int((~weak & m).sum()), "public situations": int(len(np.unique(node[m]))),
               "matched pairs": round(pairs_worth(weak[m], odds[m], claim[m]), 1)}
        for half, m in (("open", ~shut), ("sealed", shut))}
    se = spread / np.sqrt(report[name]["sealed"]["matched pairs"])
    errors.append(se)
    report[name]["expected 95% interval, plus or minus points"] = round(196 * se, 1)
pooled = np.sqrt(np.sum(np.square(errors))) / 3
report["pooled over three games"] = {"expected 95% interval, plus or minus points": round(196 * pooled, 1),
                                     "expected 97.5% interval, plus or minus points": round(224 * pooled, 1)}
FILE.write_text(json.dumps(sealed) + "\n")
(ROOT / "results/07_seal_and_size.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
