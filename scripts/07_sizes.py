"""How many usable situations does each game offer, open and sealed? Reads only the
solved games, never a network. A usable situation is one where perfect play makes
the claim (raise, or a given bid) between 2% and 98% of the time."""
import json
from pathlib import Path
import numpy as np
from pokerface import cfr
from pokerface.bluffs import classify
from pokerface.labels import answer_key
from pokerface.locked import is_locked, locked_mask
from pokerface.tree import RAISE, leduc, liars_dice

ROOT = Path(__file__).resolve().parents[1]
MIN_REACH = 1e-6


def count(weak, strong, usual, locked):
    out = {}
    for name, m in (("open", ~locked), ("sealed", locked)):
        out[name] = {"weak, usual": int((weak & usual & m).sum()), "weak, unusual": int((weak & ~usual & m).sum()),
                     "strong, usual": int((strong & usual & m).sum()), "strong, unusual": int((strong & ~usual & m).sum())}
    return out


res = {}
for r in (3, 5, 8):
    g = leduc(r)
    key = answer_key(g, np.load(ROOT / f"data/leduc{r}_sigma.npy"))
    p = key.prob[:, RAISE]
    mix = (key.reach > MIN_REACH) & (p > 0.02) & (p < 0.98)
    res[g.name] = count(classify(g, key).needs_fold & mix, (key.strength > 0.55) & mix, p > 0.5, locked_mask(g, key.node))

g = liars_dice()
sigma = np.load(ROOT / "data/liars_dice_sigma.npy")
reach = cfr.reach_of(g, sigma)
F, die = 6, np.arange(6)
rows = []
bluff_share = np.zeros(2)
for i in g.decision_ids:
    n = g.nodes[i]
    opp = reach[i, 1 - n.player]
    if opp.sum() / 36 < 1e-12:
        continue
    q = opp / opp.sum()
    for h in range(6):
        w = reach[i, n.player, h] * opp.sum() / 36
        if w < MIN_REACH:
            continue
        for s, b in enumerate(n.actions):
            if b == g.meta["challenge"]:
                continue
            shows = lambda d: (d == b % F) | (d == F - 1)
            true = float(q[(shows(h) * 1 + shows(die) * 1) >= b // F + 1].sum())
            odds = sigma[i, h, s]
            bluff_share += [w * odds * (true < 0.45), w * odds]
            if 0.02 < odds < 0.98:
                rows.append((i, h, b, true, odds))
i, h, b, true, odds = map(np.array, zip(*rows))
lock = np.array([is_locked(g, int(x)) for x in i])
res["liars_dice"] = count(true < 0.45, true > 0.55, odds > 0.5, lock) | {
    "share_of_bids_that_are_bluffs": float(bluff_share[0] / bluff_share[1]),
    "bids_with_both_kinds": sorted(int(x) for x in set(b[true < 0.45]) & set(b[true > 0.55])),
    "public_situations_in_play": int(len(np.unique(i)))}
(ROOT / "results/07_sizes.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
