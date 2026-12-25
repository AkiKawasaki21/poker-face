"""How often do the three definitions agree, in perfect play? Exact, no sampling."""
import json
from pathlib import Path
import numpy as np
from pokerface.bluffs import classify
from pokerface.labels import answer_key, describe
from pokerface.solutions import leduc_solution
from pokerface.tree import RAISE

ROOT = Path(__file__).resolve().parents[1]
out = {}
for ranks in (3, 5, 8):
    g, sigma = leduc_solution(ranks)
    key = answer_key(g, sigma)
    b = classify(g, key)
    p = key.prob[:, RAISE]
    seen = (key.reach > 1e-6) & key.legal[:, RAISE]
    used = seen & (p > 0.01)
    mass = key.reach * p * seen
    sets = {"A weak raise": b.weak_raise, "B needs a fold": b.needs_fold, "C false story": b.false_story}
    raises = mass.sum()
    mixes = seen & (p > 0.02) & (p < 0.98)
    row = {
        "situations_with_a_raise_available": int(seen.sum()),
        "raises_per_hand_dealt": float(raises),
        "strong_raise_situations": int((used & (key.strength > 0.55)).sum()),
        "weak_situations_that_mix": int((mixes & b.weak_raise).sum()),
        "strong_situations_that_mix": int((mixes & (key.strength > 0.55)).sum()),
    }
    for name, s in sets.items():
        row[name] = {
            "situations": int((used & s).sum()),
            "per_100_hands": float(100 * (mass * s).sum()),
            "share_of_raises": float((mass * s).sum() / raises),
        }
    row["share_of_A_that_is_B"] = float((mass * (b.weak_raise & b.needs_fold)).sum() / (mass * b.weak_raise).sum())
    row["share_of_A_that_is_C"] = float((mass * (b.weak_raise & b.false_story)).sum() / (mass * b.weak_raise).sum())
    row["share_of_C_that_is_A"] = float((mass * (b.weak_raise & b.false_story)).sum() / (mass * b.false_story).sum())
    row["A_not_B_situations"] = int((used & b.weak_raise & ~b.needs_fold).sum())
    row["A_not_B_after_public_card"] = int((used & b.weak_raise & ~b.needs_fold & (key.board >= 0)).sum())
    row["B_within_0.05_chips_of_the_line"] = int((used & b.weak_raise & (np.abs(b.fold_dependence - 0.05) < 0.05)).sum())
    out[g.name] = row
    if ranks == 3:
        order = np.argsort(-mass)
        print("weak raises in Leduc-3, most common first: strength, odds of raising, chips lost if no fold, story gap")
        for r in [r for r in order if used[r] and (b.weak_raise[r] or b.false_story[r])]:
            tags = "".join(t if s[r] else "-" for t, s in zip("ABC", sets.values()))
            print(f"  {tags} {describe(g, key, r):46s} {key.strength[r]:.3f} raise {p[r]:.3f} "
                  f"per100 {100 * mass[r]:.2f} lost {b.fold_dependence[r]:+.2f} gap {b.story_gap[r]:+.2f}")
(ROOT / "results/04_compare_definitions.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
