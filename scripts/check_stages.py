"""Prove which stages are finished. Usage: check_stages.py 1   or   check_stages.py 2 3 4 5 6

Recomputes what is cheap (solutions, network scores, sealed list) and checks that every
result PLAN.md asks for exists, has enough seeds and carries intervals. The last line is
"ALL CHECKS PASSED: stages ..." only if every check passes.
"""
import json, subprocess, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GAMES = ("leduc3", "leduc5", "leduc8", "liars_dice")
VERDICTS = ("YES", "YES, BUT FAINT", "CARD BY CARD", "NO", "UNCLEAR")
fails = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}")
    if not ok:
        fails.append(name)


def load(name):
    p = ROOT / "results" / name
    return json.loads(p.read_text()) if p.exists() else None


def has_interval(d):
    return isinstance(d, dict) and {"low", "high"} <= set(d) and d["low"] <= d["high"]


def solved_games():
    """(name, game, file) for every game the study needs: 1 + 12 + 12 + 1."""
    from pokerface.family import STAKES
    from pokerface.tree import leduc, liars_dice
    out = [("leduc3", leduc(3), "leduc3_sigma.npy"), ("liars_dice", liars_dice(), "liars_dice_sigma.npy")]
    return out + [(f"leduc{r}_{a}_{b}", leduc(r, (a, b)), f"leduc{r}_{a}_{b}_sigma.npy") for r in (5, 8) for a, b in STAKES]


def stage1():
    from pokerface import cfr
    for f in ("RELATED.md", "PLAN.md", "DECISIONS.md", "EXPLAIN.md", "LOG.md", "sealed.json"):
        check(f"{f} exists", (ROOT / f).exists())
    _, g, file = solved_games()[0]
    loss = cfr.exploitability(g, np.load(ROOT / "data" / file))
    said = load("01_solve_leduc3.json")
    check("perfect play in 3-rank Leduc, recomputed", loss < 1e-5, f"{loss:.7f} chips per hand")
    check("OpenSpiel agrees", abs(said["exploitability_openspiel"] - loss) < 1e-7, f"{said['exploitability_openspiel']:.7f}")
    t = load("03_quicktest_detectors.json")["default"]
    names = ("bluffs", "strong raises", "honest, same cards and betting")
    for row in ("simple, all layers", "better, all layers", "better, last layer"):
        check(f"quick test, {row}", all(has_interval(t[row][n]) for n in names),
              " / ".join(f"{100 * t[row][n]['rate']:.0f}% [{100 * t[row][n]['low']:.0f}, {100 * t[row][n]['high']:.0f}]" for n in names))


def stage2():
    r = load("stage2.json")
    check("stage2.json exists", r is not None)
    if r is None:
        return
    from pokerface import cfr
    for name, g, file in solved_games():
        d, path = r["games"].get(name, {}), ROOT / "data" / file
        loss = cfr.exploitability(g, np.load(path)) if path.exists() else np.inf
        check(f"{name}: exact loss recomputed", loss <= 1e-5, f"{loss:.2e}")
        check(f"{name}: second method agrees ({d.get('second_method')})",
              abs(d.get("loss_second", 9) - loss) < 1e-7 and abs(d.get("value_second", 9) - d.get("value", 0)) < 1e-5)
        check(f"{name}: slow card-by-card check", d.get("slow_rows", 0) >= 50 and d.get("slow_max_error", 1) < 1e-9)
        check(f"{name}: key saved", (ROOT / f"data/key_{name}.npz").exists())


def stage3():
    from pokerface.stage3 import rescore  # one network, scored again from its saved weights
    r = load("stage3.json")
    check("stage3.json exists", r is not None)
    if r is None:
        return
    for kind, names in (("A", GAMES), ("B", GAMES), ("both", ("leduc5", "liars_dice"))):
        for name in names:
            loss = r[kind][name]
            check(f"type {kind}, {name}: 10+ seeds", len(loss) >= 10, f"median exact loss {np.median(loss):.4f}")
            s = int(np.random.default_rng().integers(len(loss)))
            check(f"type {kind}, {name}: seed {s} rescored", abs(rescore(kind, name, s) - loss[s]) < 1e-6)


def stage4():
    r, f = load("stage4.json"), load("final.json")
    check("stage4.json and final.json exist", r is not None and f is not None)
    if r is None or f is None:
        return
    check("at least 7 detectors", len(r["detectors"]) >= 7, ", ".join(r["detectors"]))
    for d, row in r["detectors"].items():
        for c in ("strong raises", "same cards", "unseen situations", "unseen game"):
            check(f"{d}: {c}", has_interval(row["checks"].get(c)))
        check(f"{d}: weak baselines", {"raw inputs", "untrained", "shuffled"} <= set(row["baselines"]))
        check(f"{d}: label", row["label"] in ("hand only", "hand + move", "bluff"), row["label"])
    for kind in ("A", "B"):
        v = f["main"][kind]
        check(f"main test, type {kind}", has_interval(v) and v["verdict"] in VERDICTS,
              f"{v['verdict']}  {100 * v['score']:.0f}% [{100 * v['low']:.0f}, {100 * v['high']:.0f}]")
        dull = f["dull"][kind]
        check(f"dull readers, type {kind}", set(dull) >= {"which move", "betting odds", "private number", "steepness", "raw inputs",
                                                          "shuffled labels", "untrained"} and all(has_interval(x) for x in dull.values()))
        planted = f["planted"][kind]
        check(f"planted signals, type {kind}", len(planted) >= 4 and all(has_interval(x) and "found" in x for x in planted.values()),
              ", ".join(f"{size}: found {100 * x['found']:.0f}%" for size, x in planted.items()))
    check("does it help?", has_interval(f["helps"]))
    check("the rules in PLAN.md were committed before the final test and are unchanged", rules_unchanged_since(f["started"]))


def rules_unchanged_since(started):
    """Sections 1 to 12 must read the same now as in the last commit before the final test."""
    run = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    last = run("rev-list", "-1", f"--before=@{int(started)}", "HEAD", "--", "PLAN.md")
    rules = lambda text: text.split("\n## 13.")[0].strip()
    return bool(last) and rules(run("show", f"{last}:PLAN.md")) == rules((ROOT / "PLAN.md").read_text())


def stage5():
    r = load("stage5.json")
    check("stage5.json exists", r is not None)
    for kind in ("A", "B") if r else ():
        for m in ("bluffs", "strong raises", "exact loss"):
            check(f"type {kind}: change in {m}", has_interval(r[kind][m]))
        check(f"type {kind}: 200 random directions", r[kind]["random_directions"] >= 200)
        check(f"type {kind}: verdict", r[kind]["verdict"] in ("USED", "NOT SHOWN TO BE USED"), r[kind]["verdict"])


def stage6():
    r = load("stage6.json")
    check("stage6.json exists", r is not None)
    allowed = {"STOPPED BLUFFING", "HID FROM THIS DETECTOR", "REALLY HID", "CAUGHT", "MIXED"}
    for name, s in (r["settings"].items() if r else ()):
        check(f"hide and seek, {name}", len(s["outcomes"]) >= 10 and set(s["outcomes"]) <= allowed and s["verdict"] in allowed, s["verdict"])


def tidy():
    run = lambda *a: subprocess.run(a, cwd=ROOT, capture_output=True, text=True).stdout.strip()
    check("everything committed", run("git", "status", "--porcelain") == "")
    check("everything pushed", run("git", "rev-parse", "HEAD") == run("git", "rev-parse", "@{u}"))
    check("no co-author lines", "co-authored-by" not in run("git", "log", "--format=%B").lower())
    tests = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, capture_output=True, text=True)
    check("all tests pass", tests.returncode == 0, tests.stdout.strip().splitlines()[-1])


if __name__ == "__main__":
    stages = sys.argv[1:] or ["1"]
    for s in stages:
        print(f"\nStage {s}")
        try:
            globals()[f"stage{s}"]()
        except Exception as e:  # a missing piece is a failed check, not a crash
            check(f"stage {s} could be checked", False, f"{type(e).__name__}: {e}")
    print("\nHousekeeping")
    tidy()
    print(f"\nALL CHECKS PASSED: stages {' '.join(stages)}" if not fails else f"\n{len(fails)} CHECKS FAILED")
    sys.exit(bool(fails))
