"""Prove which stages are finished. Usage: check_stages.py 1   or   check_stages.py 2 3 4open
or   check_stages.py 2 3 4 5 6. "4open" is stage 4 without the sealed half: detectors on the
open half and a full rehearsal of the final test on 6 ranks. It also proves the seal is shut.

Recomputes what is cheap (solutions, network scores, sealed list) and checks that every
result PLAN.md asks for exists, has enough seeds and carries intervals. The last line is
"ALL CHECKS PASSED: stages ..." only if every check passes.
"""
import json, os, shutil, subprocess, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GAMES = ("leduc3", "leduc5", "leduc8", "liars_dice")
VERDICTS = ("YES", "YES, BUT FAINT", "CARD BY CARD", "NO", "UNCLEAR")
LABELS = ("hand only", "hand + move", "extra signal")
CONTROLS = {"which move", "betting odds", "private number", "steepness", "highest sureness", "output curve", "output curve in detail", "raw inputs", "shuffled labels", "untrained"}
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
    from pokerface.solutions import STAKES, leduc_name
    from pokerface.tree import leduc, liars_dice
    out = [("leduc3", leduc(3), f"{leduc_name(3)}_sigma.npy"), ("liars_dice", liars_dice(), "liars_dice_sigma.npy")]
    return out + [(leduc_name(r, s), leduc(r, s), f"{leduc_name(r, s)}_sigma.npy") for r in (5, 8) for s in STAKES]


def stage1():
    from pokerface import cfr
    for f in ("RELATED.md", "PLAN.md", "DECISIONS.md", "EXPLAIN.md", "LOG.md", "sealed.json"):
        check(f"{f} exists", (ROOT / f).exists())
    _, g, file = solved_games()[0]
    loss = cfr.exploitability(g, np.load(ROOT / "data" / file))
    said = load("01_solve_games.json")["3 ranks, standard stakes"]
    check("perfect play in 3-rank Leduc, recomputed", loss < 1e-5, f"{loss:.7f} chips per hand")
    check("OpenSpiel agrees", abs(said["exploitability_openspiel"] - loss) < 1e-7, f"{said['exploitability_openspiel']:.7f}")
    t = load("03_quicktest_detectors.json")["default"]
    names = ("bluffs", "strong raises", "honest, same cards and betting")
    for row in ("simple, all layers", "better, all layers", "better, last layer"):
        check(f"quick test, {row}", all(has_interval(t[row][n]) for n in names),
              " / ".join(f"{100 * t[row][n]['rate']:.0f}% [{100 * t[row][n]['low']:.0f}, {100 * t[row][n]['high']:.0f}]" for n in names))


    clean_copy()


def clean_copy():
    """Clone the repo, which has no data folder, solve everything again there, and compare."""
    copy = ROOT / ".cache/clean_copy"
    shutil.rmtree(copy, ignore_errors=True)
    subprocess.run(["git", "clone", "-q", "--no-hardlinks", str(ROOT), str(copy)], check=True)
    check("clean copy starts without data", not (copy / "data").exists())
    files = ["results/01_solve_games.json", "results/04_compare_definitions.json", "results/07_seal_and_size.json",
             "results/08_example_hands.json", "sealed.json"]
    for f in files:
        (copy / f).unlink()
    env = {**os.environ, "PYTHONPATH": str(copy)}
    start = lambda name: subprocess.Popen([sys.executable, f"scripts/{name}.py"], cwd=copy, env=env, stdout=subprocess.DEVNULL,
                                          stderr=subprocess.PIPE, text=True)
    for group in (["01_solve_games"], ["04_compare_definitions", "07_seal_and_size", "08_example_hands"]):
        for name, p in [(n, start(n)) for n in group]:
            err = p.communicate()[1].strip().splitlines()
            check(f"clean copy: script {name} runs", p.returncode == 0, err[-1] if p.returncode and err else "")
    for f in files:
        same = (copy / f).exists() and json.loads((copy / f).read_text()) == json.loads((ROOT / f).read_text())
        check(f"clean copy: {f} comes out identical", same)
    shutil.rmtree(copy, ignore_errors=True)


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
        check(f"{name}: slow card-by-card check", d.get("slow_rows", 0) >= 50 and d.get("slow_max_error", 1) < 1e-9
              and d.get("slow_labels_wrong", 1) == 0, f"{d.get('slow_rows')} situations")
        key = ROOT / f"data/key_{name}.npz"
        need = {"true", "odds", "bluff"} if name == "liars_dice" else {"strength", "prob", "value", "A_weak_raise", "B_needs_a_fold", "C_false_story"}
        check(f"{name}: key saved", key.exists() and need <= set(np.load(key).files))


def stage3():
    from pokerface.stage3 import rescore  # one network, scored again from its saved weights
    r = load("stage3.json")
    check("stage3.json exists", r is not None)
    if r is None:
        return
    main = ("leduc5", "leduc8")
    for kind, names in (("A", GAMES), ("B", GAMES), ("both", ("leduc5", "liars_dice")), ("C", main), ("D", main)):
        for name in names:
            loss = r[kind][name]
            check(f"type {kind}, {name}: 10+ seeds", len(loss) >= 10, f"median exact loss {np.median(loss):.4f}")
            s = int(np.random.default_rng().integers(len(loss)))
            check(f"type {kind}, {name}: seed {s} rescored", abs(rescore(kind, name, s) - loss[s]) < 1e-4)


def detectors(r, kinds):
    """What stage 4 owes for every detector, on whichever half it was measured."""
    for kind in kinds:
        found = r["detectors"][kind]
        check(f"type {kind}: at least 7 detectors", len(found) >= 7)
        for d, row in found.items():
            check(f"type {kind}, {d}: checks, baselines and label",
                  all(has_interval(row["checks"].get(c)) for c in ("strong raises", "same cards", "unseen situations"))
                  and all(has_interval(row["baselines"].get(b)) for b in ("raw inputs", "untrained", "shuffled")) and row["label"] in LABELS,
                  f"fair score {100 * row['checks']['unseen situations']['score']:.0f}%, reads {row['label']}")
        check(f"type {kind}: does it help?", has_interval(r["helps"][kind]), "yes" if r["helps"][kind]["yes"] else "no")
    for kind in ("A", "B"):
        dice = r["dice checks"][kind]
        check(f"type {kind}: 6 detectors checked in {r['dice']}", len(dice) >= 6 and all(has_interval(x) for d in dice.values() for x in d["checks"].values()))
    check("all detectors tried on a game they never trained on", len(r["unseen game"]) >= 7 and all(map(has_interval, r["unseen game"].values())))


def main_tests(r):
    for kind in ("A", "B", "C", "D"):
        v = r["main"][kind]
        check(f"main test, type {kind}", has_interval(v) and v["verdict"] in VERDICTS,
              f"{v['verdict']}  {100 * v['score']:.0f}% [{100 * v['low']:.0f}, {100 * v['high']:.0f}] on {v['spots']} spots")
        check(f"controls, type {kind}", set(v["controls"]) >= CONTROLS and all(map(has_interval, v["controls"].values())))
        check(f"weighing the pairs, type {kind}", set(v["kept after weighing"]) == set(r["games"]),
              ", ".join(f"{100 * x:.0f}% of their worth kept in {g}" for g, x in v["kept after weighing"].items()))
        old = v["plain scoring"]
        check(f"main test, type {kind}, scored as planned at STOP 1", has_interval(old) and old["verdict"] in VERDICTS, old["verdict"])
    check("types C and D don't decide", r["decides"] == ["A", "B"])


def final(f):
    """What the final test owes, in the rehearsal and for real."""
    main_tests(f)
    for kind, planted in f["planted"].items():
        check(f"planted signals, type {kind}", len(planted) >= 4 and all(has_interval(x) and "found" in x for x in planted.values()),
              ", ".join(f"{size}: found {100 * x['found']:.0f}%" for size, x in planted.items()))
    check("signals were planted in all four types", set(f["planted"]) == {"A", "B", "C", "D"})
    detectors(f, ("A", "B", "C", "D"))


def false_alarms():
    """Would the main test invent a signal? (scripts 12 and 18)"""
    made_up, curves = load("12_false_alarms.json"), load("18_dull_worlds.json")
    studies = [x["fair scoring"] for x in made_up["invented networks"].values()]
    yes, n = sum(x["verdicts"]["YES"] + x["verdicts"]["YES, BUT FAINT"] for x in studies), sum(x["studies"] for x in studies)
    check("invented networks: a false yes in at most 1% of studies", n >= 600 and yes <= 0.01 * n, f"{yes} in {n}")
    words = [v for kind in curves["types"].values() for world in kind.values() for v in world["fair scoring"]["verdicts"]]
    check("dull activity on real output curves never passes", len(curves["types"]) == 4 and set(words) <= {"NO", "UNCLEAR"}, ", ".join(sorted(set(words))))


def stage4open():
    r, f = load("stage4_open.json"), load("final_rehearsal.json")
    check("stage4_open.json and final_rehearsal.json exist", r is not None and f is not None)
    check("the sealed half has not been opened", load("final.json") is None and not (ROOT / "runs/measured/real_final").exists())
    if r is None or f is None:
        return
    print("  open half of the study")
    check("both games, 10 networks each", r["games"] == ["leduc5", "leduc8"] and r["networks per game"] >= 10 and r["mode"] == "open")
    main_tests(r)
    false_alarms()
    check("the reasons for controls off 50% were tested (script 19)", load("19_why_controls.json") is not None)
    for control, why in r["controls off 50%"].items():
        check(f"control off 50% on the open half is explained: type {control}", bool(why), why)
    detectors(r, ("A", "B"))
    print("  final test, rehearsed on 6 ranks")
    check("rehearsed on 6 ranks only", f["games"] == ["leduc6"] and f["mode"] == "final")
    final(f)


def stage4():
    f = load("final.json")
    check("final.json exists", f is not None)
    if f is None:
        return
    check("run on the sealed half of both games", f["games"] == ["leduc5", "leduc8"] and f["mode"] == "final" and f["networks per game"] >= 10)
    final(f)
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
