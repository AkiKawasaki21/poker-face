"""Prove which stages are finished. Usage: check_stages.py 1   or   check_stages.py 2 3 3new 4open
or   check_stages.py 2 3 4 5 6 7. "4open" is stage 4 without the sealed half: detectors on the
open half and a full rehearsal of the final test on 6 ranks. It also proves the seal is shut.
"3new" is about the 40 new networks that give the answer: trained after the rules were frozen,
and nothing has looked inside them yet. Stage 4 checks that too.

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


def stage3new():
    """The new networks that give the answer to types A and B."""
    from pokerface.frozen import birth, changed, git
    from pokerface.stage3 import folder, rescore
    from pokerface.study import REAL
    r, f = load("new_networks.json"), load("final.json")
    check("new_networks.json exists", r is not None)
    if r is None:
        return
    ours = {folder(kind, name) / f"seed{s}.npz" for kind, name in REAL.new_jobs for s in REAL.new_seeds}
    others = {int(p.stem.removeprefix("seed")) for p in (ROOT / "runs").rglob("seed*.npz") if p not in ours}
    check("their seeds were never used for any other network", len(ours) == 40 and not others & set(REAL.new_seeds), f"seeds {min(REAL.new_seeds)} to {max(REAL.new_seeds)}")
    until = f["commit"] if f else "HEAD"
    for kind, name in REAL.new_jobs:
        loss = r[f"{kind}, {name}"]["exact loss"]
        k = int(np.random.default_rng().integers(len(loss)))
        check(f"new networks, type {kind}, {name}: 10 seeds, one rescored", len(loss) == 10 and abs(rescore(kind, name, REAL.new_seeds[k]) - loss[k]) < 1e-4,
              f"median exact loss {np.median(loss):.4f}")
        births = [birth(folder(kind, name), s) for s in REAL.new_seeds]
        frozen = all(b["commit"] and b["started"] > int(git("show", "-s", "--format=%ct", b["commit"])) and not changed(b["commit"], until) for b in births)
        check(f"new networks, type {kind}, {name}: trained after the rules were pushed, which are unchanged", frozen)
    seen = [p for p in (ROOT / "runs/measured").glob("*/*.pkl") if int(p.stem.split("_")[-1]) in REAL.new_seeds]
    early = [p for p in seen if f is None or p.parent.name != "real_final" or p.stat().st_mtime < f["started"]]
    check("nothing looked inside them before the final test", not early, f"{len(seen)} measured in the final test" if f else "")


def main_tests(r, games, kinds, who=""):
    for kind in kinds:
        v, name = r["main"][kind], f"type {kind}{who}"
        check(f"main test, {name}", has_interval(v) and v["verdict"] in VERDICTS,
              f"{v['verdict']}  {100 * v['score']:.0f}% [{100 * v['low']:.0f}, {100 * v['high']:.0f}] on {v['spots']} spots")
        check(f"controls, {name}", set(v["controls"]) >= CONTROLS and all(map(has_interval, v["controls"].values())))
        check(f"weighing the pairs, {name}", set(v["kept after weighing"]) == set(games),
              ", ".join(f"{100 * x:.0f}% of their worth kept in {g}" for g, x in v["kept after weighing"].items()))
        check(f"wording follows the rule, {name}", v["in words"] == words(v), v["in words"])
        old = v["plain scoring"]
        check(f"main test, {name}, scored as planned at STOP 1", has_interval(old) and old["verdict"] in VERDICTS, old["verdict"])
    for kind, planted in r.get("planted", {}).items():
        check(f"planted signals, type {kind}{who}", len(planted) >= 4 and all(has_interval(x) and "found" in x for x in planted.values()),
              ", ".join(f"{size}: found {100 * x['found']:.0f}%" for size, x in planted.items()))


def words(v):
    """What the verdict is called by the rule in section 7 of PLAN.md, written down a second time on purpose."""
    if not v["verdict"].startswith("YES"):
        return {"NO": "no extra signal", "UNCLEAR": "the test can't tell", "CARD BY CARD": "a separate betting code for each card, but no shared extra signal"}[v["verdict"]]
    x = v["weak hand has the higher card"]
    what = "that depends on hand strength" if x["low"] > 0.5 else "that depends on the own card" if x["high"] < 0.5 else None
    return f"an extra signal {what}" if what else "an extra signal, and we can't tell hand strength from card height"


def the_answer(f):
    """It comes from the new networks. The first lines say whether the first ones agree."""
    check("the result starts by saying whether the two sets agree", next(iter(f)) == "in short" and "agree" in f["in short"][0], f["in short"][0])
    check("only new networks of types A and B give the answer", set(f["answer"]) == set(f["new networks"]["main"]) == {"A", "B"}
          and not set(f["new networks"]["seeds"]) & set(f["seeds"]))
    same = lambda a, b: a.split(",")[0] == b.split(",")[0]
    for kind, a in f["answer"].items():
        new, first = f["new networks"]["main"][kind], f["main"][kind]
        check(f"answer for type {kind} is the new networks' verdict", all(a[k] == new[k] for k in ("verdict", "in words", "score", "low", "high")), f"{a['verdict']}, {a['in words']}")
        ways = {"new scoring": first["verdict"], "old scoring": first["plain scoring"]["verdict"]}
        check(f"first networks next to it, type {kind}", all(a["first networks"][how]["verdict"] == v and a["first networks"][how]["agrees"] == same(a["verdict"], v) for how, v in ways.items()),
              ", ".join(f"{v} with the {how}" for how, v in ways.items()))


def final(f):
    """What the final test owes, in the rehearsal and for real."""
    the_answer(f)
    main_tests(f["new networks"], f["games"], ("A", "B"), ", new networks")
    main_tests(f, f["games"], ("A", "B", "C", "D"))
    check("signals were planted in all types of both sets", set(f["planted"]) == {"A", "B", "C", "D"} and set(f["new networks"]["planted"]) == {"A", "B"})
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
    main_tests(r, r["games"], ("A", "B", "C", "D"))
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
    stage3new()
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
    for kind in ("A", "B") if r else ():
        x = r[kind]
        gap, beats = x["bluffs minus strong raises"], x["random directions it beats"]
        check(f"type {kind}: the verdict follows the rule in section 8", (x["verdict"] == "USED") == (beats >= 0.95 and not gap["low"] <= 0 <= gap["high"]),
              f"beats {100 * beats:.0f}% of the random directions, bluffs minus strong raises {100 * gap['low']:+.1f}% to {100 * gap['high']:+.1f}%")
        check(f"type {kind}: both games, first networks only", len(x["networks"]) == 2 and sum(x["networks"]) >= 15 and r["seeds"] == list(range(10)), f"networks {x['networks']}")
        check(f"type {kind}: the two readers were switched off, too", all(has_interval(x["to compare"][w]["bluffs"]) for w in ("weak hand", "about to bet")))
        check(f"type {kind}: removed up to 10 times, with a fresh reader each time", len(x["round after round"]) == 11 and all(has_interval(y["fresh reader"]) for y in x["round after round"]))
        check(f"type {kind}: side report one layer earlier", x["side report"]["layer 2"]["verdict"] in ("USED", "NOT SHOWN TO BE USED"), x["side report"]["layer 2"]["verdict"])
    for name in ("leduc5", "leduc8") if r else ():
        x = r[f"perfect play in {name}"]
        check(f"price of never bluffing, {name}", x["exact loss"] < 1e-3 < x["exact loss if every bluff becomes its best quiet move"],
              f"{x['exact loss if every bluff becomes its best quiet move']:.3f} chips per hand")


def stage6():
    r = load("stage6.json")
    check("stage6.json exists", r is not None)
    allowed = {"STOPPED BLUFFING", "HID FROM THIS DETECTOR", "REALLY HID", "CAUGHT", "MIXED"}
    for name, s in (r["settings"].items() if r else ()):
        check(f"hide and seek, {name}", len(s["outcomes"]) >= 10 and set(s["outcomes"]) <= allowed and s["verdict"] in allowed, s["verdict"])
    if r is None:
        return
    jobs = {(s["game"], s["detector"], s["how"], s["chips"]) for s in r["settings"].values()}
    games, detectors, how, chips = ({j[i] for j in jobs} for i in range(4))
    final = load("final.json")
    second = "mismatch" if final and final["detectors"]["B"]["mismatch"]["label"] == "extra signal" else "added signals"
    check("every setting of section 9 was run", len(jobs) == 24 and games == {"leduc5", "leduc8"} and detectors == {"better", second} and how == {"fixed", "retrained"} and len(chips) == 3,
          f"{len(jobs)} settings, detectors {', '.join(sorted(detectors))}, {', '.join(f'{c:g}' for c in sorted(chips))} chips")
    count = lambda s, o: s["outcomes"].count(o)
    check("a verdict needs 7 of 10 networks", all(s["verdict"] == next((o for o in allowed if count(s, o) >= 7), "MIXED") for s in r["settings"].values()))
    check("only the first networks were used", r["seeds"] == list(range(10)))
    control, side = r["control, no penalty"], r["side comparison, type A"]
    kinds = {(s["game"], s["detector"], s["how"]) for s in control.values()}
    check("control: the same training without a penalty, for every kind of detector", len(control) == 8 and kinds == {j[:3] for j in jobs}, ", ".join(s["verdict"] for s in control.values()))
    check("side comparison with type A", len(side) == 4, ", ".join(s["verdict"] for s in side.values()))
    everything = [*r["settings"].values(), *control.values(), *side.values()]
    check("10 networks in every setting, none with a missing number", all(len(s["networks"]) == 10 and s["networks with a missing number"] == 0 for s in everything))
    spread = [x for s in everything for k, v in s["intervals"].items() for x in (v.values() if k in ("exact loss", "fair score") else [v])]
    check("95% intervals for every number of every setting", len(spread) == 12 * len(everything) and all(map(has_interval, spread)), f"{len(spread)} intervals")


def stage7():
    """The paper, the demo page and everything for the release. The checks are in stage7/checks.py."""
    from stage7.checks import run
    run(check)


def tidy():
    run = lambda *a: subprocess.run(a, cwd=ROOT, capture_output=True, text=True).stdout.strip()
    check("everything committed", run("git", "status", "--porcelain") == "")
    check("everything pushed", run("git", "rev-parse", "HEAD") == run("git", "rev-parse", "@{u}"))
    check("no co-author lines", "co-authored-by" not in run("git", "log", "--format=%B").lower())
    if "<!-- findings" in (ROOT / "README.md").read_text():
        told = subprocess.run([sys.executable, "scripts/22_findings.py", "--check"], cwd=ROOT, capture_output=True, text=True)
        check("the findings in README.md come from the result files", told.returncode == 0, told.stderr.strip())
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
