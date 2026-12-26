"""Write the findings into README.md, straight from the files in results/. No number is typed by hand.
    22_findings.py          rewrites the part of README.md between the two marks
    22_findings.py --check  only says whether that part is up to date"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- findings: written by scripts/22_findings.py -->", "<!-- end of findings -->"
WHO = {"A": "A: copies perfect play", "B": "B: taught itself"}
READS = {"hand only": "the hand only", "hand + move": "hand + move", "extra signal": "an extra signal"}


def load(name: str) -> dict:
    return json.loads((ROOT / "results" / name).read_text())


def percent(x: dict) -> str:
    return f"{100 * x['score']:.0f}% [{100 * x['low']:.0f}, {100 * x['high']:.0f}]"


def signed(x: float, digits: int = 1) -> str:
    return f"{round(x, digits) + 0.0:+.{digits}f}"  # + 0.0 turns -0.0 into 0.0


def change(x: dict) -> str:
    return f"{signed(100 * x['score'])}% [{signed(100 * x['low'])}, {signed(100 * x['high'])}]"


def table(head: list, rows: list) -> str:
    line = lambda cells: "| " + " | ".join(map(str, cells)) + " |"
    return "\n".join([line(head), line(["---"] * len(head)), *map(line, rows)])


def answer(f: dict) -> str:
    rows = []
    for kind, a in f["answer"].items():
        new, first = f["new networks"]["main"][kind], a["first networks"]
        rows.append([WHO[kind], percent(new), percent(new["familiar cards"]), f"**{a['verdict']}:** {a['in words']}",
                     *(f"{first[how]['verdict']}, {percent(first[how])}" for how in ("new scoring", "old scoring"))])
    b = f["new networks"]["main"]["B"]["weak hand has the higher card"]
    return "\n\n".join(["**Is there an extra signal?** The answer comes from the sealed half and from new networks, trained after the rules were frozen. 50% is guessing.",
                        table(["Networks", "Cards the reader never saw", "Cards it knew", "Answer", "First networks", "First networks, old scoring"], rows),
                        f"In type B, the pairs where the weak hand has the higher card score {percent(b)}. They carry only {100 * b['share of the score']:.0f}% of the score."])


def detectors(f: dict) -> str:
    rows = [[name, percent(d["checks"]["unseen situations"]), *(f"{100 * x['score']:.0f}%" for x in d["alarms"].values()), READS[d["label"]]] for name, d in f["detectors"]["B"].items()]
    return "\n\n".join(["**Which lie detectors read it?** Type B, first networks, sealed half. A fair score of 50% is a coin. \"belief vs move\" is told which move was made, so it starts at 75%.",
                        table(["Detector", "Fair score", "Bluffs flagged", "Strong raises flagged", "Honest moves with the same cards flagged", "Reads"], rows)])


def switched_off(r: dict) -> str:
    rows = [[WHO[kind], what, change(x["bluffs"]), change(x["strong raises"]), signed(x["exact loss"]["score"], 3), x["verdict"].lower()]
            for kind in ("A", "B") for what, x in (("the signal", r[kind]), *((f'"{k}"', v) for k, v in r[kind]["to compare"].items()))]
    return "\n\n".join(["**Does the network use it?** What changes when one direction in the last layer is switched off:",
                        table(["Networks", "Switched off", "Bluffs", "Strong raises", "Exact loss, chips per hand", "By the rule"], rows)])


def in_one_game(s: dict) -> str:
    """One setting of hide and seek in one cell."""
    pc = lambda edge: "none" if edge is None else f"{50 + 100 * edge:.0f}%"
    (b0, b1), (l0, l1), e = s["bluffs per 100 hands, sealed half"], s["exact loss"], s["edges"]
    counts = sorted(((s["outcomes"].count(o), o.lower()) for o in set(s["outcomes"])), reverse=True)
    who = f"{counts[0][0]} of {len(s['outcomes'])}" if s["verdict"] != "MIXED" else ", ".join(f"{n} {o}" for n, o in counts)
    return (f"**{s['verdict']}** ({who}). Bluffs {b0:.1f} → {b1:.1f}. Detector {pc(e['start'])} → {pc(e['end'])}, "
            f"fresh {pc(e['fresh'])}. Loss {l0:.2f} → {l1:.2f}")


def hide_and_seek(r: dict) -> str:
    def rows(group: str, who: str) -> list:
        ways = {}
        for s in r[group].values():
            ways.setdefault((s["detector"], s["how"], s["chips"]), {})[s["game"]] = s
        return [[who, detector, how, f"{chips:g}" if chips else "no penalty", *(in_one_game(games[g]) for g in ("leduc5", "leduc8"))] for (detector, how, chips), games in ways.items()]
    return "\n\n".join(["**Hide and seek.** The networks keep training, and every alarm costs chips. Medians of 10 networks, sealed half. Bluffs are per 100 hands, detectors are given as fair "
                        "scores, and \"fresh\" is a new detector of the same kind, trained at the end. A setting is also MIXED if fewer than 7 of 10 networks agree.",
                        table(["Networks", "Detector", "Version", "Chips per alarm", "5 ranks", "8 ranks"],
                              rows("settings", "B") + rows("control, no penalty", "B") + rows("side comparison, type A", "A"))])


def findings() -> str:
    f = load("final.json")
    parts = [answer(f), detectors(f), switched_off(load("stage5.json"))]
    if (ROOT / "results/stage6.json").exists():
        parts.append(hide_and_seek(load("stage6.json")))
    return "\n\n".join([START, *parts, END])


if __name__ == "__main__":
    path = ROOT / "README.md"
    text = path.read_text()
    old = text[text.index(START) : text.index(END) + len(END)]
    if "--check" in sys.argv:
        sys.exit(0 if old == findings() else "README.md is out of date: run scripts/22_findings.py")
    path.write_text(text.replace(old, findings()))
