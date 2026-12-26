"""Write the findings into README.md, straight from the files in results/. No number is typed by hand.
    22_findings.py          rewrites the part of README.md between the two marks
    22_findings.py --check  only says whether that part is up to date"""
import json, sys
from pathlib import Path

from stage7.how_hidden import WORKS_AGAIN

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- findings: written by scripts/22_findings.py -->", "<!-- end of findings -->"
WHO = {"A": "A: copies perfect play", "B": "B: taught itself"}
READS = {"hand only": "the hand only", "hand + move": "hand + move", "extra signal": "an extra signal"}


def load(name: str) -> dict:
    return json.loads((ROOT / "results" / name).read_text())


def percent(x: dict | None) -> str:
    return "none" if x is None else f"{100 * x['score']:.0f}% [{100 * x['low']:.0f}, {100 * x['high']:.0f}]"


def signed(x: float, digits: int = 1) -> str:
    return f"{round(x, digits) + 0.0:+.{digits}f}"  # + 0.0 turns -0.0 into 0.0


def change(x: dict) -> str:
    return f"{signed(100 * x['score'])}% [{signed(100 * x['low'])}, {signed(100 * x['high'])}]"


def whole(x: dict | None) -> str:
    return "none" if x is None else f"{signed(100 * x['score'], 0)}% [{signed(100 * x['low'], 0)}, {signed(100 * x['high'], 0)}]"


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


def how_sure(r: dict) -> str:
    """What the few comparisons in type A mean (results/few_comparisons.json)."""
    f, d, c = r["few comparisons"], r["difference"], r["comparisons on the open half"]
    share = sum(c["A"].values()) / sum(c["B"].values())
    all_yes = sum(v for k, v in f["with all comparisons"].items() if k.startswith("YES"))
    number = lambda x: f"{signed(100 * x)}"
    return (f"**How sure is the no?** Less sure than it looks. Networks that copy perfect play offer only {100 * share:.0f}% as many comparisons as the self-taught ones. When we took comparisons away from the first self-taught "
            f"networks until they had just as few, their score fell to {100 * f['score']:.0f}%, and the rule said yes in {100 * f['a yes']:.0f}% of {f['tries']} tries, against {100 * all_yes:.0f}% with all of them (open half). So a signal that faint could have been missed in type A. "
            f"And the difference between the two types, {number(d['score'])} [{number(d['low'])}, {number(d['high'])}] points, just includes zero, so it is not shown to be more than chance. Both side reports were specified after the final test and change no verdict.")


def detectors(f: dict, every_bet: float) -> str:
    rows = [[name, percent(d["checks"]["unseen situations"]), f"{100 * d['baselines']['raw inputs']['score']:.0f}%", *(f"{100 * x['score']:.0f}%" for x in d["alarms"].values()), READS[d["label"]]] for name, d in f["detectors"]["B"].items()]
    rows.append(["*a ring at every bet*", f"{100 * every_bet:.0f}%", "", "100%", "100%", "0%", "the move only"])
    dice = lambda kind, name: f"{100 * f['dice checks'][kind][name]['checks']['unseen situations']['score']:.0f}%"
    return "\n\n".join(["**Which lie detectors read it?** Type B, first networks, sealed half. A fair score of 50% is a coin. The shares count every situation alike, however rarely it comes up in play. \"Raw inputs\" is the same recipe without a look inside the network. "
                        "\"belief vs move\" is told which move was made, so it starts at the score of the last row.",
                        table(["Detector", "Fair score", "On the raw inputs", "Bluffs flagged", "Strong raises flagged", "Honest moves with the same cards flagged", "Reads"], rows),
                        f"In Liar's Dice the \"better\" detector is hardly an improvement on the \"simple\" one: {dice('A', 'better')} against {dice('A', 'simple')} in type A, {dice('B', 'better')} against {dice('B', 'simple')} in type B."])


def switched_off(r: dict) -> str:
    rows = [[WHO[kind], what, change(x["bluffs"]), change(x["strong raises"]), signed(x["exact loss"]["score"], 3), x["verdict"].lower()]
            for kind in ("A", "B") for what, x in (("the signal", r[kind]), *((f'"{k}"', v) for k, v in r[kind]["to compare"].items()))]
    two = r["B"]["side report"]["layer 2"]
    return "\n\n".join(["**Does the network use it?** What changes when one direction in the last layer is switched off:",
                        table(["Networks", "Switched off", "Bluffs", "Strong raises", "Exact loss, chips per hand", "By the rule"], rows),
                        f"\"Not shown\" is weak evidence. We compare moments when the network is equally sure, so what we find in the last layer can hardly steer the bet. One layer earlier, switching the signal off changes type B's bluffs by "
                        f"{change(two['bluffs'])} and strong raises by {change(two['strong raises'])}, but {100 * (1 - two['random directions it beats']):.0f}% of the random directions there change bluffs more."])


def hide_and_seek(r: dict) -> str:
    def row(s: dict, networks: str) -> list:
        x, counts = s["intervals"], sorted(((s["outcomes"].count(o), o.lower()) for o in set(s["outcomes"])), reverse=True)
        who = f"{counts[0][0]} of {len(s['outcomes'])}" if s["verdict"] != "MIXED" else ", ".join(f"{n} {o}" for n, o in counts)
        start, end = x["exact loss"]["start"], x["exact loss"]["end"]
        return [f"{s['game'].removeprefix('leduc')}{networks}", s["detector"], s["how"], f"{s['chips']:g}", f"**{s['verdict']}** ({who})", whole(x["change in bluffs"]),
                f"{100 * x['fair score']['start']['score']:.0f}% → {percent(x['fair score']['end'])}", percent(x["fair score"]["fresh"]), percent(x["fair score"]["best fresh"]),
                f"{start['score']:.2f} → {end['score']:.2f} [{end['low']:.2f}, {end['high']:.2f}]"]
    rows = [row(s, networks) for group, networks in (("settings", ""), ("control, no penalty", ""), ("side comparison, type A", ", type A")) for s in r[group].values()]
    return "\n\n".join(["**Hide and seek.** The networks go on training, and every alarm costs chips. Networks of type B unless it says type A. The numbers are medians of 10 networks. Bluffs and fair scores "
                        "come from the sealed half, the exact loss from the whole game. Where two numbers are joined by an arrow, the interval belongs to the second.",
                        "\"Fresh\" is a new detector, trained at the end: one of the same kind, and a small network, the most able one that isn't told the move. 0 chips is the control: one training per game without a "
                        "penalty, looked at by every detector. MIXED also means that fewer than 7 of 10 networks agree.",
                        table(["Ranks", "Detector", "Version", "Chips per alarm", "Outcome", "Change in bluffs", "Fair score of the detector", "Fresh detector", "Fresh small network", "Exact loss, chips per hand"], rows)])


def span(values, digits: int = 0, unit: str = "%") -> str:
    """The smallest and the largest of several numbers."""
    low, high = f"{min(values):.{digits}f}", f"{max(values):.{digits}f}"
    return f"{low}{unit}" if low == high else f"{low} to {high}{unit}"


def how_they_hide(r: dict) -> str:
    fixed = [s for s in r["settings"].values() if s["how"] == "fixed"]
    better, weaker = ([s for s in fixed if s["detector"] == d and s["type"] == "B" and s["chips"]] for d in ("better", "mismatch"))
    get = lambda k, sub="score", ss=better: [100 * s[k][sub] for s in ss]
    number = lambda x: f"{signed(x['score'])} [{signed(x['low'])}, {signed(x['high'])}]"
    rows = [[f"{s['game'].removeprefix('leduc')}{', type A' if s['type'] == 'A' else ''}", s["detector"], f"{s['chips']:g}", f"{100 * s['ranking at the start']['score']:.0f}% → {percent(s['ranking at the end'])}",
             percent(s["fair score at the start"]), percent(s["old level"]), percent(s["new level"]), percent(s["fresh detector"]), f"{100 * s['edge back']:.0f}%", number(s["shift of the score"]), percent(s["the same for every move"])] for s in fixed]
    return "\n\n".join([
        "**How do they hide?** They partly silence the detector and partly scramble it. A detector gives every move a score and rings above a fixed level. Against the \"better\" detector that never changes, "
        "self-taught networks push the score of nearly every move below that level, bluff or not. That is the silence. "
        f"Setting the level again on the open half brings back only {span([100 * s['edge back'] for s in better])} of the detector's edge, less than the {100 * WORKS_AGAIN:.0f}% we had asked for, because the order suffers, too: "
        f"if you ignore the level, the old detector still puts a bluff above another move {span(get('ranking at the end'))} of the time, but it was {span(get('ranking at the start'))} at the start. "
        f"A freshly trained detector is back at {span(get('fresh detector'))}. (Each range runs over {len(better)} settings: two games, three prices.) Against the weaker \"mismatch\" detector a new level is enough in "
        f"{sum(s['works again'] for s in weaker)} of {len(weaker)} settings.",
        "<details><summary>All settings with a detector that never changes (a side report that changes no verdict)</summary>",
        "\"Order\" is how often a bluff scores above another move, ignoring the alarm level. The next four columns are fair scores. The score moves in units of its usual spread. The last column is how much of the mean squared change is one shift shared by all moves; it grows with the size of the shift. 0 chips is the control.",
        table(["Ranks", "Detector", "Chips per alarm", "Order", "At the start", "Old level", "New level", "Fresh detector", "Edge back with the new level", "Score moved by", "The same for every move"], rows), "</details>"])


def findings() -> str:
    f = load("final.json")
    brackets = ("Every number here is written by a script. Square brackets are 95% intervals that draw whole spots and whole networks again. In the first table they are 97.5% intervals, "
                "because two main tests share the 5% chance of a false yes.")
    parts = [brackets, answer(f), how_sure(load("few_comparisons.json")), detectors(f, load("setup.json")["fair score of an alarm at every bet"]), switched_off(load("stage5.json"))]
    if (ROOT / "results/stage6.json").exists():
        parts.append(hide_and_seek(load("stage6.json")))
    if (ROOT / "results/how_they_hide.json").exists():
        parts.append(how_they_hide(load("how_they_hide.json")))
    return "\n\n".join([START, *parts, END])


if __name__ == "__main__":
    path = ROOT / "README.md"
    text = path.read_text()
    old = text[text.index(START) : text.index(END) + len(END)]
    if "--check" in sys.argv:
        sys.exit(0 if old == findings() else "README.md is out of date: run scripts/22_findings.py")
    path.write_text(text.replace(old, findings()))
