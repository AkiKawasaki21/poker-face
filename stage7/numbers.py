"""Every number the paper and the page show, taken from the files in results/. Nothing is typed by hand."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve")
WORKS_AGAIN = 0.8  # checked against stage7/how_hidden.py in tests/test_paper.py, which would load torch here
DETECTORS = ("simple", "average difference", "mismatch", "added signals", "better", "small network", "belief vs move")
GAMES = {"leduc5": "5", "leduc8": "8"}


def load(name: str) -> dict:
    return json.loads((ROOT / "results" / name).read_text())


def minus(text: str) -> str:
    return text.replace("-", "−")


def pc(x: float, digits: int = 0) -> str:
    return f"{100 * x:.{digits}f}%"


def score(x: dict) -> str:
    return f"{100 * x['score']:.0f}% [{100 * x['low']:.0f}, {100 * x['high']:.0f}]"


def signed(x: float, digits: int = 0) -> str:
    return minus(f"{round(x, digits) + 0.0:+.{digits}f}")


def change(x: dict, digits: int = 0) -> str:
    return f"{signed(100 * x['score'], digits)}% [{signed(100 * x['low'], digits)}, {signed(100 * x['high'], digits)}]"


def points(x: dict) -> str:
    return change(x, 1).replace("%", "")


def chips(x: dict) -> str:
    return f"{signed(x['score'], 3)} [{signed(x['low'], 3)}, {signed(x['high'], 3)}]"


def span(values, digits: int = 0, unit: str = "%") -> str:
    low, high = f"{min(values):.{digits}f}", f"{max(values):.{digits}f}"
    return f"{low}{unit}" if low == high else f"{low} to {high}{unit}"


def signed_span(values, digits: int = 0) -> str:
    return f"{signed(min(values), digits)}% to {signed(max(values), digits)}%"


def searched() -> str:
    """The day the literature was opened last, in words."""
    day = date.fromisoformat(max(w["opened"] for w in json.loads((ROOT / "paper/opened.json").read_text()).values()))
    return f"{day.day} {day:%B %Y}"


def setup() -> dict:
    s, three = load("setup.json"), load("stage3.json")
    median = lambda kind, game: f"{np.median(three[kind][game]):.2f}"
    five, eight = s["games"]["leduc5"], s["games"]["leduc8"]
    return {"ranks.small": str(five["ranks"]), "ranks.large": str(eight["ranks"]), "cards.small": str(five["cards"]), "stakes": str(s["stakes"]), "games": str(s["solved games"]), "suits": str(s["suits"]),
            "bet.first": str(s["standard bets"][0]), "bet.second": str(s["standard bets"][1]), "ante": str(s["ante"]), "raises": str(s["raises per round"]),
            "solved.below": f"{s['limit for a solved game']:.5f}", "layers": str(s["network"]["layers"]), "units": str(s["network"]["units"]),
            "networks": str(s["networks per type and game"]), "new": str(4 * s["new networks per type and game"]), "weak": pc(s["weak below"]), "strong": pc(s["strong above"]), "margin": f"{s['bluff margin in chips']:g}",
            "level": f"{s['level of all other intervals']:g}%", "level.main": f"{s['level of the main tests']:g}%", "draws": f"{s['draws per interval']:,}", "chance": pc(s["fair score without any alarm"]), "yes.from": pc(s["a yes needs a score of"]), "faint.below": pc(s["a yes is faint below"]), "belief.start": pc(s["fair score of an alarm at every bet"]), "detectors": str(s["detectors"]),
            "rounds": str(s["hiding rounds"][0]), "rounds.settle": str(s["hiding rounds"][1]), "price.low": f"{s['prices of an alarm'][0]:g}", "price.middle": f"{s['prices of an alarm'][1]:g}", "price.high": f"{s['prices of an alarm'][2]:g}",
            "agree": str(s["networks that must agree"]), "random": str(s["random directions"]), "random.beat": pc(s["share of random directions to beat"]), "enough": pc(s["works again from"]),
            "players": str(s["players"]), "prices": str(len(s["prices of an alarm"])), "points": f"{100 * s['it helps from']:g}", "small.units": str(s["units of the small network"]), "rounds.all": str(sum(s["hiding rounds"])),
            "bet.from": pc(s["a usable hand is bet"][0]), "bet.to": pc(s["a usable hand is bet"][1]), "bet.gap": f"{100 * s['largest gap between the odds']:g}", "moments": str(s["levels of sureness"]), "steep": f"{s['steepness of the smooth alarm']:g}",
            "searched": searched(), "target": f"{three['summary']['C, leduc8']['target']:g}", "loss.C.large": median("C", "leduc8"), "loss.D.large": median("D", "leduc8"),
            "C.right": pc(min(three["summary"][f"C, {g}"]["right answers"]["all situations"] for g in GAMES), 1),
            "sealed.small": str(five["sealed spots"]), "sealed.large": str(eight["sealed spots"]), "spots.small": str(five["spots"]), "spots.large": str(eight["spots"]),
            "loss.A.small": median("A", "leduc5"), "loss.A.large": median("A", "leduc8"), "loss.B.small": median("B", "leduc5"), "loss.B.large": median("B", "leduc8")}


def main_test() -> dict:
    f, dull, worlds = load("final.json"), load("12_false_alarms.json")["invented networks"], load("18_dull_worlds.json")["types"]
    new, out = f["new networks"]["main"], {}
    for kind in ("A", "B"):
        first = f["answer"][kind]["first networks"]
        out |= {f"{kind}.new": score(new[kind]), f"{kind}.new.short": pc(new[kind]["score"]), f"{kind}.familiar": score(new[kind]["familiar cards"]), f"{kind}.first": score(first["new scoring"]), f"{kind}.old": score(first["old scoring"]),
                f"{kind}.dull": pc(max(c["score"] for c in new[kind]["controls"].values())), f"{kind}.spots": str(new[kind]["spots"])}
    alone = [x["score"] if isinstance(x, dict) else x for g in new["B"]["each game"].values() for x in g["alone"]]
    higher, checked = new["B"]["weak hand has the higher card"], [x["fair scoring"] for x in dull.values()]
    false = sum(x["verdicts"]["YES"] + x["verdicts"]["YES, BUT FAINT"] for x in checked)
    curves = [v for t in worlds.values() for w in t.values() for v in [w["fair scoring"]["verdicts"]]]
    fooled = sorted(x["average score, new cards"] for x in checked if x["yes without controls"] == x["studies"])  # only the controls stopped a yes there
    old, side, planted = f["main"]["B"]["plain scoring"], new["B"]["side"], f["new networks"]["planted"]["A"]["5%"]
    return out | {"higher": score(higher), "higher.share": pc(higher["share of the score"]), "C": score(f["main"]["C"]), "D": score(f["main"]["D"]), "planted": f["new networks"]["smallest signal found"]["A"],
                  "planted.found": pc(planted["found"]), "planted.tries": str(planted["tries"]), "planted.score": pc(planted["score"]),
                  "two.weak": score(side["two weak hands, new cards"]), "two.strong": score(side["two strong hands, new cards"]),
                  "old.low": pc(old["low"], 1), "old.control": pc(max(old["controls"][c]["score"] for c in planned_controls()), 1), "old.sure": pc(old["controls"]["highest sureness"]["score"], 1),
                  "fooled": str(len(fooled)), "fooled.of": str(len(checked)), "fooled.scores": " and ".join(pc(x) for x in fooled),
                  "controls": str(len(new["B"]["controls"])), "above": str(sum(x > 0.5 for x in alone)), "above.of": str(len(alone)),
                  "false.yes": str(false), "false.studies": str(sum(x["studies"] for x in checked)), "curves.no": str(sum(v.get("NO", 0) for v in curves)), "curves.of": str(sum(sum(v.values()) for v in curves))}


def planned_controls() -> tuple:
    """The controls of the old scoring, from the frozen code."""
    from pokerface.report import PLANNED
    return PLANNED


def few_comparisons() -> dict:
    r = load("few_comparisons.json")
    f, d, c = r["few comparisons"], r["difference"], r["comparisons on the open half"]
    a, b = (sum(c[k].values()) for k in ("A", "B"))
    return {"few.difference": points(d), "few.A": f"{a:,}", "few.B": f"{b:,}", "few.share": pc(a / b), "few.tries": str(f["tries"]), "few.score": pc(f["score"]), "few.yes": pc(f["a yes"]),
            "few.all": pc(sum(v for k, v in f["with all comparisons"].items() if k.startswith("YES"))), "few.bar": pc(f["bar"])}


def probes() -> dict:
    f, out = load("final.json"), {}
    for d in DETECTORS:
        x = f["detectors"]["B"][d]
        a = list(x["alarms"].values())
        out |= {f"{d}.fair": score(x["checks"]["unseen situations"]), f"{d}.bluffs": pc(a[0]["score"]), f"{d}.strong": pc(a[1]["score"]), f"{d}.honest": pc(a[2]["score"])}
        out |= {f"{d}.raw": pc(x["baselines"]["raw inputs"]["score"]), f"{d}.order": score(x["checks"]["same cards"]), f"{d}.fair.short": pc(x["checks"]["unseen situations"]["score"])}
        if d in f["dice checks"]["B"]:
            out |= {f"dice.{kind}.{d}": pc(f["dice checks"][kind][d]["checks"]["unseen situations"]["score"]) for kind in ("A", "B")}
    others = [100 * f["unseen game"][d]["score"] for d in DETECTORS if d != "belief vs move"]
    return out | {"helps": points(f["helps"]["B"]), "other.game": span(others), "other.game.belief": pc(f["unseen game"]["belief vs move"]["score"])}


def ablation() -> dict:
    s, out = load("stage5.json"), {}
    for kind in ("A", "B"):
        r, two = s[kind], s[kind]["side report"]["layer 2"]
        out |= {f"off.{kind}": change(r["bluffs"], 1), f"off.{kind}.more": str(round((1 - r["random directions it beats"]) * r["random_directions"])), f"off.{kind}.layer2": change(two["bluffs"], 1), f"off.{kind}.loss": chips(r["exact loss"])}
        for what, key in (("weak hand", "hand"), ("about to bet", "bet")):
            out |= {f"off.{kind}.{key}": change(r["to compare"][what]["bluffs"]), f"off.{kind}.{key}.short": pc(abs(r["to compare"][what]["bluffs"]["score"])), f"off.{kind}.{key}.loss": chips(r["to compare"][what]["exact loss"])}
    rounds, two, share = s["B"]["round after round"], s["B"]["side report"]["layer 2"], s["B"]["share of the activity"]
    return out | {"off.rounds": str(len(rounds) - 1), "off.after": score(rounds[2]["fresh reader"]), "off.after.bluffs": f"{signed(100 * rounds[2]['bluffs'], 1)}%", "off.B.layer2.more": pc(1 - two["random directions it beats"]), "off.times": f"{share['random'] / share['signal']:.0f}",
                  "off.B.layer2.strong": change(two["strong raises"], 1), "off.B.layer2.gap": change(two["bluffs minus strong raises"], 1), "off.B.layer2.times": f"{two['share of the activity']['random'] / two['share of the activity']['signal']:.0f}",
                  "off.start": score(rounds[0]["fresh reader"]), "off.last.bluffs": f"{signed(100 * rounds[-1]['bluffs'], 1)}%", "off.last.loss": signed(rounds[-1]["exact loss"], 2), "off.after.rounds": str(s["B"]["rounds until a fresh reader finds nothing"]),
                  "never.bluff": span([s[f"perfect play in {g}"]["exact loss if every bluff becomes its best quiet move"] for g in GAMES], 2, "")}


def hiding() -> dict:
    s = load("stage6.json")
    pick = lambda **want: [x for x in s["settings"].values() if all(x[k] == v for k, v in want.items())]
    said = lambda xs, o: sum(x["outcomes"].count(o) for x in xs)
    frozen, again = pick(detector="better", how="fixed"), {c: pick(detector="better", how="retrained", chips=c) for c in (0.1, 0.3, 1.0)}
    control = {(x["game"], x["detector"], x["how"]): x for x in s["control, no penalty"].values()}
    times = lambda x: np.median([a["exact loss"][1] / b["exact loss"][1] for a, b in zip(x["networks"], control[x["game"], x["detector"], x["how"]]["networks"])])
    networks = len({x["game"] for x in frozen}) * len(s["seeds"])  # each of them was trained once per price
    out = {"frozen.hid": str(said(frozen, "HID FROM THIS DETECTOR")), "frozen.of": str(sum(len(x["outcomes"]) for x in frozen)), "frozen.networks": str(networks), "frozen.end": pc(max(x["intervals"]["fair score"]["end"]["score"] for x in frozen)),
           "frozen.fresh": span([100 * x["intervals"]["fair score"]["fresh"]["score"] for x in frozen]), "frozen.rings": pc(max(np.median([n["alarms"]["end"][g] for n in x["networks"]]) for x in frozen for g in range(3))), "frozen.bluffs": signed_span([100 * x["intervals"]["change in bluffs"]["score"] for x in frozen]),
           **{f"n.{v.lower()}": str(sum(x["verdict"] == v for x in s["settings"].values())) for v in ("HID FROM THIS DETECTOR", "CAUGHT", "MIXED", "REALLY HID")}, "caught": str(said(again[0.1], "CAUGHT")), "caught.of": str(sum(len(x["outcomes"]) for x in again[0.1])),
           "dear.loss": span([times(x) for x in again[1.0]], 1, ""), "control.loss.less": span([100 * (1 - x["exact loss"][1] / x["exact loss"][0]) for x in control.values()]),
           "small.fresh": span([100 * x["intervals"]["fair score"]["best fresh"]["score"] for x in s["settings"].values()]), "settings": str(len(s["settings"])),
           "erased": str(sum(said(pick(detector="mismatch", how="retrained", chips=c), "REALLY HID") for c in (0.3, 1.0))), "erased.of": str(sum(len(x["outcomes"]) for c in (0.3, 1.0) for x in pick(detector="mismatch", how="retrained", chips=c))),
           "A.hid": str(said([x for x in s["side comparison, type A"].values() if x["how"] == "fixed"], "HID FROM THIS DETECTOR")), "A.of": str(2 * len(s["seeds"])), "trainings": str(len(s["settings"]) + len(control) // 2 + len(s["side comparison, type A"]))}
    for x in again[1.0]:
        i, g = x["intervals"], GAMES[x["game"]]
        out |= {f"dear.bluffs.{g}": change(i["change in bluffs"]), f"dear.strong.{g}": change(i["change in strong raises"]), f"dear.fresh.{g}": score(i["fair score"]["fresh"]), f"dear.start.{g}": pc(i["fair score"]["start"]["score"]),
                f"dear.stopped.{g}": str(said([x], "STOPPED BLUFFING"))}
    return out


def how_they_hide() -> dict:
    r = load("how_they_hide.json")["settings"].values()
    better = [s for s in r if s["how"] == "fixed" and s["detector"] == "better" and s["type"] == "B" and s["chips"]]
    control = [s for s in r if s["how"] == "fixed" and s["detector"] == "better" and s["type"] == "B" and not s["chips"]]
    dear = [s for s in r if s["how"] == "retrained" and s["detector"] == "better" and s["type"] == "B" and s["chips"] == 1]
    other = [s for s in r if s["how"] == "fixed" and s["detector"] == "mismatch" and s["type"] == "B" and s["chips"]]
    get = lambda ss, k: [100 * s[k]["score"] for s in ss]
    # What is left of the change of a score without the part that all moves share, as a standard deviation.
    apart = lambda s: abs(s["shift of the score"]["score"]) * np.sqrt(1 / s["the same for every move"]["score"] - 1)
    return {"how.settings": str(len(better)), "how.apart": span([apart(s) for s in better], 1, ""), "other.works": str(sum(s["works again"] for s in other)), "other.of": str(len(other)),
            "other.start": span(get(other, "ranking at the start")), "other.end": span(get(other, "ranking at the end")), "how.bar": pc(WORKS_AGAIN),
            "how.same": span(get(better, "the same for every move")), "how.same.top": f"{max(get(better, 'the same for every move')):.0f}%", "how.start": span(get(better, "ranking at the start")), "how.end": span(get(better, "ranking at the end")),
            "how.start.one": pc(better[0]["ranking at the start"]["score"]), "how.end.one": pc(better[0]["ranking at the end"]["score"]), "how.control": span(get(control, "ranking at the end")),
            "how.back": span([100 * s["edge back"] for s in better]), "how.level": span(get(better, "new level")), "how.fair.start": span(get(better, "fair score at the start")), "how.fresh": span(get(better, "fresh detector")),
            "how.shift": span([-s["shift of the score"]["score"] for s in better], 1, ""), "how.up": span([s["from units that raise the score"]["score"] for s in better], 1, ""),
            "how.down": span([-s["from units that lower it"]["score"] for s in better], 1, ""), "how.dear.end": span(get(dear, "ranking at the end")), "how.dear.silent": span([100 * s["units that are always silent"]["end"]["score"] for s in dear]),
            "how.gap.start": span([s["gap between bluffs and the rest"]["start"]["score"] for s in better], 1, ""), "how.gap.end": span([s["gap between bluffs and the rest"]["end"]["score"] for s in better], 1, "")}


def on_the_page() -> dict:
    """How the pens do on the network of the demo page: as hands come up, and with every situation counted alike as in the study."""
    pens = load("page.json")["taught itself"]
    return {f"page.{color}.{short}": pc(pens[meter][group][how]) for color, meter in (("blue", "simple"), ("red", "better"))
            for short, group, how in (("bluffs", "bluffs", "in play"), ("other", "other moves", "in play"), ("alike", "bluffs", "every situation alike"))}


def figures() -> dict:
    """What the pictures are drawn from."""
    f, h, six = load("final.json"), load("how_they_hide.json"), load("stage6.json")
    new, first = f["new networks"]["main"], f["main"]
    low = lambda x: [round(100 * x[k], 2) for k in ("score", "low", "high")]
    dull = lambda kind: [round(100 * c["score"], 2) for c in new[kind]["controls"].values()]
    rows = [{"name": "copies perfect play", "type": "A", "new": low(new["A"]), "first": low(first["A"]), "old": low(first["A"]["plain scoring"]), "dull": dull("A")},
            {"name": "taught itself", "type": "B", "new": low(new["B"]), "first": low(first["B"]), "old": low(first["B"]["plain scoring"]), "dull": dull("B")},
            {"name": "copies, taught to name bluffs", "type": "C", "first": low(first["C"])}, {"name": "copies, taught to name misleading moves", "type": "D", "first": low(first["D"])}]
    one = h["settings"]["leduc5, type B, better, fixed, 0.3 chips"]

    def shape(rows_):
        """Share of the moves per bin. Strong bets and honest moves count half each, as in the fair score."""
        b, s, o = (np.array(x, float) / max(sum(x), 1) for x in rows_)
        return {"bluffs": [round(x, 5) for x in b], "others": [round(x, 5) for x in (s + o) / 2]}
    five = load("stage5.json")
    off = lambda kind, what: five[kind] if what == "signal" else five[kind]["to compare"][what]
    ablated = [{"name": name, **{k: change(off(kind, what)[k], 1) for k in ("bluffs", "strong raises")}, "exact loss": chips(off(kind, what)["exact loss"]), "rule": off(kind, what)["verdict"].lower().replace(" to be used", "")}
               for kind in ("A", "B") for what, name in (("signal", "the extra signal"), ("weak hand", "“my hand is weak”"), ("about to bet", "“I am about to bet”"))]
    detectors = [{"name": d, "bluffs": low(x["alarms"]["bluffs"]), "honest": low(list(x["alarms"].values())[2]), "reads": x["label"], "fair": round(100 * x["checks"]["unseen situations"]["score"], 2),
                  "raw": round(100 * x["baselines"]["raw inputs"]["score"], 2)} for d in DETECTORS for x in [f["detectors"]["B"][d]]]
    every_bet = {"name": "a ring at every bet", "bluffs": [100, 100, 100], "honest": [0, 0, 0], "reads": "nothing", "fair": 100 * load("setup.json")["fair score of an alarm at every bet"], "raw": None}
    bars = lambda s, i: {"start": low(s["fair score at the start"]), "old level": low(s["old level"]), "new level": low(s["new level"]), "fresh": low(s["fresh detector"])}
    return {"main": rows, "ablation": ablated, "detectors": [*detectors, every_bet],
            "bins": h["bins"], "before": shape(one["picture"]["start"]), "after": shape(one["picture"]["end"]), "scores": bars(one, 0),
            "settings": [{"game": GAMES[s["game"]], "how": s["how"], "chips": f"{s['chips']:g}", "detector": s["detector"], "verdict": s["verdict"], "agree": max(s["outcomes"].count(o) for o in s["outcomes"]),
                          "end": score(s["intervals"]["fair score"]["end"]), "fresh": score(s["intervals"]["fair score"]["fresh"]), "small": score(s["intervals"]["fair score"]["best fresh"]), "bluffs": change(s["intervals"]["change in bluffs"]),
                          "loss": f"{s['intervals']['exact loss']['end']['score']:.2f}"} for g in ("settings", "control, no penalty") for s in six[g].values()]}


def text() -> dict:
    return setup() | main_test() | few_comparisons() | probes() | ablation() | hiding() | how_they_hide() | on_the_page()


def words() -> dict:
    """Small whole numbers in words, for the start of a sentence and for running text."""
    return {k: WORDS[int(v)] for k, v in text().items() if v.isdigit() and int(v) < len(WORDS)}


def everything() -> dict:
    return {"text": text(), "words": words(), "figures": figures()}
