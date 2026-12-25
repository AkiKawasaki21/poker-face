"""Pool what `final.py` measured in single networks and turn it into scores and verdicts.

Every interval draws whole spots and whole networks again, never single moves. With two
games, every judged spot has equal say, whichever game it is from."""

from __future__ import annotations

import json

import numpy as np

from .detectors import HELPED, NAMES
from .final import DULL, GROUPS, MAIN, SIZES
from .mismatch import LEVEL, MIN_JUDGED, MIN_KEPT, draw_sums, interval, passes, pooled, resample, verdict
from .stage3 import TARGET, folder

SIDE = ("layer 1", "layer 2", "definition A", "definition C", "2-then-4 stakes only", "two weak hands", "two strong hands")
TINY = ("2-then-4 stakes only", "two weak hands", "two strong hands")  # too few pairs to balance the betting odds
VIEWS = ("raw inputs", "untrained", "shuffled")
WAYS = ("learned Leduc, used on dice", "learned dice, used on Leduc")
PLANNED = tuple(n for n in DULL if n not in ("highest sureness", "output curve", "output curve in detail"))  # the controls at STOP 1
THIN = "networks where it had too little to learn from"
USEFUL = 0.02  # "does it help?": at least this much fair score
REPS = 4000


def spots_judged(tallies) -> int:
    """How many spots at least one network could be judged on."""
    return int((np.stack(tallies)[..., 1].sum((0, 2)) > 0).sum())


def draws_of(games: list, key, reps=REPS, balance=True) -> tuple:
    """(draws of the pooled score or None, spots judged in each game). games: per game, one
    {key: points} per network. A game with nothing to judge, or whose two kinds of pairs (weak
    hand bet more often, less often) can't be balanced, is left out and gets 0 spots."""
    parts, spots = [], []
    for g, networks in enumerate(games):
        tallies = [n[key] for n in networks]
        spots.append(spots_judged(tallies))
        if spots[-1]:
            try:
                parts.append(resample(tallies, reps, seed=g, balance=balance))
            except ValueError:
                spots[-1] = 0
    return (pooled(parts, [s for s in spots if s]) if parts else None), spots


def kept(games: list, reps=REPS) -> float:
    """The share of the pairs' worth that is left after weighing them, in the game where it is
    lowest. Games that are left out of the score don't count here either."""
    spots = draws_of(games, (MAIN, True), reps)[1]
    parts = [np.sum([n["worth"] for n in networks], 0) for networks, s in zip(games, spots) if s]
    return float(min((after / before for before, after in parts), default=0.0))


def said(draws, level) -> dict:
    """An interval, or one that says nothing if there was too little to judge."""
    return {"score": 0.5, "low": 0.0, "high": 1.0, "too little to judge": True} if draws is None else interval(draws, level)


def dull_draws(games: list, new: bool, reps=REPS, scoring=(), names=DULL) -> list:
    """What the dull readers score. A yes has to beat every one of them."""
    return [x for x in (draws_of(games, (*scoring, name, new), reps)[0] for name in names) if x is not None]


def main_verdict(games: list, names, reps=REPS) -> dict:
    """The main test for one type of network: verdict, controls and side reports."""
    d = {(name, new): draws_of(games, (name, new), reps) for name in (MAIN, *DULL) for new in (True, False)}
    (draws, spots), familiar = d[MAIN, True], d[MAIN, False][0]
    side = {}
    for name in SIDE:
        for new in (True, False):
            x, n = draws_of(games, (name, new), reps, balance=name not in TINY)
            side[f"{name}, {'new' if new else 'familiar'} cards"] = said(x, 95) | {"spots": sum(n)}
    return {"verdict": decide(games, reps), **said(draws, LEVEL), "spots": sum(spots), "spots per game": dict(zip(names, spots)),
            "left out": [n for n, s in zip(names, spots) if not s], "familiar cards": said(familiar, LEVEL),
            "kept after weighing": {n: kept([networks]) for n, networks in zip(names, games)},
            "each game": {n: each_network(networks) for n, networks in zip(names, games)},
            "controls": {name: said(d[name, True][0], 95) | {"familiar cards": said(d[name, False][0], 95)} for name in DULL},
            "plain scoring": plain_scoring(games, reps), "side": side}


def decide(games: list, reps=REPS, scoring=(), controls=DULL) -> str:
    """The verdict by the rule of PLAN.md, section 7."""
    draws, spots = draws_of(games, (*scoring, MAIN, True), reps)
    familiar = draws_of(games, (*scoring, MAIN, False), reps)[0]
    if draws is None or familiar is None:
        return "UNCLEAR"
    dull = [dull_draws(games, new, reps, scoring, controls) for new in (True, False)]
    return verdict(draws, familiar, *dull, sum(spots), 1.0 if scoring else kept(games, reps))


def plain_scoring(games: list, reps=REPS) -> dict:
    """The same test the way it was planned at STOP 1: pairs aren't weighed by their output curves,
    and the controls that came with that are missing."""
    score = lambda name, new, level: said(draws_of(games, ("plain", name, new), reps)[0], level)
    return {"verdict": decide(games, reps, ("plain",), PLANNED), **score(MAIN, True, LEVEL), "familiar cards": score(MAIN, False, LEVEL),
            "controls": {n: score(n, True, 95) | {"familiar cards": score(n, False, 95)} for n in DULL}}


def each_network(networks: list) -> dict:
    """Scores of single networks and of one whole game, for the record."""
    alone = []
    for n in networks:
        t = n[MAIN, True].sum(0)  # [side, (points, weight)]
        alone.append(float((t[:, 0] / t[:, 1]).mean()) if (t[:, 1] > 0).all() else None)
    return {"together": said(draws_of([networks], (MAIN, True))[0], LEVEL), "alone": alone}


def planted_report(games: list, reps=REPS) -> dict:
    """{size: average score, and how often the whole rule says yes} over all tries."""
    controls, out, clear = dull_draws(games, True, reps), {}, kept(games, reps) >= MIN_KEPT
    for i, size in enumerate(SIZES):
        found, r, tries = 0, [], len(games[0][0]["planted"])
        for t in range(tries):
            x, spots = draws_of([[{"p": n["planted"][t, i].astype(float)} for n in networks] for networks in games], "p", reps)
            r.append(said(x, LEVEL))
            found += x is not None and clear and sum(spots) >= MIN_JUDGED and passes(x, controls)
        out[f"{100 * size:.0f}%"] = {"found": found / tries, "tries": tries, **{k: float(np.mean([y[k] for y in r])) for k in ("score", "low", "high")}}
    return out


def smallest_found(planted: dict) -> str:
    """The smallest size found in at least 80% of tries, and at every bigger size too."""
    best = f"above {list(planted)[-1]}"
    for size, r in reversed(planted.items()):
        if r["found"] < 0.8:
            break
        best = size
    return best


def rates(games: list, key, reps=REPS) -> np.ndarray:
    """[1 + reps, group] pooled over networks, then over games by the number of spots. Two
    detectors measured on the same moves get the same draws, so they can be subtracted."""
    parts, spots = [], []
    for g, networks in enumerate(games):
        T = np.stack([n[key] for n in networks])
        T = T[:, T[..., 1].sum((0, 2)) > 0]
        s = draw_sums(T, reps, seed=g)
        parts.append(s[..., 0] / np.maximum(s[..., 1], 1e-9))
        spots.append(T.shape[1])
    return np.average(np.stack(parts), axis=0, weights=np.array(spots, float))


def fair(r: np.ndarray) -> np.ndarray:
    """Half for bluffs caught, a quarter each for strong raises and honest moves left alone."""
    return 0.5 * r[:, 0] + 0.25 * (1 - r[:, 1]) + 0.25 * (1 - r[:, 2])


def label(same_cards: dict, extra, controls: list) -> str:
    """The first that fits (PLAN.md, section 6). extra: draws of the main test along the
    detector's own direction. They have to clear the same bar as the main test itself."""
    if same_cards["low"] <= 0.5:
        return "hand only"
    return "extra signal" if extra is not None and passes(extra, controls) else "hand + move"


def usual_checks(games: list, names) -> dict:
    """{detector: the checks of PLAN.md, section 6} on situations it never trained on."""
    out = {}
    for name in names:
        r = rates(games, ("alarms", MAIN, name))
        where = interval(fair(rates(games, ("alarms where it learned", name))), 95)
        out[name] = {
            "checks": {"strong raises": interval((r[:, 0] + 1 - r[:, 1]) / 2, 95),
                       "same cards": interval(rates(games, ("same cards", name))[:, 0], 95),
                       "unseen situations": interval(fair(r), 95) | {"where it learned": where}},
            "alarms": {g: interval(r[:, i], 95) for i, g in enumerate(GROUPS)},
            "baselines": {v: interval(fair(rates(games, ("alarms", v, name))), 95) for v in VIEWS}}
    return out


def detector_report(games: list) -> dict:
    """The usual checks in Leduc, plus the main test along each detector's own direction and the
    label that follows."""
    out, controls, clear = usual_checks(games, NAMES), dull_draws(games, True), kept(games) >= MIN_KEPT
    for name, d in out.items():
        extra = draws_of(games, ("extra signal", name))[0]
        d["extra signal"], d["label"] = said(extra, LEVEL), label(d["checks"]["same cards"], extra if clear else None, controls)
    out["mismatch"][THIN] = sum(n["silent"] > 0 for networks in games for n in networks)
    return out


def helps(games: list) -> dict:
    """Does adding detector 7 to detector 5 raise the fair score?"""
    gain = fair(rates(games, ("alarms", MAIN, HELPED))) - fair(rates(games, ("alarms", MAIN, "added signals")))
    r = interval(gain, 95)
    return r | {"yes": r["score"] >= USEFUL and r["low"] > 0}


def other_game_report(networks: list, reps=REPS) -> dict:
    """Fair scores of detectors that were trained on the other game. Every draw uses the same
    networks for both ways round."""
    out = {}
    for name in NAMES:
        ways = [w for w in WAYS if (w, name) in networks[0]]
        T = [np.stack([n[w, name] for n in networks]) for w in ways]
        wide = np.zeros((len(networks), sum(t.shape[1] for t in T), 3 * len(ways), 2))
        start = 0
        for i, t in enumerate(T):
            wide[:, start : start + t.shape[1], 3 * i : 3 * i + 3] = t
            start += t.shape[1]
        s = draw_sums(wide[:, wide[..., 1].sum((0, 2)) > 0], reps, seed=0)
        r = s[..., 0] / np.maximum(s[..., 1], 1e-9)
        each = [fair(r[:, 3 * i : 3 * i + 3]) for i in range(len(ways))]
        out[name] = interval(np.mean(each, 0), 95) | {w: interval(d, 95) for w, d in zip(ways, each)}
    out["mismatch"][THIN] = sum(n.get("silent", 0) > 0 for n in networks)
    return out


def skill(kind: str, name: str, seeds) -> dict:
    """How well these networks play. A missed target is reported with every result (PLAN.md)."""
    about = [json.loads((folder(kind, name) / f"seed{s}.json").read_text())["exact loss"] for s in seeds]
    middle = {part: float(np.median([a[part] for a in about])) for part in about[0]}
    return {part: {"median exact loss": x, "target": TARGET[kind], "target met": x <= TARGET[kind]} for part, x in middle.items()}


def summarise(study, mode: str, measured: dict) -> dict:
    """Everything one run has to say. measured: what `study.run` returns."""
    kinds = [k for k in ("A", "B", "C", "D") if (k, study.games[0]) in measured]
    of = {k: [measured[k, name] for name in study.games] for k in kinds}
    out = {"games": list(study.games), "dice": study.dice, "networks per game": len(study.seeds), "mode": mode, "level": LEVEL, "decides": ["A", "B"],
           "skill": {f"{kind}, {name}": skill(kind, name, study.seeds) for kind, name in measured},
           "main": {k: main_verdict(of[k], study.games) for k in kinds}}
    if mode == "final":
        out["planted"] = {k: planted_report(of[k]) for k in kinds}
        out["smallest signal found"] = {k: smallest_found(p) for k, p in out["planted"].items()}
    seen = [k for k in kinds if "silent" in of[k][0][0]]
    out["detectors"] = {k: detector_report(of[k]) for k in seen}
    out["helps"] = {k: helps(of[k]) for k in seen}
    out["dice checks"] = {k: usual_checks([measured[k, study.dice]], NAMES[:-1]) for k in ("A", "B")}
    out["unseen game"] = other_game_report(measured["both", study.both])
    return out


def percent(r: dict) -> str:
    return f"{100 * r['score']:.0f}% [{100 * r['low']:.0f}, {100 * r['high']:.0f}]"


def show(r: dict) -> None:
    """The same, for people."""
    play = lambda *keys: "plays at a median exact loss of " + ", ".join(
        f"{x['median exact loss']:.3f} in {part}{'' if x['target met'] else ' (target ' + str(x['target']) + ' MISSED)'}" for k in keys for part, x in r["skill"][k].items())
    for k, m in r["main"].items():
        print(f"\nType {k}: {m['verdict']}{'' if k in r['decides'] else '   (explains, never decides)'}   {play(*(f'{k}, {g}' for g in r['games']))}")
        print(f"  last layer, new cards {percent(m)}   familiar cards {percent(m['familiar cards'])}   judged at {m['spots']} spots"
              + (f" ({', '.join(f'{n} in {g}' for g, n in m['spots per game'].items())})" if len(m["spots per game"]) > 1 else "")
              + (f"   LEFT OUT: {', '.join(m['left out'])}" if m["left out"] else ""))
        print("  controls, new / familiar cards: " + ", ".join(f"{n} {percent(c)} / {percent(c['familiar cards'])}" for n, c in m["controls"].items()))
        print("  after weighing, the comparisons keep " + ", ".join(f"{100 * x:.0f}% of their worth in {g}" for g, x in m["kept after weighing"].items()))
        q = m["plain scoring"]
        print(f"  with plain scoring: {q['verdict']}, {percent(q)} / {percent(q['familiar cards'])}   dull readers: " + ", ".join(
            f"{n} {percent(q['controls'][n])} / {percent(q['controls'][n]['familiar cards'])}" for n in ("steepness", "highest sureness", "output curve")))
        if "planted" in r:
            print("  planted signals: " + ", ".join(f"{s} found in {100 * p['found']:.0f}% of tries" for s, p in r["planted"][k].items())
                  + f"   smallest size found reliably: {r['smallest signal found'][k]}")
    blocks = [(f"Leduc, type {k}", d, play(*(f"{k}, {g}" for g in r["games"]))) for k, d in r["detectors"].items()]
    blocks += [(f"{r['dice']}, type {k}", d, play(f"{k}, {r['dice']}")) for k, d in r["dice checks"].items()]
    for title, detectors, how in blocks:
        print(f"\nDetectors in {title} ({how})\n  {'':20s} {'fair score':15s} {'alarms: bluffs / strong raises / honest same-card moves'}")
        for name, d in detectors.items():
            a = " / ".join(f"{100 * x['score']:.0f}%" for x in d["alarms"].values())
            more = f"extra signal {percent(d['extra signal']):15s} reads {d['label']:12s} " if "label" in d else ""
            print(f"  {name:20s} {percent(d['checks']['unseen situations']):15s} {a:20s} ranks within the same cards {percent(d['checks']['same cards']):15s} "
                  f"{more}baselines " + ", ".join(f"{v} {100 * b['score']:.0f}%" for v, b in d["baselines"].items()))
    for k, h in r["helps"].items():
        print(f"\nType {k}: does the mismatch detector help the added signals? {'Yes' if h['yes'] else 'No'}, {100 * h['score']:+.1f} points [{100 * h['low']:.1f}, {100 * h['high']:.1f}]")
    print(f"\nCarried to the other game ({play(list(r['skill'])[-1])}): " + ", ".join(f"{n} {percent(x)}" for n, x in r["unseen game"].items()))
