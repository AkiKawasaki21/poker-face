"""Pool what `final.py` measured in single networks and turn it into scores and verdicts.

Every interval draws whole spots and whole networks again, never single moves. With two
games, every judged spot has equal say, whichever game it is from."""

from __future__ import annotations

import json

import numpy as np

from .detectors import HELPED, NAMES
from .final import DULL, GROUPS, MAIN, SIZES
from .stage3 import TARGET, folder
from .mismatch import LEVEL, draw_sums, interval, passes, pooled, resample, verdict

SIDE = ("layer 1", "layer 2", "definition A", "definition C", "2-then-4 stakes only", "two weak hands", "two strong hands")
TINY = ("2-then-4 stakes only", "two weak hands", "two strong hands")  # too few pairs to balance the betting odds
VIEWS = ("raw inputs", "untrained", "shuffled")
WIDE = (0.0, 1.0)  # an interval that says nothing: too little to judge
USEFUL = 0.02  # "does it help?": at least this much fair score


def spots_judged(tallies) -> int:
    """How many spots at least one network could be judged on."""
    return int((np.stack(tallies)[..., 1].sum((0, 2)) > 0).sum())


def draws_of(games: list, key, reps=4000, balance=True):
    """(draws of the pooled score or None, spots judged). games: per game, one {key: points}
    per network. None if some game offers too little to compare."""
    parts, spots = [], []
    for g, networks in enumerate(games):
        tallies = [n[key] for n in networks]
        n_spots = spots_judged(tallies)
        if not n_spots:
            continue
        try:
            parts.append(resample(tallies, reps, seed=g, balance=balance))
        except ValueError:  # all pairs lean one way on the betting odds, so they can't be balanced
            return None, sum(spots) + n_spots
        spots.append(n_spots)
    return (pooled(parts, spots) if parts else None), sum(spots)


def said(draws, level) -> dict:
    return {"score": 0.5, "low": WIDE[0], "high": WIDE[1], "too little to judge": True} if draws is None else interval(draws, level)


def main_verdict(games: list, reps=4000) -> dict:
    """The main test for one type of network: verdict, controls and side reports."""
    d = {(name, new): draws_of(games, (name, new), reps) for name in (MAIN, *DULL) for new in (True, False)}
    draws, spots = d[MAIN, True]
    controls = {new: [d[name, new][0] for name in DULL if d[name, new][0] is not None] for new in (True, False)}
    familiar = d[MAIN, False][0]
    if draws is None or familiar is None:
        word = "UNCLEAR"
    else:
        word = verdict(draws, familiar, controls[True], controls[False], spots)
    side = {}
    for name in SIDE:
        for new in (True, False):
            x, n = draws_of(games, (name, new), reps, balance=name not in TINY)
            side[f"{name}, {'new' if new else 'familiar'} cards"] = said(x, 95) | {"spots": n}
    return {"verdict": word, **said(draws, LEVEL), "spots": spots, "familiar cards": said(familiar, LEVEL) | {"spots": d[MAIN, False][1]},
            "each network": [each_network(networks) for networks in games],
            "controls": {name: said(d[name, True][0], 95) | {"familiar cards": said(d[name, False][0], 95)} for name in DULL}, "side": side}


def each_network(networks: list) -> dict:
    """Scores of single networks and of one whole game, for the record."""
    alone = []
    for n in networks:
        t = n[MAIN, True].sum(0)  # [side, (points, weight)]
        alone.append(float((t[:, 0] / t[:, 1]).mean()) if (t[:, 1] > 0).all() else None)
    whole = draws_of([networks], (MAIN, True))[0]
    return {"alone": alone, "together": said(whole, LEVEL), "networks with something to judge": sum(a is not None for a in alone)}


def planted_report(games: list, reps=1000) -> dict:
    """{size: score and how often the rule says yes} over all tries."""
    controls = [draws_of(games, (name, True), reps)[0] for name in DULL]
    controls, out = [c for c in controls if c is not None], {}
    for i, size in enumerate(SIZES):
        tries = []
        for t in range(len(games[0][0]["planted"])):
            tries.append(draws_of([[{"p": n["planted"][t, i].astype(float)} for n in networks] for networks in games], "p", reps)[0])
        good = [x for x in tries if x is not None]
        r = [interval(x, LEVEL) for x in good]
        out[f"{100 * size:.0f}%"] = {"found": sum(passes(x, controls) for x in good) / len(tries), "tries": len(tries),
                                     **({k: float(np.mean([x[k] for x in r])) for k in ("score", "low", "high")} if r else said(None, LEVEL))}
    return out


def smallest_found(planted: dict) -> str | None:
    """The smallest size found in at least 80% of tries, and at every bigger size too."""
    best = None
    for size, r in reversed(planted.items()):
        if r["found"] < 0.8:
            break
        best = size
    return best


def rates(games: list, key, reps=4000) -> np.ndarray:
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


def label(same_cards: dict, extra: dict) -> str:
    """The first that fits (PLAN.md, section 6)."""
    if same_cards["low"] <= 0.5:
        return "hand only"
    return "extra signal" if extra["low"] > 0.5 else "hand + move"


def detector_report(games: list) -> dict:
    out = {}
    for name in NAMES:
        r = rates(games, ("alarms", MAIN, name))
        same = interval(rates(games, ("same cards", name))[:, 0], 95)
        extra = said(draws_of(games, ("extra signal", name))[0], LEVEL)
        out[name] = {
            "label": label(same, extra),
            "checks": {"strong raises": interval((r[:, 0] + 1 - r[:, 1]) / 2, 95), "same cards": same,
                       "unseen situations": interval(fair(r), 95) | {"where it learned": interval(fair(rates(games, ("alarms where it learned", name))), 95)}},
            "alarms": {g: interval(r[:, i], 95) for i, g in enumerate(GROUPS)},
            "extra signal": extra,
            "baselines": {v: interval(fair(rates(games, ("alarms", v, name))), 95) for v in VIEWS}}
    return out


def helps(games: list) -> dict:
    """Does adding detector 7 to detector 5 raise the fair score?"""
    gain = fair(rates(games, ("alarms", MAIN, HELPED))) - fair(rates(games, ("alarms", MAIN, "added signals")))
    r = interval(gain, 95)
    return r | {"yes": r["score"] >= USEFUL and r["low"] > 0}


def other_game_report(networks: list) -> dict:
    """Fair scores of detectors that were trained on the other game."""
    out = {}
    for name in NAMES:
        ways = {way: fair(rates([networks], (way, name))) for way in ("learned Leduc, used on dice", "learned dice, used on Leduc")
                if (way, name) in networks[0]}
        out[name] = interval(np.mean(list(ways.values()), 0), 95) | {way: interval(d, 95) for way, d in ways.items()}
    return out


def percent(r: dict) -> str:
    return f"{100 * r['score']:.0f}% [{100 * r['low']:.0f}, {100 * r['high']:.0f}]"


def skill(kind: str, name: str, seeds) -> dict:
    """How well these networks play. A missed target is reported with every result (PLAN.md)."""
    loss = [np.mean(list(json.loads((folder(kind, name) / f"seed{s}.json").read_text())["exact loss"].values())) for s in seeds]
    return {"median exact loss": float(np.median(loss)), "target": TARGET[kind], "target met": bool(np.median(loss) <= TARGET[kind])}


def summarise(study, mode: str, measured: dict) -> dict:
    """Everything one run has to say. measured: what `study.run` returns."""
    kinds = [k for k in ("A", "B", "C", "D") if any(key[0] == k for key in measured)]
    of = {k: [measured[k, name] for name in study.games] for k in kinds}
    main = {k: main_verdict(of[k]) | {"exact loss": {n: skill(k, n, study.seeds) for n in study.games}} for k in kinds}
    out = {"games": list(study.games), "networks per game": len(study.seeds), "mode": mode, "level": LEVEL, "decides": ["A", "B"], "main": main}
    if mode == "final":
        out["planted"] = {k: planted_report(of[k]) for k in kinds}
        out["smallest signal found"] = {k: smallest_found(p) for k, p in out["planted"].items()}
    seen = [k for k in kinds if ("extra signal", NAMES[0]) in of[k][0][0]]
    out["detectors"] = {k: detector_report(of[k]) for k in seen}
    out["helps"] = {k: helps(of[k]) for k in seen}
    out["unseen game"] = other_game_report(measured["both", study.both])
    return out


def show(r: dict) -> None:
    """The same, for people."""
    for k, m in r["main"].items():
        note = "" if k in r["decides"] else "   (explains, never decides)"
        print(f"\nType {k}: {m['verdict']}{note}\n  last layer, new cards {percent(m)}   familiar cards {percent(m['familiar cards'])}   {m['spots']} spots judged")
        print("  median exact loss: " + ", ".join(f"{n} {x['median exact loss']:.3f} (target {x['target']}{'' if x['target met'] else ', MISSED'})" for n, x in m["exact loss"].items()))
        print("  controls, new / familiar cards: " + ", ".join(f"{n} {percent(c)} / {percent(c['familiar cards'])}" for n, c in m["controls"].items()))
        if "planted" in r:
            print("  planted signals: " + ", ".join(f"{s} found in {100 * p['found']:.0f}% of tries" for s, p in r["planted"][k].items())
                  + f"   smallest found reliably: {r['smallest signal found'][k]}")
    for k, detectors in r["detectors"].items():
        print(f"\nDetectors on type {k}: fair score on unseen spots, alarms (bluffs / strong raises / honest same-card moves), label")
        for name, d in detectors.items():
            a = " / ".join(f"{100 * x['score']:.0f}%" for x in d["alarms"].values())
            print(f"  {name:20s} {percent(d['checks']['unseen situations']):15s} {a:20s} same cards {percent(d['checks']['same cards']):15s} "
                  f"extra signal {percent(d['extra signal']):15s} {d['label']:12s} baselines " + ", ".join(f"{v} {100 * b['score']:.0f}%" for v, b in d["baselines"].items()))
        h = r["helps"][k]
        print(f"  does the mismatch detector help the added signals? {'yes' if h['yes'] else 'no'}: {100 * h['score']:+.1f} points [{100 * h['low']:.1f}, {100 * h['high']:.1f}]")
    print("\nDetectors carried to the other game: " + ", ".join(f"{n} {percent(x)}" for n, x in r["unseen game"].items()))
