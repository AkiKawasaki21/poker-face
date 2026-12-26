"""Stage 6: who won the hide and seek? (PLAN.md, section 9)

Every network is looked at twice, before and after it was trained to dodge its detector. All
detectors learn on the open half. Bluffs and alarms are counted on the sealed half."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .detectors import Detector, learn
from .family import own_family
from .final import MAIN, N_U, alarms
from .imitate import grid
from .measure import look_inside, usable_hands
from .mismatch import enough, make_pairs
from .moments import hide as hide_spots
from .selfplay import own_odds
from .switch_off import LAYERS, moments_of, raises

STRONGEST = "small network"  # also tried fresh at the end, as the most able detector we have
MIN_EDGE = 0.05  # with less than this at the start there is next to nothing to hide from


@dataclass(frozen=True)
class Player:
    """One network, with everything that follows from the way it plays now."""
    net: object
    f: object  # its games, labelled by its own play
    odds: np.ndarray
    shut: np.ndarray  # the sealed spots


def player(net, f, shut, copy: bool = False) -> Player:
    """copy: it copies perfect play, so f already has the right labels."""
    odds = own_odds(net, f.base, f.legal, grid(N_U))[0]
    return Player(net, f if copy else own_family(f, odds), odds, shut)


def fresh_detectors(p: Player, seed: int) -> dict:
    """All detectors, trained on this network as in stage 4: the open half only."""
    f = hide_spots(p.f, p.shut)
    m = moments_of(p.net, f, LAYERS[MAIN])
    rows, h = usable_hands(p.net, f, N_U)
    pairs = make_pairs(h)
    if not enough(pairs):
        return learn(m, None, None, seed)
    cells = look_inside(p.net, f, rows, h, pairs, lambda who, x, bet, logits, acts: {MAIN: acts[-1]}, average=False)[MAIN]
    return learn(m, pairs, cells, seed)


def one_layer_earlier(p: Player, seed: int) -> np.ndarray:
    """[3] alarms of detector 2 if it is trained on layer 2 of this network, and used there."""
    m = moments_of(p.net, p.f, LAYERS["layer 2"])
    closed = np.isin(m.spot, p.shut)
    return alarm_rates(learn(m.take(~closed), None, None, seed)["better"], m.take(closed), p.shut)


def sealed_moments(p: Player):
    m = moments_of(p.net, p.f, LAYERS[MAIN])
    return m.take(np.isin(m.spot, p.shut))


def alarm_rates(d: Detector, m, shut) -> np.ndarray:
    """[3] how often it fires at bluffs, at strong raises and at honest moves with the same cards.
    NaN if the network never makes such a move."""
    fired, made = alarms(d, m.X, m, shut).sum(0).T
    return np.where(made > 0, fired / np.maximum(made, 1), np.nan)


def edge(rates: np.ndarray) -> float:
    """How far the fair score of PLAN.md, section 6, lies above 50%."""
    return float(rates @ [0.5, -0.25, -0.25])


def bluffs(p: Player, arena) -> np.ndarray:
    """[2] bluffs and strong raises per 100 hands that fall on sealed spots, against itself."""
    spots = np.unique(p.f.spot)
    return raises(p.f, arena, p.odds, arena.worth(p.odds)[1], spots)[np.isin(spots, p.shut)].sum(0)


def outcome(before: float, after: float, old: float, now: float, fresh: float) -> str:
    """before, after: bluffs per 100 hands. old: the detector's edge at the start. now: its edge at
    the end. fresh: the edge of a detector trained on the network as it is at the end. The plan
    measures everything against the start. So a network that hardly bluffed at the start, or whose
    detector was hardly better than a coin, is MIXED. A missing number is MIXED, too."""
    if before <= 0:
        return "MIXED"
    if after <= 0.5 * before:
        return "STOPPED BLUFFING"
    if after < 0.8 * before or not old >= MIN_EDGE or np.isnan(now):
        return "MIXED"
    if now > 0.5 * old:
        return "CAUGHT"
    if fresh >= 0.8 * old:
        return "HID FROM THIS DETECTOR"
    return "REALLY HID" if fresh < 0.5 * old else "MIXED"


def verdict(outcomes: list) -> str:
    """The outcome of at least 7 in 10 networks, otherwise mixed."""
    best = max(set(outcomes), key=outcomes.count)
    return best if outcomes.count(best) >= 0.7 * len(outcomes) else "MIXED"


def judge(before: Player, found: dict, after: Player, last: Detector | None, name: str, arena, seed: int) -> dict:
    """What became of one network. found: the detectors trained on it at the start. last: the
    detector as it was at the end, if it was trained again every round."""
    fresh, at_start, at_end = fresh_detectors(after, seed), sealed_moments(before), sealed_moments(after)
    rate = lambda d, m: np.full(3, np.nan) if d is None else alarm_rates(d, m, before.shut)
    first = found.get(name)
    rates = {"start": rate(first, at_start), "end": rate(last or first, at_end), "first detector at the end": rate(first, at_end), "fresh": rate(fresh.get(name), at_end),
             "best start": rate(found[STRONGEST], at_start), "best fresh": rate(fresh[STRONGEST], at_end),
             "one layer earlier, start": one_layer_earlier(before, seed), "one layer earlier, fresh": one_layer_earlier(after, seed)}
    (b0, s0), (b1, s1) = bluffs(before, arena), bluffs(after, arena)
    e = {k: edge(r) for k, r in rates.items()}
    return {"outcome": outcome(b0, b1, e["start"], e["end"], e["fresh"]), "bluffs": [b0, b1], "strong raises": [s0, s1],
            "outcome with the first detector": outcome(b0, b1, e["start"], e["first detector at the end"], e["fresh"]),
            "exact loss": [float(arena.exact_losses(p.odds).mean()) for p in (before, after)], "edges": e, "missing": [k for k, x in e.items() if np.isnan(x)],
            "alarms": {k: r.tolist() for k, r in rates.items()}}


def middle(x) -> float | None:
    """The median over the networks that have a value."""
    x = np.array(x, float)
    return float(np.nanmedian(x)) if np.isfinite(x).any() else None


def setting_report(networks: list, which: str = "outcome") -> dict:
    """The verdict for ten networks trained in the same way, and their medians."""
    outcomes = [n[which] for n in networks]
    two = lambda k: [middle([n[k][i] for n in networks]) for i in (0, 1)]
    return {"verdict": verdict(outcomes), "outcomes": outcomes, "bluffs per 100 hands, sealed half": two("bluffs"),
            "strong raises per 100 hands, sealed half": two("strong raises"), "exact loss": two("exact loss"),
            "edges": {k: middle([n["edges"][k] for n in networks]) for k in networks[0]["edges"]},
            "networks with a missing number": sum(bool(n["missing"]) for n in networks), "networks": networks}


def show(name: str, r: dict) -> None:
    pc = lambda x: "  - " if x is None else f"{100 * (x + 0.5):.0f}%"
    (b0, b1), (l0, l1), e = r["bluffs per 100 hands, sealed half"], r["exact loss"], r["edges"]
    counts = ", ".join(f"{r['outcomes'].count(o)} {o.lower()}" for o in sorted(set(r["outcomes"]), key=r["outcomes"].count, reverse=True))
    print(f"{name:52s} {r['verdict']:23s} bluffs {b0:.1f} -> {b1:.1f}   exact loss {l0:.3f} -> {l1:.3f}   fair score {pc(e['start'])} -> {pc(e['end'])}, fresh {pc(e['fresh'])}"
          f"   small network {pc(e['best start'])} -> fresh {pc(e['best fresh'])}"
          f"   one layer earlier {pc(e['one layer earlier, start'])} -> fresh {pc(e['one layer earlier, fresh'])}   ({counts})")
