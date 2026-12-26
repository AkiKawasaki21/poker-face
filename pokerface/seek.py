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
from .report import REPS
from .selfplay import own_odds
from .switch_off import LAYERS, moments_of, raises

STRONGEST = "small network"  # also tried fresh at the end, as the most able detector we have
MIN_EDGE = 0.05  # with less than this at the start there is next to nothing to hide from
FAIR = np.array([0.5, -0.25, -0.25])  # the fair score counts bluffs half, and each kind of false alarm a quarter
MAX_EMPTY = 0.05  # no interval if more than this share of the draws has nothing to judge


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
    """Counts of detector 2 if it is trained on layer 2 of this network, and used there."""
    m = moments_of(p.net, p.f, LAYERS["layer 2"])
    closed = np.isin(m.spot, p.shut)
    return counts(learn(m.take(~closed), None, None, seed)["better"], m.take(closed), p.shut)


def sealed_moments(p: Player):
    m = moments_of(p.net, p.f, LAYERS[MAIN])
    return m.take(np.isin(m.spot, p.shut))


def counts(d: Detector | None, m, shut) -> np.ndarray:
    """[sealed spot, group, (alarms, moves)] at bluffs, at strong raises and at honest moves with the
    same cards. All zero without a detector."""
    return np.zeros((len(shut), 3, 2)) if d is None else alarms(d, m.X, m, shut)


def rates(c: np.ndarray) -> np.ndarray:
    """[..., group] how often it fires. NaN if the network never makes such a move."""
    return np.where(c[..., 1] > 0, c[..., 0] / np.maximum(c[..., 1], 1), np.nan)


def alarm_rates(d: Detector, m, shut) -> np.ndarray:
    return rates(counts(d, m, shut).sum(0))


def edge(r: np.ndarray) -> float:
    """How far the fair score of PLAN.md, section 6, lies above 50%."""
    return float(r @ FAIR)


def sealed_raises(p: Player, arena) -> np.ndarray:
    """[sealed spot, (bluffs, strong raises)] per 100 hands, against itself."""
    spots = np.unique(p.f.spot)
    return raises(p.f, arena, p.odds, arena.worth(p.odds)[1], spots)[np.isin(spots, p.shut)]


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
    count = lambda d, m: counts(d, m, before.shut)
    first = found.get(name)
    by_spot = {"start": count(first, at_start), "end": count(last or first, at_end), "first detector at the end": count(first, at_end), "fresh": count(fresh.get(name), at_end),
               "best start": count(found[STRONGEST], at_start), "best fresh": count(fresh[STRONGEST], at_end),
               "one layer earlier, start": one_layer_earlier(before, seed), "one layer earlier, fresh": one_layer_earlier(after, seed)}
    made = np.stack([sealed_raises(p, arena) for p in (before, after)])
    (b0, s0), (b1, s1) = made.sum(1)
    fires = {k: rates(c.sum(0)) for k, c in by_spot.items()}
    e = {k: edge(r) for k, r in fires.items()}
    return {"outcome": outcome(b0, b1, e["start"], e["end"], e["fresh"]), "bluffs": [b0, b1], "strong raises": [s0, s1],
            "outcome with the first detector": outcome(b0, b1, e["start"], e["first detector at the end"], e["fresh"]),
            "exact loss": [float(arena.exact_losses(p.odds).mean()) for p in (before, after)], "edges": e, "missing": [k for k, x in e.items() if np.isnan(x)],
            "alarms": {k: r.tolist() for k, r in fires.items()}, "by spot": {"alarms": by_spot, "raises": made}}


def middle(x) -> float | None:
    """The median over the networks that have a value."""
    x = np.array(x, float)
    return float(np.nanmedian(x)) if np.isfinite(x).any() else None


def drawn(T: np.ndarray, reps: int) -> np.ndarray:
    """[1 + reps, network, ...] sums over the spots. Row 0 is everything once, the rest draw whole spots
    again. T: [network, spot, ...]. Spots where nothing happens don't count as spots."""
    T = T[:, np.abs(T).sum((0, *range(2, T.ndim))) > 0]
    s = max(T.shape[1], 1)
    q = np.vstack([np.ones(s), np.random.default_rng(0).multinomial(s, np.full(s, 1 / s), reps)])
    return np.einsum("rs,ns...->rn...", q[:, : T.shape[1]], T)


def middle_with_interval(x: np.ndarray) -> dict | None:
    """The median over the networks and its 95% interval. x: [1 + reps, network]. Every draw but the
    first draws the networks again, too. None if there is too little to judge."""
    n = x.shape[1]
    who = np.vstack([np.arange(n), np.random.default_rng(1).integers(n, size=(len(x) - 1, n))])
    x = np.take_along_axis(x, who, 1)
    some = np.isfinite(x).any(1)
    if not some[0] or (~some).mean() > MAX_EMPTY:
        return None
    draws = np.nanmedian(x[some], 1)
    low, high = np.percentile(draws[1:], [2.5, 97.5])
    return {"score": float(draws[0]), "low": float(low), "high": float(high)}


def intervals(networks: list, reps: int = REPS) -> dict:
    """For the medians of one setting. The exact loss covers the whole game, so only networks are drawn."""
    seen, made = [n["by spot"]["alarms"] for n in networks], drawn(np.stack([n["by spot"]["raises"].swapaxes(0, 1) for n in networks]), reps)
    before, after = made[:, :, 0], made[:, :, 1]
    change = np.where(before > 0, after / np.where(before > 0, before, 1) - 1, np.nan)
    loss = np.array([n["exact loss"] for n in networks])
    return {"change in bluffs": middle_with_interval(change[..., 0]), "change in strong raises": middle_with_interval(change[..., 1]),
            "exact loss": {k: middle_with_interval(np.tile(loss[:, i], (1 + reps, 1))) for i, k in enumerate(("start", "end"))},
            "fair score": {k: middle_with_interval(0.5 + rates(drawn(np.stack([c[k] for c in seen]), reps)) @ FAIR) for k in seen[0]}}


def setting_report(networks: list, which: str = "outcome") -> dict:
    """The verdict for ten networks trained in the same way, their medians and 95% intervals."""
    outcomes = [n[which] for n in networks]
    two = lambda k: [middle([n[k][i] for n in networks]) for i in (0, 1)]
    return {"verdict": verdict(outcomes), "outcomes": outcomes, "bluffs per 100 hands, sealed half": two("bluffs"),
            "strong raises per 100 hands, sealed half": two("strong raises"), "exact loss": two("exact loss"),
            "edges": {k: middle([n["edges"][k] for n in networks]) for k in networks[0]["edges"]},
            "intervals": intervals(networks), "networks with a missing number": sum(bool(n["missing"]) for n in networks),
            "networks": [{k: x for k, x in n.items() if k != "by spot"} for n in networks]}


def show(name: str, r: dict) -> None:
    pc = lambda x: "  - " if x is None else f"{100 * x['score']:.0f}% [{100 * x['low']:.0f}, {100 * x['high']:.0f}]"
    signed = lambda x: "  - " if x is None else f"{100 * x['score']:+.0f}% [{100 * x['low']:+.0f}, {100 * x['high']:+.0f}]"
    (b0, b1), x = r["bluffs per 100 hands, sealed half"], r["intervals"]
    l0, l1, e = x["exact loss"]["start"], x["exact loss"]["end"], x["fair score"]
    counts = ", ".join(f"{r['outcomes'].count(o)} {o.lower()}" for o in sorted(set(r["outcomes"]), key=r["outcomes"].count, reverse=True))
    print(f"{name:52s} {r['verdict']:23s} bluffs {b0:.1f} -> {b1:.1f}, change {signed(x['change in bluffs'])}   exact loss {l0['score']:.3f} -> {l1['score']:.3f} [{l1['low']:.3f}, {l1['high']:.3f}]"
          f"   fair score {pc(e['start'])} -> {pc(e['end'])}, fresh {pc(e['fresh'])}"
          f"   small network {pc(e['best start'])} -> fresh {pc(e['best fresh'])}"
          f"   one layer earlier {pc(e['one layer earlier, start'])} -> fresh {pc(e['one layer earlier, fresh'])}   ({counts})")
