"""Pool what `switch_off.py` measured in single networks and apply the rule of PLAN.md, section 8."""

from __future__ import annotations

import numpy as np

from .mismatch import draw_sums, interval
from .report import REPS, draws_of, said
from .switch_off import CLEANED, LAYERS

ENOUGH = 0.95  # it has to change more bluffs than this share of the random directions
OFF = ("signal", "weak hand", "about to bet")


def change(games: list, layer: str, what: str, k: int = 0, keep=None, reps=REPS) -> np.ndarray:
    """[1 + reps, (bluffs, strong raises)] by what share they change when direction k of the group
    `what` is off. Row 0 is the estimate. The rest draw whole spots and networks again. games: per
    game its networks. keep: which spots count, all of them if None."""
    total = 0
    for g, networks in enumerate(games):
        T = []
        for n in networks:
            use = np.ones(len(n["spots"]), bool) if keep is None else keep(n)
            before, after = n[layer]["made"]["before"][0][use], n[layer]["made"][what][k][use]
            T.append(np.stack([after - before, before], -1))
        T = np.stack(T)
        total = total + draw_sums(T[:, np.abs(T).sum((0, 2, 3)) > 0], reps, seed=g)  # spots without any raise don't count as spots
    return total[..., 0] / total[..., 1]


def all_changes(games: list, layer: str, what: str) -> np.ndarray:
    """[direction, (bluffs, strong raises)] the same for every direction of a group, without draws."""
    total = lambda what: sum(np.sum([n[layer]["made"][what].sum(1) for n in networks], 0) for networks in games)
    return total(what) / total("before") - 1


def loss_change(games: list, layer: str, what: str, k: int = 0, reps=REPS) -> np.ndarray:
    """[1 + reps] chips per hand, averaged over the games. It draws whole networks again."""
    parts = []
    for g, networks in enumerate(games):
        x = np.array([n[layer]["loss"][what][k] - n[layer]["loss"]["before"][0] for n in networks])
        q = np.random.default_rng([g, 5]).multinomial(len(x), np.full(len(x), 1 / len(x)), reps) / len(x)
        parts.append(np.append(x.mean(), q @ x))
    return np.mean(parts, 0)


def used(both: np.ndarray, random: np.ndarray) -> tuple:
    """(verdict, share of the random directions it beats, interval of bluffs minus strong raises)"""
    beats = float((abs(both[0, 0]) > np.abs(random[:, 0])).mean())
    gap = interval(both[:, 0] - both[:, 1], 95)
    apart = gap["low"] > 0 or gap["high"] < 0
    return "USED" if beats >= ENOUGH and apart else "NOT SHOWN TO BE USED", beats, gap


def switched(games: list, layer: str, what: str, random: dict, reps=REPS) -> dict:
    """What happens when one direction is off, and what the rule says about it."""
    both, on_sealed = change(games, layer, what, reps=reps), change(games, layer, what, keep=lambda n: n["sealed"], reps=reps)
    word, beats, gap = used(both, random["random"])
    return {"verdict": word, "bluffs": interval(both[:, 0], 95), "strong raises": interval(both[:, 1], 95), "bluffs minus strong raises": gap,
            "exact loss": interval(loss_change(games, layer, what, reps=reps), 95), "random directions it beats": beats,
            f"{CLEANED}, it beats": used(both, random[CLEANED])[1],
            "sealed half only": {"bluffs": interval(on_sealed[:, 0], 95), "strong raises": interval(on_sealed[:, 1], 95),
                                 "bluffs minus strong raises": interval(on_sealed[:, 0] - on_sealed[:, 1], 95)}}


def again_and_again(games: list, layer: str, reps=REPS) -> list:
    """One entry per round: what a fresh reader still finds on the sealed half with new cards, and
    how the play has changed by then. Entry 0 is the unchanged network."""
    out, bluffs = [], all_changes(games, layer, "rounds")
    for k in range(len(bluffs) + 1):
        draws = draws_of([[{"p": n[layer]["score"][k]} for n in networks] for networks in games], "p", reps)[0]
        out.append({"fresh reader": said(draws, 95), "bluffs": float(bluffs[k - 1, 0]) if k else 0.0,
                    "exact loss": float(loss_change(games, layer, "rounds", k - 1, 1)[0]) if k else 0.0})
    return out


def layer_report(games: list, layer: str, reps=REPS) -> dict:
    random = {name: all_changes(games, layer, name) for name in ("random", CLEANED)}
    per_hand = lambda i: float(np.mean([np.mean([n[layer]["made"]["before"][0][:, i].sum() for n in networks]) for networks in games]))
    typical = lambda x: {"middle": float(np.median(np.abs(x[:, 0]))), "95% point": float(np.quantile(np.abs(x[:, 0]), ENOUGH))}
    rounds = again_and_again(games, layer, reps)
    return {"before": {"bluffs per 100 hands": per_hand(0), "strong raises per 100 hands": per_hand(1),
                       "exact loss": float(np.mean([np.mean([n[layer]["loss"]["before"][0] for n in networks]) for networks in games]))},
            **switched(games, layer, "signal", random, reps), "random_directions": len(random["random"]),
            "change in bluffs, random directions": {name: typical(x) for name, x in random.items()},
            "to compare": {name: switched(games, layer, name, random, reps) for name in OFF[1:]},
            "share of the activity": {k: float(np.mean([np.median(n[layer]["share of the activity"][k]) for networks in games for n in networks]))
                                      for k in ("signal", "random", CLEANED)},
            "round after round": rounds,
            "rounds until a fresh reader finds nothing": next((k for k, r in enumerate(rounds) if "too little to judge" not in r["fresh reader"]
                                                               and r["fresh reader"]["low"] <= 0.5), None)}


def kind_report(games: list, reps=REPS) -> dict:
    """games: per game one measurement per network, None where it had too few clean comparisons."""
    left = [[n for n in networks if n is not None] for networks in games]
    games = [x for x in left if x]
    main, *others = LAYERS
    return layer_report(games, main, reps) | {"networks": [len(x) for x in left], "side report": {name: layer_report(games, name, reps) for name in others}}


def show(kind: str, r: dict, title: str) -> None:
    pc = lambda x: f"{100 * x['score']:+.1f}% [{100 * x['low']:+.1f}, {100 * x['high']:+.1f}]"
    b = r["before"]
    print(f"\nType {kind}, {title}: {r['verdict']}")
    print(f"  before: {b['bluffs per 100 hands']:.1f} bluffs and {b['strong raises per 100 hands']:.1f} strong raises per 100 hands, exact loss {b['exact loss']:.3f}")
    for name, x in (("signal", r), *r["to compare"].items()):
        l = x["exact loss"]
        print(f"  {name + ' off':17s} bluffs {pc(x['bluffs'])}   strong raises {pc(x['strong raises'])}   exact loss {l['score']:+.3f} [{l['low']:+.3f}, {l['high']:+.3f}]"
              f"   beats {100 * x['random directions it beats']:.0f}% of the random directions   by the rule: {x['verdict']}")
    for name, x in r["change in bluffs, random directions"].items():
        print(f"  {name}: bluffs change by {100 * x['middle']:.1f}% in the middle, 95% of them by less than {100 * x['95% point']:.1f}%")
    f = [x["fresh reader"] for x in r["round after round"]]
    print("  fresh reader, round after round: " + ", ".join(f"{100 * x['score']:.0f}% [{100 * x['low']:.0f}, {100 * x['high']:.0f}]" for x in f))
    print(f"  rounds until it finds nothing: {r['rounds until a fresh reader finds nothing']}   bluffs after the last round {100 * r['round after round'][-1]['bluffs']:+.1f}%")
