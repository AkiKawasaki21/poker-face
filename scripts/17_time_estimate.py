"""How long will the whole study take? (PLAN.md, section 5: over 24 hours, stage 6 shrinks.)
Uses the measured training time of at least one network of each type, and times real rounds of
stage 6 and one full measurement per game here. Training runs on the graphics chip, all seeds
of a game together. Measuring runs on the processor, three networks side by side.
    17_time_estimate.py"""
import json, os, time
from pathlib import Path

import numpy as np
import torch

from pokerface.family import build, own_family
from pokerface.hiding import fresh_alarms, hide
from pokerface.imitate import grid
from pokerface.moments import hide as hide_spots
from pokerface.nets import Ensemble
from pokerface.practice import training_device
from pokerface.selfplay import Recipe, own_odds
from pokerface.stage3 import PLAYS, SEEDS, folder, ranks_of, situations
from pokerface.study import REAL, measure, sealed_spots

ROOT = Path(__file__).resolve().parents[1]
SIDE_BY_SIDE, LIMIT = 3, 24.0  # processes, hours
HIDE_ROUNDS, TIMED = 150, 4  # rounds of stage 6 per network, and how many of them are timed
SETTINGS = 2 * 2 * 3  # detectors x (fixed, retrained) x penalty strengths


def seconds(f, *a):
    t = time.time()
    f(*a)
    return time.time() - t


def stage3():
    """{type and games: seconds per network}, from the networks already trained."""
    out = {}
    for kind, names in PLAYS.items():
        for name in names:
            done = [json.loads(p.read_text())["seconds"] for p in folder(kind, name).glob("seed*.json")]
            out[f"{kind}, {name}"] = float(np.mean(done)) if done else None
    rate = {}  # a type not trained on this game yet: scale it like type A, or type B
    for key, t in out.items():
        kind, name = key.split(", ")
        rate.setdefault(kind, []).append((t, len(situations(name).base))) if t else None
    for key, t in out.items():
        kind, name = key.split(", ")
        if t is None:
            known = rate[kind if kind in rate else "A"]
            out[key] = float(np.mean([a / b for a, b in known])) * len(situations(name).base)
    return out


def hiding(name):
    """(seconds per round for all ten networks with a fixed detector, with one retrained every round)"""
    s, f, net = situations(name), build(ranks_of(name)), Ensemble.load(folder("B", name), SEEDS)
    open_half = lambda x: hide_spots(x, shut)
    shut = sealed_spots(REAL, f, name)
    alarms = fresh_alarms(net, [open_half(own_family(f, o)) for o in own_odds(net, s.base, s.legal, grid(100))], "better")
    recipe = Recipe(rounds=TIMED, average_from=1, settle=0)
    return [seconds(hide, net, s, f, open_half, "better", alarms, 0.3, again, recipe, training_device()) / TIMED for again in (False, True)]


if __name__ == "__main__":
    torch.set_num_threads(1)
    load = os.getloadavg()[0]
    train = stage3()
    rounds = {name: hiding(name) for name in REAL.games}
    look = {name: seconds(measure, REAL, "open", "A", name, 0) for name in REAL.games}
    hours = lambda s: s / 3600 / SIDE_BY_SIDE
    parts = {
        "stage 3, all 130 networks": sum(train.values()) * len(SEEDS) / 3600,
        "stage 4, open half and final test": hours(3 * 4 * len(SEEDS) * sum(look.values())),
        "stage 5": hours(2 * len(SEEDS) * sum(look.values())),
        "stage 6, 240 networks": SETTINGS * sum(HIDE_ROUNDS * np.mean(r) / 3600 + hours(len(SEEDS) * look[n] / 2) for n, r in rounds.items())}
    total = sum(parts.values())
    out = {"seconds per network, stage 3": train, "seconds per round for ten networks, stage 6 (fixed, retrained)": rounds,
           "seconds to measure one network": look, "hours": parts, "total hours": total, "limit": LIMIT,
           "machine load when timed": load}
    (ROOT / "results/17_time_estimate.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print("Over the limit: shrink stage 6" if total > LIMIT else "Under the limit: nothing shrinks")
