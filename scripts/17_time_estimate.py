"""How long will the whole study take? (PLAN.md, section 5: over 24 hours, stage 6 shrinks.)
Made before the full runs, from the 6-rank rehearsal networks: the measured training time of one
network of each type, a few real rounds of stage 6, and one full measurement. Bigger games are
scaled up by their number of situations.
Training runs on the graphics chip, all seeds of a game together. Measuring runs on the
processor, three networks side by side.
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
from pokerface.stage3 import PLAYS, SEEDS, folder, situations, steps_for
from pokerface.study import KINDS, REAL, REHEARSAL, measure, sealed_spots

ROOT = Path(__file__).resolve().parents[1]
GAME, SIDE_BY_SIDE, LIMIT = "leduc6", 3, 24.0  # practice game, processes, hours
HIDE_ROUNDS, TIMED = 150, 4  # rounds of stage 6 per network, and how many of them are timed
SETTINGS = 2 * 2 * 3  # detectors x (fixed, retrained) x penalty strengths


def seconds(f, *a):
    t = time.time()
    f(*a)
    return time.time() - t


def size(name):
    return len(situations(name).base)


def one_network(kind):
    """Seconds to train one network of this type on the practice game."""
    name = REHEARSAL.both if kind == "both" else GAME
    return float(np.mean([json.loads((folder(kind, name) / f"seed{s}.json").read_text())["seconds"] for s in REHEARSAL.seeds]))


def in_the_study(kind, name, measured):
    """Scaled to a game of the study: copying takes a fixed time per training step, self-play a
    time per situation."""
    if kind == "B":
        return measured * size(name) / size(GAME)
    return measured * steps_for(name) / steps_for(REHEARSAL.both if kind == "both" else GAME)


def hiding():
    """Seconds per round and network of stage 6, with a fixed detector and with one trained again
    every round."""
    s, f, net = situations(GAME), build(6), Ensemble.load(folder("B", GAME), REHEARSAL.seeds)
    shut = sealed_spots(REHEARSAL, f, GAME)
    open_half = lambda x: hide_spots(x, shut)
    alarms = fresh_alarms(net, [open_half(own_family(f, o)) for o in own_odds(net, s.base, s.legal, grid(100))], "better")
    recipe = Recipe(rounds=TIMED, average_from=1, settle=0)
    return [seconds(hide, net, s, f, open_half, "better", alarms, 0.3, again, recipe, training_device()) / TIMED / net.n for again in (False, True)]


if __name__ == "__main__":
    torch.set_num_threads(1)
    train = {kind: one_network(kind) for kind in PLAYS}
    rounds, look = hiding(), seconds(measure, REHEARSAL, "final", "A", GAME, REHEARSAL.seeds[0])
    grow = {name: size(name) / size(GAME) for name in REAL.games}
    measuring = sum(look * g for g in grow.values()) * len(SEEDS) / SIDE_BY_SIDE  # one type of network, both games
    parts = {
        "stage 3, 130 networks": sum(in_the_study(k, n, train[k]) for k, names in PLAYS.items() for n in names) * len(SEEDS),
        "stage 4, open half": 3 * 2 * measuring,  # three folds instead of one split, for types A and B
        "stage 4, final test": len(KINDS) * measuring,
        "stage 5": 2 * measuring,
        "stage 6, 240 networks": SETTINGS * sum(HIDE_ROUNDS * np.mean(rounds) * g * len(SEEDS) + look * g * len(SEEDS) / SIDE_BY_SIDE for g in grow.values())}
    hours = {k: float(v) / 3600 for k, v in parts.items()}
    total = sum(hours.values())
    out = {"seconds to train one network, 6 ranks": train, "seconds per network and round of stage 6 (fixed, retrained detector)": rounds,
           "seconds to measure one network": look, "hours": hours, "total hours": total, "limit": LIMIT, "machine load when timed": os.getloadavg()[0]}
    (ROOT / "results/17_time_estimate.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print("Over the limit: shrink stage 6" if total > LIMIT else "Under the limit: nothing shrinks")
