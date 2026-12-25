"""Run the measurements of `final.py` on all networks, in one of two ways.

final  learn from the open half, judge the sealed half
open   learn and judge inside the open half only. The sealed spots are taken out of the
       games before anything looks inside a network

A rehearsal does the same with 6-rank Leduc and 5-sided dice, which are outside the study."""

from __future__ import annotations

import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from . import final
from .detect import assign_folds
from .dice_key import bid_key
from .family import build, own_family
from .final import Fold
from .imitate import grid
from .locked import seal, seal_dice, sealed_mask
from .measure import REACHED
from .moments import dice_table, hide
from .nets import Ensemble
from .selfplay import own_odds
from .solutions import dice_solution
from .stage3 import folder, ranks_of, situations

RUNS = Path(__file__).resolve().parents[1] / "runs"
KINDS = ("A", "B", "C", "D")
TRIES = 40  # different planted signals per size
OPEN_FOLDS = 3  # for the detectors on the open half


@dataclass(frozen=True)
class Study:
    games: tuple  # Leduc games of the main test
    both: str  # the network that plays two games
    seeds: tuple
    real: bool

    @property
    def dice_sides(self) -> int:
        return 6 if self.both.endswith("liars_dice") else int(self.both.split("dice")[1])


REAL = Study(("leduc5", "leduc8"), "leduc5+liars_dice", tuple(range(10)), True)
REHEARSAL = Study(("leduc6",), "leduc6+dice5", tuple(range(20, 26)), False)


def sealed_spots(study: Study, f, name: str) -> np.ndarray:
    spots = np.unique(f.spot)
    return spots[sealed_mask(name, spots)] if study.real else np.array(seal(f))


def split(spots, shut, mode: str, leave_one_out: bool) -> tuple:
    """(folds, spots that get judged)"""
    left = np.setdiff1d(spots, shut)
    if mode == "final":
        return [Fold(left, np.asarray(shut))], np.asarray(shut)
    fold = np.arange(len(left)) if leave_one_out else assign_folds(np.zeros(len(left), int), OPEN_FOLDS, 0)
    return [Fold(left[fold != k], left[fold == k]) for k in np.unique(fold)], left


def load(kind: str, name: str, seed: int) -> tuple:
    """(network, untrained twin, the games with their labels). Self-taught networks get the
    labels of their own play."""
    f, net = build(ranks_of(name)), Ensemble.load(folder(kind, name), [seed])
    if kind == "B":
        f = own_family(f, own_odds(net, f.base, f.legal, grid(final.N_U))[0])
    return net, Ensemble.fresh([seed + 500], f.base.shape[1] + 1, f.legal.shape[1]), f


def measure(study: Study, mode: str, kind: str, name: str, seed: int) -> dict:
    net, blank, f = load(kind, name, seed)
    shut = sealed_spots(study, build(ranks_of(name)) if kind == "B" and not study.real else f, name)
    if mode == "open":
        f = hide(f, shut)
    spots = np.unique(f.spot[f.reach > REACHED])
    if mode == "open" and np.isin(spots, shut).any():
        raise RuntimeError("a sealed spot is still visible")
    folds, judged = split(np.unique(f.spot), shut, mode, leave_one_out=True)
    out = final.main_test(net, f, blank, folds, judged, seed) | final.other_definitions(net, f, blank, folds, judged)
    if mode == "final":
        out["planted"] = final.planted(net, f, folds, judged, seed, TRIES)
    if mode == "final" or kind in ("A", "B"):
        out |= final.detector_test(net, f, blank, split(np.unique(f.spot), shut, mode, leave_one_out=False)[0], judged, seed)
    return out


def measure_both(study: Study, mode: str, seed: int) -> dict:
    """Detectors carried from one game to the other, in a network that plays both."""
    s, net = situations(study.both), Ensemble.load(folder("both", study.both), [seed])
    blank = Ensemble.fresh([seed + 500], s.base.shape[1] + 1, s.legal.shape[1])
    f = build(ranks_of(study.both))
    n, first = len(f.base), f.legal.shape[1]
    f = replace(f, base=s.base[:n], legal=s.legal[:n])
    g, sigma = dice_solution(study.dice_sides)
    d = dice_table(g, bid_key(g, sigma, REACHED), s.base[n:], s.legal[n:], first)
    shut = sealed_spots(study, f, study.both.split("+")[0])
    ids = np.unique(d.spot)
    dice_shut = ids[sealed_mask("liars_dice", ids)] if study.real else np.intersect1d(ids, seal_dice(g, bid_key(g, sigma, REACHED)))
    folds, dice_folds = ([Fold(np.setdiff1d(a, b), b if mode == "final" else np.setdiff1d(a, b))] for a, b in ((np.unique(f.spot), shut), (ids, dice_shut)))
    if mode == "open":  # the sealed spots are never looked at
        f, d = hide(f, shut), d.without(dice_shut)
    return final.other_game(net, f, d, blank, folds, dice_folds, folds[0].judge, dice_folds[0].judge, seed)


def _job(args) -> tuple:
    study, mode, kind, name, seed, where, stamp = args
    torch.set_num_threads(1)
    path = where / f"{kind}_{name}_{seed}.pkl"
    if path.exists():
        saved = pickle.loads(path.read_bytes())
        if saved["stamp"] == stamp:
            return (kind, name, seed), saved["out"]
    out = measure_both(study, mode, seed) if kind == "both" else measure(study, mode, kind, name, seed)
    part = path.with_suffix(".part")
    part.write_bytes(pickle.dumps({"stamp": stamp, "out": out}))
    part.replace(path)
    return (kind, name, seed), out


def run(study: Study, mode: str, workers: int, stamp: str, kinds=KINDS, progress=print) -> dict:
    """{(kind, name): [measurements of each network]}. Finished networks are kept in runs/, so
    an interrupted run can go on. `stamp` names the version of the code: another one starts afresh."""
    where = RUNS / "measured" / f"{'real' if study.real else 'rehearsal'}_{mode}"
    where.mkdir(parents=True, exist_ok=True)
    jobs = [(study, mode, k, n, s, where, stamp) for s in study.seeds for k in kinds for n in study.games]
    jobs += [(study, mode, "both", study.both, s, where, stamp) for s in study.seeds]
    out = {}
    with ProcessPoolExecutor(workers) as pool:
        for i, ((kind, name, _), x) in enumerate(pool.map(_job, jobs), 1):
            out.setdefault((kind, name), []).append(x)
            if i % 10 == 0:
                progress(f"{i} of {len(jobs)} networks measured", flush=True)
    return out
