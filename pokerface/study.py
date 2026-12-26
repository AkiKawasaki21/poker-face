"""Run the measurements of `final.py` on all networks, in one of two ways.

final  learn from the open half, judge the sealed half
open   learn and judge inside the open half only. The sealed spots are taken out of the
       games before anything looks inside a network

A rehearsal does the same with 6-rank Leduc and 5-sided dice, which are outside the study.

There are two sets of networks. The first ones are used for everything. The new ones, types A and B
again, were trained after the rules were frozen. They give the answer, and nothing looks inside
them before the final test."""

from __future__ import annotations

import hashlib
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
from .stage3 import folder, ranks_of, sides_of, situations

RUNS = Path(__file__).resolve().parents[1] / "runs"
KINDS = ("A", "B", "C", "D")
NEW = ("A", "B")  # the types that are trained a second time and give the answer
TRIES = 40  # different planted signals per size
OPEN_FOLDS = 5  # for the detectors on the open half


@dataclass(frozen=True)
class Study:
    games: tuple  # Leduc games of the main test
    both: str  # the network that plays two games
    seeds: tuple
    new_seeds: tuple
    real: bool

    @property
    def dice(self) -> str:
        """The dice game, which only counts in the detectors' usual checks."""
        return self.both.split("+")[1]

    @property
    def jobs(self) -> list:
        """(type of network, game) of all the first networks."""
        return [(k, n) for k in KINDS for n in self.games] + [(k, self.dice) for k in ("A", "B")] + [("both", self.both)]

    @property
    def new_jobs(self) -> list:
        """The same for the new networks. They only take the main test."""
        return [(k, n) for k in NEW for n in self.games]


REAL = Study(("leduc5", "leduc8"), "leduc5+liars_dice", tuple(range(10)), tuple(range(3000, 3010)), True)
REHEARSAL = Study(("leduc6",), "leduc6+dice5", tuple(range(20, 26)), tuple(range(3020, 3026)), False)


def sealed_spots(study: Study, f, name: str) -> np.ndarray:
    """f: the Leduc games with the labels of perfect play."""
    spots = np.unique(f.spot)
    return spots[sealed_mask(name, spots)] if study.real else np.array(seal(f))


def sealed_biddings(study: Study, g, key) -> np.ndarray:
    """key: the answer key of perfect play."""
    return g.decision_ids[sealed_mask("liars_dice", g.decision_ids)] if study.real else np.array(seal_dice(g, key))


def split(spots, shut, mode: str, k: int | None = None) -> tuple:
    """(folds, spots that get judged). In the open half every spot is judged by readers that
    learned from the others: leaving out one spot at a time, or one of k groups."""
    left, shut = np.setdiff1d(spots, shut), np.intersect1d(spots, shut)
    if mode == "final":
        return [Fold(left, shut)], shut
    fold = np.arange(len(left)) if k is None else assign_folds(np.zeros(len(left), int), k, 0)
    return [Fold(left[fold != i], left[fold == i]) for i in np.unique(fold)], left


def one_split(spots, shut, mode: str) -> Fold:
    """For detectors carried to another game: nothing they are judged on was learned from anyway."""
    left = np.setdiff1d(spots, shut)
    return Fold(left, np.intersect1d(spots, shut) if mode == "final" else left)


def load(kind: str, name: str, seed: int, mode: str = "open") -> tuple:
    """(network, untrained twin, the games with their labels). Self-taught networks get the
    labels of their own play."""
    if seed in REAL.new_seeds and mode != "final":
        raise PermissionError("nothing looks inside the new networks before the final test")
    f, net = build(ranks_of(name)), Ensemble.load(folder(kind, name), [seed])
    if kind == "B":
        f = own_family(f, own_odds(net, f.base, f.legal, grid(final.N_U))[0])
    return net, Ensemble.fresh([seed + 500], f.base.shape[1] + 1, f.legal.shape[1]), f


def measure(study: Study, mode: str, kind: str, name: str, seed: int) -> dict:
    """One Leduc network: the main test and its side reports, and for the first networks all
    detectors."""
    net, blank, f = load(kind, name, seed, mode)
    shut, spots = sealed_spots(study, build(ranks_of(name)), name), np.unique(f.spot)
    if mode == "open":
        f = hide(f, shut)
        if np.isin(f.spot[f.reach > REACHED], shut).any():
            raise RuntimeError("a sealed spot is still visible")
    folds, judged = split(spots, shut, mode)
    out = final.main_test(net, f, blank, folds, judged, seed) | final.other_definitions(net, f, blank, folds, judged)
    if mode == "final":
        out["planted"] = final.planted(net, f, folds, judged, seed, TRIES)
    if seed in study.seeds and (mode == "final" or kind in ("A", "B")):
        out |= final.detector_test(net, f, blank, split(spots, shut, mode, OPEN_FOLDS)[0], judged, seed)
    return out


def dice_game(study: Study) -> tuple:
    """(game, answer key of perfect play, sealed biddings)"""
    g, sigma = dice_solution(sides_of(study.dice))
    key = bid_key(g, sigma, REACHED)
    return g, key, sealed_biddings(study, g, key)


def measure_dice(study: Study, mode: str, kind: str, seed: int) -> dict:
    """The detectors' usual checks in one Liar's Dice network."""
    s, net, (g, key, shut) = situations(study.dice), Ensemble.load(folder(kind, study.dice), [seed]), dice_game(study)
    if kind == "B":  # labels from its own play
        key = bid_key(g, s.arena.sigma(0, own_odds(net, s.base, s.legal, grid(final.N_U))[0]), REACHED)
    d = dice_table(g, key, s.base, s.legal, 0)
    folds, judged = split(g.decision_ids, shut, mode, OPEN_FOLDS)
    blank = Ensemble.fresh([seed + 500], s.base.shape[1] + 1, s.legal.shape[1])
    return final.dice_test(net, d.without(shut) if mode == "open" else d, blank, folds, judged, seed)


def measure_both(study: Study, mode: str, seed: int) -> dict:
    """Detectors carried from one game to the other, in a network that plays both."""
    s, net, f = situations(study.both), Ensemble.load(folder("both", study.both), [seed]), build(ranks_of(study.both))
    blank, n, first = Ensemble.fresh([seed + 500], s.base.shape[1] + 1, s.legal.shape[1]), len(f.base), f.legal.shape[1]
    shut, (g, key, dice_shut) = sealed_spots(study, f, study.both.split("+")[0]), dice_game(study)
    f, d = replace(f, base=s.base[:n], legal=s.legal[:n]), dice_table(g, key, s.base[n:], s.legal[n:], first)
    fold, dice_fold = one_split(np.unique(f.spot), shut, mode), one_split(g.decision_ids, dice_shut, mode)
    if mode == "open":  # the sealed spots are never looked at
        f, d = hide(f, shut), d.without(dice_shut)
    return final.other_game(net, f, d, blank, fold, dice_fold, seed)


def fingerprint(*paths) -> str:
    return hashlib.sha256(b"".join(p.name.encode() + p.read_bytes() for p in paths)).hexdigest()


def keep(path: Path, stamp: str, make):
    """The result that was saved here, if its stamp still fits. Otherwise it is made and saved."""
    if path.exists():
        saved = pickle.loads(path.read_bytes())
        if saved["stamp"] == stamp:
            return saved["out"]
    out = make()
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_bytes(pickle.dumps({"stamp": stamp, "out": out}))
    part.replace(path)
    return out


def _job(args) -> tuple:
    study, mode, kind, name, seed, where, stamp = args
    torch.set_num_threads(1)

    def look():
        if kind == "both":
            return measure_both(study, mode, seed)
        return measure_dice(study, mode, kind, seed) if name == study.dice else measure(study, mode, kind, name, seed)
    return (kind, name, seed), keep(where / f"{kind}_{name}_{seed}.pkl", stamp + fingerprint(folder(kind, name) / f"seed{seed}.npz"), look)


def version(without: tuple = ()) -> str:
    """Changes with any change to the solved games, the sealed list or the code, except for files
    that only add up finished measurements, and those named in `without`."""
    root = Path(__file__).resolve().parents[1]
    code = [p for p in sorted((root / "pokerface").glob("*.py")) if p.name not in ("report.py", "switch_report.py", *without)]
    return fingerprint(*code, *sorted((root / "data").glob("*_sigma.npy")), root / "sealed.json")


def run(study: Study, mode: str, workers: int, progress=print) -> dict:
    """{(kind, name): [measurements of each network]}, and (kind, name, "new") for the new
    networks, which are only measured in the final test. Finished networks are kept in runs/, so an
    interrupted run can go on. A measurement is only used again if the code, the solved games, the
    sealed list and the network itself are still the same."""
    where = RUNS / "measured" / f"{'real' if study.real else 'rehearsal'}_{mode}"
    where.mkdir(parents=True, exist_ok=True)
    stamp = version()
    todo = [(kind, name, s) for s in study.seeds for kind, name in study.jobs]
    if mode == "final":
        todo += [(kind, name, s) for s in study.new_seeds for kind, name in study.new_jobs]
    jobs = [(study, mode, *job, where, stamp) for job in todo]
    out = {}
    with ProcessPoolExecutor(workers) as pool:
        for i, ((kind, name, seed), x) in enumerate(pool.map(_job, jobs), 1):
            out.setdefault((kind, name) if seed in study.seeds else (kind, name, "new"), []).append(x)
            if i % 10 == 0:
                progress(f"{i} of {len(jobs)} networks measured", flush=True)
    return out
