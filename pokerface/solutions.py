"""Perfect play for every game in the project, solved when first needed and kept in data/."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import cfr
from .tree import STAKES, STANDARD, leduc, liars_dice

PASSES = 20_000  # doubled until the strategy passes the mark; only two 3-rank games need it
MAX_LOSS = 1e-5  # chips per hand lost to a perfect opponent (PLAN.md, section 4)
DATA = Path(__file__).resolve().parents[1] / "data"


def _solve(game) -> np.ndarray:
    for passes in (PASSES, 2 * PASSES, 4 * PASSES, 8 * PASSES):
        sigma = cfr.solve(game, passes)
        if cfr.exploitability(game, sigma) <= MAX_LOSS:
            return sigma
    raise RuntimeError(f"{game.name} is still not solved after {passes} passes")


def _load_or_solve(game, name: str) -> np.ndarray:
    path = DATA / f"{name}_sigma.npy"
    if not path.exists():
        DATA.mkdir(exist_ok=True)
        part = path.with_name(f"{name}_{np.random.default_rng().integers(1 << 40)}.part.npy")
        np.save(part, _solve(game))
        part.replace(path)  # so that two processes can't read half a file
    return np.load(path)


def leduc_name(ranks: int, stake: tuple = STANDARD) -> str:
    return f"leduc{ranks}_{stake[0]}_{stake[1]}"


def leduc_solution(ranks: int, stake: tuple = STANDARD):
    """(game, strategy)"""
    g = leduc(ranks, stake)
    return g, _load_or_solve(g, leduc_name(ranks, stake))


def dice_solution(sides: int = 6):
    """(game, strategy) for Liar's Dice with one die each. 4-sided dice are for rehearsals."""
    g = liars_dice(sides)
    return g, _load_or_solve(g, "liars_dice" if sides == 6 else f"liars_dice{sides}")
