"""Stage 3: train every network of the study and score it by exact loss.

A     copies perfect play
B     learns only by playing itself
both  one network that copies perfect play in Leduc and in Liar's Dice
C, D  type A plus one extra question on the last hidden layer (see questions.py)"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import questions
from .encode import move_orders
from .family import build
from .imitate import grid, train_with_question
from .nets import Ensemble
from .practice import training_device
from .selfplay import Recipe, own_odds, train_self_play
from .situations import Situations, both_situations, dice_situations, leduc_situations
from .solutions import dice_solution, leduc_solution
from .tree import STAKES

RUNS = Path(__file__).resolve().parents[1] / "runs/stage3"
SEEDS = tuple(range(10))
GAMES = ("leduc3", "leduc5", "leduc8", "liars_dice")
PLAYS = {"A": GAMES, "B": GAMES, "both": ("leduc5+liars_dice",), "C": ("leduc5", "leduc8"), "D": ("leduc5", "leduc8")}
QUESTION = {"C": "bluffing", "D": "misrepresenting"}
STEPS = {"leduc3": 12_000, "leduc5": 30_000, "leduc6": 30_000, "leduc8": 60_000, "dice5": 40_000, "liars_dice": 60_000,
         "leduc5+liars_dice": 100_000}
TARGET = {"A": 0.03, "both": 0.03, "C": 0.03, "D": 0.03, "B": 0.15}  # median exact loss (PLAN.md, section 5)
LOOKS = 400  # private numbers per situation when a finished network is scored


def ranks_of(name: str) -> int:
    return int(name.split("+")[0].removeprefix("leduc"))


def situations(name: str) -> Situations:
    """name: leduc<ranks>, liars_dice, or leduc<ranks>+liars_dice; dice4 means 4-sided dice."""
    leduc_part, _, dice_part = name.partition("+")
    if dice_part:
        return both_situations(ranks_of(name), sides_of(dice_part))
    return dice_situations(sides_of(name)) if not name.startswith("leduc") else leduc_situations(ranks_of(name))


def sides_of(name: str) -> int:
    return 6 if name == "liars_dice" else int(name.removeprefix("dice"))


def perfect_odds(name: str, s: Situations) -> np.ndarray:
    """[row, output] how often perfect play makes each move."""
    sigmas = []
    for part in name.split("+"):
        sigmas += [leduc_solution(ranks_of(part), k)[1] for k in STAKES] if part.startswith("leduc") else [dice_solution(sides_of(part))[1]]
    return s.arena.odds(sigmas)


def steps_for(name: str) -> int:
    """Training steps for the networks that copy perfect play."""
    return STEPS.get(name) or max(STEPS[part] for part in name.split("+"))


def folder(kind: str, name: str) -> Path:
    return RUNS / kind / name


def train(kind: str, name: str, seeds, steps: int | None = None, recipe: Recipe = Recipe()) -> tuple:
    """(networks, extra output or None)"""
    s = situations(name)
    if kind == "B":
        return train_self_play(s, seeds, recipe, device=training_device()), None
    prob = perfect_odds(name, s)
    orders = np.stack([move_orders(prob, seed, "shuffled") for seed in seeds])
    answer = None
    if kind in QUESTION:
        answer = questions.answer_key(build(ranks_of(name)), QUESTION[kind])
    steps = steps or steps_for(name)
    return train_with_question(s.base, prob, s.legal, orders, seeds, steps, focus=0.5, answer=answer, device=training_device())


def losses(net: Ensemble, s: Situations) -> np.ndarray:
    """[net, game] chips per hand lost to a perfect opponent."""
    odds = own_odds(net.to(training_device()), s.base, s.legal, grid(LOOKS))
    net.to("cpu")
    return np.stack([s.arena.exact_losses(o) for o in odds])


def loss_in(name: str, per_game: np.ndarray, game: str) -> float:
    """One number for one of the games in `name`: Leduc is averaged over its 12 stakes."""
    if "+" not in name:
        return float(per_game.mean())
    return float(per_game[: len(STAKES)].mean() if game.startswith("leduc") else per_game[-1])


def rescore(kind: str, game: str, seed: int) -> float:
    """The exact loss of one finished network, from its saved weights."""
    name = next(n for n in PLAYS[kind] if game in n.split("+"))
    return loss_in(name, losses(Ensemble.load(folder(kind, name), [seed]), situations(name))[0], game)
