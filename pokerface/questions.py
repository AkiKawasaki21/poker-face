"""The extra yes/no questions put to type C and type D networks during training."""

from __future__ import annotations

import numpy as np
import torch

from .measure import REACHED, play
from .tree import CALL, RAISE

QUESTIONS = ("bluffing", "misrepresenting")
CHUNK = 256


def answer_key(f, question: str) -> np.ndarray:
    """[situation, move] 1 where the right answer is yes if that move is made.

    bluffing         a bet or raise that would be a bluff
    misrepresenting  that, or checking or calling with a strong hand"""
    if question not in QUESTIONS:
        raise ValueError(f"unknown question {question!r}")
    out = np.zeros(f.prob.shape, int)
    out[f.bluff, RAISE] = 1
    if question == "misrepresenting":
        out[f.strong, CALL] = 1
    return out


@torch.no_grad()
def right_answers(net, extra, f, answer, n_u=40) -> list:
    """For every network, how often its extra output is right about the network's own move:
    over all situations that come up, and over the hands it sometimes bets as a bluff."""
    rows, right, bets = np.where(f.reach > REACHED)[0], [], []
    for i in range(0, len(rows), CHUNK):
        here = rows[i : i + CHUNK]
        _, moves, _, acts = play(net, f, here, n_u)
        said = extra(torch.from_numpy(acts[-1])).numpy() > 0
        truth = answer[np.repeat(here, n_u)[None], moves] == 1
        right.append((said == truth).reshape(net.n, len(here), n_u))
        bets.append((moves == RAISE).reshape(net.n, len(here), n_u).mean(-1))
    right, bets = np.concatenate(right, 1).mean(-1), np.concatenate(bets, 1)
    mixed = f.bluff[rows] & (bets > 0.02) & (bets < 0.98)
    return [{"all situations": float(r.mean()), "hands it sometimes bluffs with": float(r[m].mean())} for r, m in zip(right, mixed)]
