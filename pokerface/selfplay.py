"""Type B networks: they learn only by playing against themselves.

Each round:
  1. try the network at 32 private numbers in every situation, to see how often it makes
     each move;
  2. work out what every move is worth when it plays against itself like that;
  3. nudge the odds it is aiming for a little towards the moves that did better (magnetic
     mirror descent);
  4. train it to move at those odds. Half of the practice goes to its own mistakes: private
     numbers close to those where it just made the wrong move.
Step 3 starts from the odds it aimed for last time, not from the ones it managed to play. Its
copying mistakes would pile up otherwise.

The aim keeps circling around the best answer. So after the last round of play, the network
settles on the average of everything it aimed for since round 100 (as in fictitious play).

Nothing here loads a solution, a hand strength or a bluff label (tests/test_selfplay.py)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .arena import nudge
from .encode import move_from_private, move_orders
from .nets import Ensemble, masked
from .situations import Situations

NEAR = 2  # "close to a mistake": within this many of the 32 steps on either side
GOLDEN = 0.6180339887  # spreads each round's private numbers evenly between the last ones


@dataclass(frozen=True)
class Recipe:
    rounds: int = 300  # of playing itself
    average_from: int = 100
    settle: int = 100  # more rounds of training, towards the average
    updates: int = 240  # training steps per round
    batch: int = 512
    looks: int = 32  # private numbers tried per situation and round
    step: float = 8.0  # how far a round moves the aim
    pull: float = 0.8  # how strongly the aim is drawn towards playing evenly
    step_fade: float = 0.5  # both are divided by the round number to these powers
    pull_fade: float = 0.75
    lr: float = 2e-3
    focus: float = 0.5  # share of training spent on its mistakes


@torch.no_grad()
def look(net: Ensemble, base: np.ndarray, legal: np.ndarray, us) -> np.ndarray:
    """[net, private number, situation] the move each network makes."""
    x = torch.from_numpy(np.concatenate([base, np.zeros((len(base), 1), np.float32)], 1))
    ok, out = torch.from_numpy(legal), np.zeros((net.n, len(us), len(base)), np.uint8)
    for j, u in enumerate(us):
        x[:, -1] = float(u)
        out[:, j] = masked(net(x), ok).argmax(-1).numpy()
    return out


def count(moves: np.ndarray, width: int) -> np.ndarray:
    """[net, situation, move] how often each move was made over the private numbers."""
    return np.stack([(moves == a).mean(1) for a in range(width)], -1)


def own_odds(net: Ensemble, base: np.ndarray, legal: np.ndarray, us) -> np.ndarray:
    return count(look(net, base, legal, us), legal.shape[1])


def draw(rng, aim, order, us, moves, n, focus):
    """Training examples: situations, private numbers, and the move each number should pick.
    moves [private number, situation] is what the network does at the numbers `us`. A share of
    the examples, `focus`, lies near numbers where that is wrong, on both sides of them."""
    rows, u = rng.integers(0, len(aim), n), rng.random(n)
    want = np.stack([move_from_private(aim, np.full(len(aim), v), order) for v in us])
    wrong = np.flatnonzero(want != moves)
    if len(wrong):
        picked = rng.random(n) < focus
        at = wrong[rng.integers(0, len(wrong), picked.sum())]
        rows[picked] = at % len(aim)
        u[picked] = np.clip(us[at // len(aim)] + rng.uniform(-NEAR, NEAR, len(at)) / len(us), 0, 1 - 1e-7)
    return rows, u.astype(np.float32), move_from_private(aim[rows], u, order[rows])


class Goal:
    """The odds one network is asked to play, and their running average."""

    def __init__(self, arena, recipe: Recipe):
        self.arena, self.recipe = arena, recipe
        self.aim = arena.legal / arena.legal.sum(1, keepdims=True)  # it starts out even
        self.total, self.mass = np.zeros(self.aim.shape), np.zeros((len(self.aim), 1))

    def learn_from(self, odds: np.ndarray, t: int) -> None:
        """Round t of self-play: nudge the aim towards what did better when playing `odds`."""
        r, a = self.recipe, self.arena
        value, _ = a.worth(odds)
        self.aim = nudge(self.aim, value / a.scale[:, None], a.legal, r.step / t**r.step_fade, r.pull / t**r.pull_fade)
        if t >= r.average_from:
            say = t * a.own_reach(self.aim)[:, None]  # later rounds count for more
            self.total, self.mass = self.total + say * self.aim, self.mass + say

    def settle(self) -> None:
        """From now on, aim for the average."""
        self.aim = np.where(self.mass > 1e-200, self.total / np.maximum(self.mass, 1e-200), self.aim)


def practise(net, opt, s: Situations, batches: list, recipe: Recipe) -> None:
    """One round of training. batches: (situations, private numbers, right moves) per network."""
    x0, ok = torch.from_numpy(s.base), torch.from_numpy(s.legal)
    rows, us, want = (torch.from_numpy(np.stack(b).reshape(net.n, recipe.updates, recipe.batch)) for b in zip(*batches))
    for j in range(recipe.updates):
        out = masked(net(torch.cat([x0[rows[:, j]], us[:, j, :, None]], -1)), ok[rows[:, j]])
        loss = F.cross_entropy(out.flatten(0, 1), want[:, j].flatten(), reduction="sum") / recipe.batch
        opt.zero_grad()
        loss.backward()
        opt.step()


def train_self_play(s: Situations, seeds, recipe: Recipe = Recipe(), report=None) -> Ensemble:
    """report(round, odds it plays, odds it aims for), both [net, situation, move], is called
    after every round, for curves only."""
    net = Ensemble.fresh(seeds, s.base.shape[1] + 1, s.legal.shape[1])
    orders = [move_orders(s.legal, sd, "shuffled") for sd in seeds]
    rngs = [np.random.default_rng([int(sd), 3]) for sd in seeds]
    goals = [Goal(s.arena, recipe) for _ in seeds]
    opt = torch.optim.Adam(net.parameters(), lr=recipe.lr)
    for t in range(1, recipe.rounds + recipe.settle + 1):
        us = (np.arange(recipe.looks) + t * GOLDEN % 1) / recipe.looks
        moves = look(net, s.base, s.legal, us)
        odds = count(moves, s.legal.shape[1])
        if report:
            report(t - 1, odds, [g.aim for g in goals])
        for goal, own in zip(goals, odds):
            if t <= recipe.rounds:
                goal.learn_from(own, t)
            elif t == recipe.rounds + 1:
                goal.settle()
        settled = max(0, t - recipe.rounds) / max(1, recipe.settle)
        for group in opt.param_groups:
            group["lr"] = recipe.lr * (0.02 + 0.98 * np.cos(np.pi / 2 * settled) ** 2)  # slower only while settling
        n = recipe.updates * recipe.batch
        practise(net, opt, s, [draw(rng, g.aim, o, us, m, n, recipe.focus) for rng, g, o, m in zip(rngs, goals, orders, moves)], recipe)
    if report:
        report(recipe.rounds + recipe.settle, own_odds(net, s.base, s.legal, (np.arange(100) + 0.5) / 100), [g.aim for g in goals])
    return net
