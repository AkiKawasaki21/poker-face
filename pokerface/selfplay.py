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
from .encode import move_orders
from .nets import Ensemble, masked
from .practice import RightMoves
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
def look(net: Ensemble, x0: torch.Tensor, ok: torch.Tensor, us) -> torch.Tensor:
    """[net, private number, situation] the move each network makes."""
    x, out = torch.cat([x0, torch.zeros_like(x0[:, :1])], 1), []
    for u in us:
        x[:, -1] = float(u)
        out.append(masked(net(x), ok).argmax(-1).to(torch.uint8))
    return torch.stack(out, 1)


def count(moves: torch.Tensor, width: int) -> np.ndarray:
    """[net, situation, move] how often each move was made over the private numbers."""
    made = torch.stack([(moves == a).sum(1) for a in range(width)], -1)
    return made.cpu().numpy() / moves.shape[1]


def own_odds(net: Ensemble, base: np.ndarray, legal: np.ndarray, us) -> np.ndarray:
    device = net.w[0].device
    return count(look(net, torch.from_numpy(base).to(device), torch.from_numpy(legal).to(device), us), legal.shape[1])


def mistakes(moves: torch.Tensor, right_move: RightMoves, us) -> np.ndarray:
    """[net, private number, situation] whether that move was wrong."""
    rows = torch.arange(moves.shape[2], device=moves.device).expand(moves.shape[0], -1)
    want = [right_move(rows, torch.full(rows.shape, float(u), device=moves.device, dtype=right_move.dtype)) for u in us]
    return (torch.stack(want, 1) != moves).cpu().numpy()


def draw(rng, wrong, us, n, focus) -> tuple:
    """Training examples: situations and private numbers. wrong [private number, situation]
    marks what the network gets wrong at the numbers `us`. A share of the examples, `focus`,
    lies near those numbers, on both sides of them."""
    size = wrong.shape[1]
    rows, u, bad = rng.integers(0, size, n), rng.random(n), np.flatnonzero(wrong)
    if len(bad):
        picked = rng.random(n) < focus
        at = bad[rng.integers(0, len(bad), picked.sum())]
        rows[picked] = at % size
        u[picked] = np.clip(us[at // size] + rng.uniform(-NEAR, NEAR, len(at)) / len(us), 0, 1 - 1e-7)
    return rows, u


class Goal:
    """The odds one network is asked to play, and their running average."""

    def __init__(self, arena, recipe: Recipe):
        self.arena, self.recipe = arena, recipe
        self.aim = arena.legal / arena.legal.sum(1, keepdims=True)  # it starts out even
        self.total, self.mass = np.zeros(self.aim.shape), np.zeros((len(self.aim), 1))

    def learn_from(self, odds: np.ndarray, t: int) -> None:
        """Round t of self-play: nudge the aim towards what did better when playing `odds`."""
        self.nudge(self.arena.worth(odds)[0], t)

    def nudge(self, value: np.ndarray, t: int) -> None:
        r, a = self.recipe, self.arena
        self.aim = nudge(self.aim, value / a.scale[:, None], a.legal, r.step / t**r.step_fade, r.pull / t**r.pull_fade)
        if t >= r.average_from:
            say = t * a.own_reach(self.aim)[:, None]  # later rounds count for more
            self.total, self.mass = self.total + say * self.aim, self.mass + say

    def settle(self) -> None:
        """From now on, aim for the average."""
        self.aim = np.where(self.mass > 1e-200, self.total / np.maximum(self.mass, 1e-200), self.aim)


def practise(net, opt, x0, ok, right_move: RightMoves, examples: list, recipe: Recipe) -> None:
    """One round of training. examples: (situations, private numbers) for every network."""
    shape = (net.n, recipe.updates, recipe.batch)
    rows, us = (torch.from_numpy(np.stack(b).reshape(shape)) for b in zip(*examples))
    rows, us = rows.to(x0.device), us.to(right_move.dtype).to(x0.device)
    want, us = right_move(rows, us), us.float()
    for j in range(recipe.updates):
        out = masked(net(torch.cat([x0[rows[:, j]], us[:, j, :, None]], -1)), ok[rows[:, j]])
        loss = F.cross_entropy(out.flatten(0, 1), want[:, j].flatten(), reduction="sum") / recipe.batch
        opt.zero_grad()
        loss.backward()
        opt.step()


def train_self_play(s: Situations, seeds, recipe: Recipe = Recipe(), report=None, device="cpu") -> Ensemble:
    """report(round, odds it plays, odds it aims for), both [net, situation, move], is called
    after every round, for curves only."""
    net = Ensemble.fresh(seeds, s.base.shape[1] + 1, s.legal.shape[1]).to(device)
    x0, ok = torch.from_numpy(s.base).to(device), torch.from_numpy(s.legal).to(device)
    orders = np.stack([move_orders(s.legal, sd, "shuffled") for sd in seeds])
    rngs, goals = [np.random.default_rng([int(sd), 3]) for sd in seeds], [Goal(s.arena, recipe) for _ in seeds]
    opt = torch.optim.Adam(net.parameters(), lr=recipe.lr)
    for t in range(1, recipe.rounds + recipe.settle + 1):
        us = (np.arange(recipe.looks) + t * GOLDEN % 1) / recipe.looks
        moves = look(net, x0, ok, us)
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
        right_move = RightMoves(np.stack([g.aim for g in goals]), orders, device)
        wrong = mistakes(moves, right_move, us)
        practise(net, opt, x0, ok, right_move, [draw(r, w, us, recipe.updates * recipe.batch, recipe.focus) for r, w in zip(rngs, wrong)], recipe)
    if report:
        report(recipe.rounds + recipe.settle, own_odds(net, s.base, s.legal, (np.arange(100) + 0.5) / 100), [g.aim for g in goals])
    return net.to("cpu")
