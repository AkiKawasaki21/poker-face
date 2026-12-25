"""Stage 6, hide and seek: keep playing for chips, but pay whenever a detector fires.

It starts from finished self-taught networks and goes on like selfplay.py, with two changes.
  1. Every alarm costs chips, so moves that set it off become worse, along with every earlier
     move that leads there. A network can escape by playing differently.
  2. While it practises, it is also pushed to lower the detector's score on its own activity.
     So it can escape by changing what is inside instead.
Every network has its own detector, a straight-line one (number 2, 5 or 7). It either stays as
it is, or is trained again every round on the network as it is now, on the open half only."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import cfr
from .detectors import alarm_level, fit_readers
from .encode import move_orders
from .family import own_family
from .imitate import grid
from .moments import leduc_moments
from .nets import Ensemble, masked
from .practice import RightMoves
from .selfplay import GOLDEN, Goal, Recipe, count, draw, mistakes, own_odds
from .situations import Situations
from .tree import DECISION

START_ROUND = 100  # it goes on from here, so that steps are small from the beginning
RELABEL = 10  # a retrained detector gets fresh labels for weak hands and bluffs every so many rounds
LOOKS = 4  # private numbers per situation when a detector is trained again


@dataclass(frozen=True)
class Alarms:
    """One detector per network. It fires where activity @ w + b > 0."""
    w: np.ndarray  # [net, unit]
    b: np.ndarray  # [net]
    size: np.ndarray  # [net] how much the score usually varies, to make "how close" comparable


def fresh_alarms(net: Ensemble, families: list, name: str) -> Alarms:
    """Detector `name`, trained on each network as it is now. families: per network its games
    with the labels of its own play, open half only."""
    found = []
    for k, f in enumerate(families):
        m, _ = leduc_moments(net.only(k), f, None, LOOKS)
        line = fit_readers(m, None, None, (name,))[name]
        s = line(m.X, m.raised)
        found.append((line.w, line.b - alarm_level(s, m), np.std(s)))
    return Alarms(*(np.array(x, float) for x in zip(*found)))


def tensors(a: Alarms, device) -> tuple:
    return tuple(torch.from_numpy(x.astype(np.float32)).to(device) for x in (a.w / a.size[:, None], a.b / a.size))


@torch.no_grad()
def look_with_alarms(net: Ensemble, x0, ok, us, alarms: Alarms) -> tuple:
    """(moves, whether the alarm goes off), both [net, private number, situation]."""
    x, (w, b), moves, fires = torch.cat([x0, torch.zeros_like(x0[:, :1])], 1), tensors(alarms, x0.device), [], []
    for u in us:
        x[:, -1] = float(u)
        out, acts = net(x, layers=True)
        moves.append(masked(out, ok).argmax(-1).to(torch.uint8))
        fires.append((acts[-1] @ w[..., None])[..., 0] + b[:, None] > 0)
    return torch.stack(moves, 1), torch.stack(fires, 1)


def costs(moves: torch.Tensor, fires: torch.Tensor, width: int) -> np.ndarray:
    """[net, situation, move] how often the alarm goes off when the network makes that move."""
    made = torch.stack([moves == a for a in range(width)], -1)
    return ((made & fires[..., None]).sum(1) / made.sum(1).clamp(min=1)).cpu().numpy().astype(float)


def later_costs(arena, odds: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """[situation, move] what a move leads to: the average cost of the player's own later moves."""
    out = np.zeros(cost.shape)
    for k, b in enumerate(arena.boards):
        s, c = arena.sigma(k, odds), arena.sigma(k, cost)
        reach = cfr.reach_of(b.game, s, b.compiled)
        # how likely the cards and the opponent's moves are, for each own hand of either player
        mass = np.stack([np.einsum("ngh,nh->ng", b.weight, reach[:, 1]), np.einsum("ngh,ng->nh", b.weight, reach[:, 0])])
        total = np.zeros(mass.shape)  # [player, node, own hand]
        for i in range(len(b.game.nodes) - 1, -1, -1):
            n = b.game.nodes[i]
            for me in range(2):
                own = n.kind == DECISION and n.player == me
                for slot, kid in enumerate(n.children):
                    total[me, i] += s[i, :, slot] * (total[me, kid] + c[i, :, slot] * mass[me, i]) if own else total[me, kid]
        me, (r, a) = b.compiled.player[b.node], np.nonzero(b.slot >= 0)
        kid, m = b.compiled.child[b.node[r], b.slot[r, a]], mass[me, b.node, b.hand][r]
        out[arena.rows[k].start + r, a] = total[me[r], kid, b.hand[r]] / np.where(m > 1e-12, m, np.inf)
    return out


class PayingGoal(Goal):
    """Like the goal of self-play, but alarms cost chips."""

    def __init__(self, arena, recipe: Recipe, odds: np.ndarray):
        super().__init__(arena, recipe)
        self.aim = 0.999 * odds + 0.001 * self.aim  # it starts from how the network plays now

    def pay(self, odds, t, cost) -> None:
        self.nudge(self.arena.worth(odds)[0] - cost - later_costs(self.arena, odds, cost), t)


def practise_hiding(net, opt, x0, ok, right_move, examples, alarms: Alarms, strength: float, recipe: Recipe) -> None:
    shape, (w, b) = (net.n, recipe.updates, recipe.batch), tensors(alarms, x0.device)
    rows, us = (torch.from_numpy(np.stack(e).reshape(shape)) for e in zip(*examples))
    rows, us = rows.to(x0.device), us.to(right_move.dtype).to(x0.device)
    want, us = right_move(rows, us), us.float()
    for j in range(recipe.updates):
        out, acts = net(torch.cat([x0[rows[:, j]], us[:, j, :, None]], -1), layers=True)
        close = torch.sigmoid(4 * ((acts[-1] @ w[..., None])[..., 0] + b[:, None]))  # a smooth version of "it fires"
        loss = F.cross_entropy(masked(out, ok[rows[:, j]]).flatten(0, 1), want[:, j].flatten(), reduction="sum") + strength * close.sum()
        opt.zero_grad()
        (loss / recipe.batch).backward()
        opt.step()


def hide(net: Ensemble, s: Situations, f, open_half, name: str, alarms: Alarms, strength: float, retrain: bool,
         recipe: Recipe, device="cpu") -> Ensemble:
    """Train networks (changed in place) to play well without setting off their detectors.
    strength: chips per alarm. f: their games. open_half(f): the same without the sealed spots."""
    net, width = net.to(device), s.legal.shape[1]
    x0, ok = torch.from_numpy(s.base).to(device), torch.from_numpy(s.legal).to(device)
    orders = np.stack([move_orders(s.legal, sd, "shuffled") for sd in net.seeds])
    rngs = [np.random.default_rng([sd, 8]) for sd in net.seeds]
    goals = [PayingGoal(s.arena, recipe, o) for o in own_odds(net, s.base, s.legal, grid(200))]
    opt = torch.optim.Adam(net.parameters(), lr=recipe.lr / 2)
    for t in range(1, recipe.rounds + recipe.settle + 1):
        if retrain and t % RELABEL == 1:
            mine = [open_half(own_family(f, o)) for o in own_odds(net, s.base, s.legal, grid(100))]
        if retrain:
            alarms = fresh_alarms(net, mine, name)
        us = (np.arange(recipe.looks) + t * GOLDEN % 1) / recipe.looks
        moves, fires = look_with_alarms(net, x0, ok, us, alarms)
        for goal, own, cost in zip(goals, count(moves, width), costs(moves, fires, width)):
            if t <= recipe.rounds:
                goal.pay(own, START_ROUND + t, strength * cost)
            elif t == recipe.rounds + 1:
                goal.settle()
        right_move = RightMoves(np.stack([g.aim for g in goals]), orders, device)
        examples = [draw(r, w, us, recipe.updates * recipe.batch, recipe.focus) for r, w in zip(rngs, mistakes(moves, right_move, us))]
        practise_hiding(net, opt, x0, ok, right_move, examples, alarms, strength, recipe)
    return net.to("cpu")
