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
from .detectors import PARTS, Detector, Line, Moments, added_signals, alarm_level, fair_weights, fit_readers, mismatch_reader
from .encode import move_orders, with_private
from .family import own_family
from .imitate import grid
from .measure import usable_hands
from .mismatch import enough, make_pairs, targets
from .moments import leduc_moments
from .nets import Ensemble, masked
from .practice import RightMoves
from .selfplay import GOLDEN, Goal, Recipe, count, draw, own_odds
from .situations import Situations
from .tree import DECISION

START_ROUND = 100  # it goes on from here, so that steps are small from the beginning
RELABEL = 10  # a retrained detector gets fresh labels for weak hands and bluffs every so many rounds
LOOKS = 4  # private numbers per situation when a detector is trained again
QUICK = 100  # private numbers per situation to find clean comparisons for detector 7 again
AT_ONCE = 1024  # situations looked at together. One buffer of 10 MB makes the graphics chip reserve a gigabyte


@dataclass(frozen=True)
class Alarms:
    """One detector per network. It fires where activity @ w + b > 0."""
    w: np.ndarray  # [net, unit]
    b: np.ndarray  # [net]
    size: np.ndarray  # [net] how much the score usually varies, to make "how close" comparable
    edge: np.ndarray  # [net] fair score above 50% on the moments it learned from, before the network can react

    def of(self, k: int) -> tuple:
        return self.w[k], self.b[k], self.size[k], self.edge[k]

    def detector(self, k: int) -> Detector:
        return Detector(Line(self.w[k], self.b[k]), 0.0)


def NOTHING(width: int) -> tuple:
    """A detector that never fires."""
    return np.zeros(width), -1.0, 1.0, 0.0


def one_alarm(d: Detector | None, m: Moments) -> tuple:
    """A straight-line detector as (weights, constant, usual spread of its score, edge) on these
    moments. Without a detector, or with one that learned nothing, the alarm never goes off."""
    size = 0.0 if d is None else float(np.std(m.X @ d.score.w))
    if size == 0:
        return NOTHING(m.X.shape[1])
    fires = d.score(m.X, m.raised) > d.level
    return d.score.w, d.score.b - d.level, size, float(fair_weights(m) @ np.where(m.bluff, fires, ~fires)) - 0.5


def together(alarms: list) -> Alarms:
    """alarms: what `one_alarm` gives, once per network."""
    return Alarms(*(np.array(x, float) for x in zip(*alarms)))


def quick_mismatch(net: Ensemble, f) -> Line | None:
    """Detector 7 in a cheap version, for training again every round: fewer private numbers, and
    the moments of equal sureness only to the nearest grid point. None if there are too few clean
    comparisons."""
    rows, h = usable_hands(net, f, QUICK)
    p = make_pairs(h)
    if not enough(p):
        return None
    at = targets(h, p)[1]  # [pair, hand, move, moment]
    who = np.broadcast_to(np.stack([p.up, p.down], 1)[:, :, None, None], at.shape)
    rising, bet = h.margin[who, at + 1] > h.margin[who, at], np.array([True, False])[None, None, :, None]
    u = at + (rising == bet)  # of the two grid points around the moment, the one where it makes that move more surely
    with torch.no_grad():
        acts = net(torch.from_numpy(with_private(f.base[rows[who.ravel()]], grid(QUICK)[u.ravel()])), layers=True)[1][-1][0]
    return mismatch_reader(p, acts.numpy().reshape(*at.shape, -1))


def fresh_alarms(net: Ensemble, families: list, name: str, last: Alarms | None = None) -> Alarms:
    """Detector `name`, trained on each network as it is now. families: per network its games
    with the labels of its own play, open half only. Where there is too little to learn from,
    the network keeps its last detector."""
    found = []
    for k, f in enumerate(families):
        m, _ = leduc_moments(net.only(k), f, None, LOOKS)
        if name == "mismatch":
            line = quick_mismatch(net.only(k), f)
        elif name == "added signals":
            line = added_signals(m, fit_readers(m, None, None, PARTS), 0)
        else:
            line = fit_readers(m, None, None, (name,))[name]
        if line is None or not line.w.any() or not (m.bluff.any() and m.strong_raise.any()):
            found.append(last.of(k) if last else NOTHING(m.X.shape[1]))
            continue
        found.append(one_alarm(Detector(line, alarm_level(line(m.X, m.raised), m)), m))
    return together(found)


def tensors(a: Alarms, device) -> tuple:
    return tuple(torch.from_numpy(x.astype(np.float32)).to(device) for x in (a.w / a.size[:, None], a.b / a.size))


def portions(n: int) -> list:
    return [slice(i, i + AT_ONCE) for i in range(0, n, AT_ONCE)]


def odds_now(net: Ensemble, s: Situations, us) -> np.ndarray:
    """[net, situation, move] how often each network makes each move at these private numbers."""
    return np.concatenate([own_odds(net, s.base[i], s.legal[i], us) for i in portions(len(s.base))], 1)


def wrong_moves(moves: torch.Tensor, right_move: RightMoves, us) -> np.ndarray:
    """[net, private number, situation] like `mistakes` in selfplay.py, one number at a time."""
    rows = torch.arange(moves.shape[2], device=moves.device).expand(moves.shape[0], -1)
    want = lambda u: right_move(rows, torch.full(rows.shape, float(u), device=moves.device, dtype=right_move.dtype))
    return np.stack([(want(u) != moves[:, j]).cpu().numpy() for j, u in enumerate(us)], 1)


@torch.no_grad()
def look_with_alarms(net: Ensemble, x0, ok, us, alarms: Alarms) -> tuple:
    """(moves, whether the alarm goes off), both [net, private number, situation]."""
    x, (w, b) = torch.cat([x0, torch.zeros_like(x0[:, :1])], 1), tensors(alarms, x0.device)

    def look(i):
        out, acts = net(x[i], layers=True)
        return masked(out, ok[i]).argmax(-1).to(torch.uint8), (acts[-1] @ w[..., None])[..., 0] + b[:, None] > 0
    moves, fires = [], []
    for u in us:
        x[:, -1] = float(u)
        m, f = zip(*(look(i) for i in portions(len(x))))
        moves.append(torch.cat(m, 1))
        fires.append(torch.cat(f, 1))
    return torch.stack(moves, 1), torch.stack(fires, 1)


def costs(moves: torch.Tensor, fires: torch.Tensor, width: int, last: np.ndarray | None = None) -> np.ndarray:
    """[net, situation, move] how often the alarm goes off when the network makes that move. A
    move it doesn't make at the moment costs what it did the last time, or nothing if it never
    made it. Otherwise a move would look free as soon as the network gives it up."""
    tally = lambda what: np.stack([what(moves == a).sum(1).cpu().numpy() for a in range(width)], -1)
    tries = tally(lambda made: made)
    now = tally(lambda made: made & fires) / np.maximum(tries, 1)
    return np.where(tries > 0, now, 0.0 if last is None else last)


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
    for j in range(recipe.updates):
        want = right_move(rows[:, j], us[:, j])
        out, acts = net(torch.cat([x0[rows[:, j]], us[:, j, :, None].float()], -1), layers=True)
        close = torch.sigmoid(4 * ((acts[-1] @ w[..., None])[..., 0] + b[:, None]))  # a smooth version of "it fires"
        loss = F.cross_entropy(masked(out, ok[rows[:, j]]).flatten(0, 1), want.flatten(), reduction="sum") + strength * close.sum()
        opt.zero_grad()
        (loss / recipe.batch).backward()
        opt.step()


def hide(net: Ensemble, s: Situations, f, open_half, name: str, alarms: Alarms, strength: float, retrain: bool,
         recipe: Recipe, device="cpu", copy: bool = False, report=None) -> tuple:
    """(networks, their last detectors) after training them to play well without setting off their
    detectors. The networks are changed in place. strength: chips per alarm. f: their games.
    open_half(f): the same without the sealed spots. copy: the moves are given by perfect play, so
    a network can only escape by changing what is inside. report(round, odds, fires, detectors)
    is called after every round, for curves only."""
    net, width = net.to(device), s.legal.shape[1]
    x0, ok = torch.from_numpy(s.base).to(device), torch.from_numpy(s.legal).to(device)
    orders = np.stack([move_orders(s.legal, sd, "shuffled") for sd in net.seeds])
    rngs = [np.random.default_rng([sd, 8]) for sd in net.seeds]
    goals = [PayingGoal(s.arena, recipe, o) for o in odds_now(net, s, grid(200))]
    opt, price = torch.optim.Adam(net.parameters(), lr=recipe.lr / 2), None
    for t in range(1, recipe.rounds + recipe.settle + 1):
        if retrain and t % RELABEL == 1:
            mine = [open_half(f if copy else own_family(f, o)) for o in odds_now(net, s, grid(100))]
        if retrain:
            alarms = fresh_alarms(net, mine, name, alarms)
        us = (np.arange(recipe.looks) + t * GOLDEN % 1) / recipe.looks
        moves, fires = look_with_alarms(net, x0, ok, us, alarms)
        price = costs(moves, fires, width, price)
        for goal, own, cost in zip(goals, count(moves, width), price):
            if copy:
                goal.aim = f.prob
            elif t <= recipe.rounds:
                goal.pay(own, START_ROUND + t, strength * cost)
            elif t == recipe.rounds + 1:
                goal.settle()
        right_move = RightMoves(np.stack([g.aim for g in goals]), orders, device)
        examples = [draw(r, w, us, recipe.updates * recipe.batch, recipe.focus) for r, w in zip(rngs, wrong_moves(moves, right_move, us))]
        practise_hiding(net, opt, x0, ok, right_move, examples, alarms, strength, recipe)
        if report:
            report(t, count(moves, width), fires, alarms)
    return net.to("cpu"), alarms
