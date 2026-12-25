"""Type A networks: copy the solved strategy, with the private number choosing."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import cfr
from .encode import leduc_inputs, move_orders, with_private
from .labels import Key
from .nets import WIDTH, Ensemble, init_weights, masked, run
from .practice import RightMoves
from .tree import Game

BLOCK = 100  # training steps' worth of data drawn at a time


def train_moves(base, prob, legal, orders, seeds, steps, batch=2048, lr=3e-3, focus=0.0, device="cpu") -> Ensemble:
    """Teach networks to make the move their private number picks.

    base [situation, input], prob and legal [situation, move], orders [net, situation, move].
    focus: share of training drawn only from situations where perfect play mixes."""
    return train_with_question(base, prob, legal, orders, seeds, steps, batch, lr, focus, device=device)[0]


def train_with_question(base, prob, legal, orders, seeds, steps, batch=2048, lr=3e-3, focus=0.0, answer=None, weight=1.0, device="cpu"):
    """The same, with one extra output on the last hidden layer that must answer a yes/no
    question about the move being made. answer [situation, move] is 1 where the right answer
    is yes. Returns (networks, extra output). Without a question the training is exactly that
    of train_moves, and the extra output is None."""
    n, k = len(base), prob.shape[1]
    x0, ok = torch.from_numpy(base).to(device), torch.from_numpy(legal).to(device)
    right_move = RightMoves(np.broadcast_to(prob, (len(seeds), n, k)), np.asarray(orders), device)
    answers = None if answer is None else torch.from_numpy(answer.astype(np.float32)).to(device)
    mixed = np.where((prob.max(1) < 0.995))[0]
    net = Ensemble.fresh(seeds, base.shape[1] + 1, k).to(device)
    extra = None if answer is None else ExtraOutput(seeds).to(device)
    params = [*net.parameters(), *(extra.parameters() if extra else ())]
    opt = torch.optim.Adam(params, lr=lr)
    rngs = [np.random.default_rng([int(s), 1]) for s in seeds]
    for t in range(steps):
        if t % BLOCK == 0:
            rows = np.stack([r.integers(0, n, (BLOCK, batch)) for r in rngs], 1)
            us = np.stack([r.random((BLOCK, batch)) for r in rngs], 1)
            if focus:
                m = int(batch * focus)
                rows[:, :, :m] = np.stack([mixed[r.integers(0, len(mixed), (BLOCK, m))] for r in rngs], 1)
            rows, us = torch.from_numpy(rows).to(device), torch.from_numpy(us).to(right_move.dtype).to(device)
            want = right_move(rows.transpose(0, 1), us.transpose(0, 1)).transpose(0, 1)
            truth, us = None if answer is None else answers[rows, want], us.float()
        j = t % BLOCK
        for g in opt.param_groups:
            g["lr"] = lr * 0.5 * (1 + np.cos(np.pi * t / steps)) + 1e-6
        out, acts = net(torch.cat([x0[rows[j]], us[j][..., None]], -1), layers=True)
        loss = F.cross_entropy(masked(out, ok[rows[j]]).flatten(0, 1), want[j].flatten(), reduction="sum") / batch
        if extra:
            loss = loss + weight * F.binary_cross_entropy_with_logits(extra(acts[-1]), truth[j], reduction="sum") / batch
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.to("cpu"), extra.to("cpu") if extra else None


class ExtraOutput(nn.Module):
    """One yes/no output per network, reading the last hidden layer. Thrown away after training."""

    def __init__(self, seeds, width: int = WIDTH):
        super().__init__()
        start = [init_weights(int(s) + 500_000, [width, 1])[0] for s in seeds]
        self.w = nn.Parameter(torch.stack([w for w, _ in start]))
        self.b = nn.Parameter(torch.stack([b for _, b in start]))

    def forward(self, last: torch.Tensor) -> torch.Tensor:
        return torch.baddbmm(self.b, last, self.w)[..., 0]


def train_copy(game: Game, key: Key, seeds, steps=8_000, order="fixed", **kw) -> Ensemble:
    orders = np.stack([move_orders(key.prob, s, order, key.strength) for s in seeds])
    return train_moves(leduc_inputs(game, key.node, key.hand), key.prob, key.legal, orders, seeds, steps, **kw)


def grid(n: int) -> np.ndarray:
    return (np.arange(n) + 0.5) / n


def every_u(game: Game, key: Key, rows: np.ndarray, n_u: int):
    """Inputs for each chosen situation at n_u evenly spaced private numbers."""
    base = leduc_inputs(game, key.node[rows], key.hand[rows])
    x = with_private(np.repeat(base, n_u, 0), np.tile(grid(n_u), len(rows)))
    return x, np.repeat(key.legal[rows], n_u, 0)


def network_odds(game: Game, key: Key, net: Ensemble, n_u: int = 1000) -> np.ndarray:
    """[net, situation, action]: how often each network makes each move."""
    out = np.zeros((net.n, len(key.node), game.n_actions))
    for start in range(0, len(key.node), 64):
        rows = np.arange(start, min(start + 64, len(key.node)))
        moves, _, _ = run(net, *every_u(game, key, rows, n_u))
        for a in range(game.n_actions):
            out[:, rows, a] = (moves == a).reshape(net.n, len(rows), n_u).mean(-1)
    return out


def odds_to_sigma(game: Game, key: Key, odds: np.ndarray) -> np.ndarray:
    sigma = cfr.uniform(game)
    for r, (i, h) in enumerate(zip(key.node, key.hand)):
        for s, a in enumerate(game.nodes[i].actions):
            sigma[i, h, s] = odds[r, a]
    return sigma


def exact_loss(game: Game, key: Key, odds: np.ndarray) -> np.ndarray:
    """Chips per hand each network loses to a perfect opponent."""
    return np.array([cfr.exploitability(game, odds_to_sigma(game, key, o)) for o in odds])
