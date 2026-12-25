"""Type A networks: copy the solved strategy, with the private number choosing."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from . import cfr
from .encode import leduc_inputs, move_from_private, move_orders, with_private
from .labels import Key
from .nets import Ensemble, masked, run
from .tree import Game

BLOCK = 100  # training steps' worth of data drawn at a time


def train_copy(game: Game, key: Key, seeds, steps=8_000, batch=2048, lr=3e-3, order="fixed") -> Ensemble:
    base = torch.from_numpy(leduc_inputs(game, key.node, key.hand))
    legal = torch.from_numpy(key.legal)
    net = Ensemble.fresh(seeds, base.shape[1] + 1, game.n_actions)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    rngs = [np.random.default_rng([int(s), 1]) for s in seeds]
    orders = np.stack([move_orders(key, s, order) for s in seeds])
    for t in range(steps):
        if t % BLOCK == 0:
            rows = np.stack([r.integers(0, len(base), (BLOCK, batch)) for r in rngs], 1)
            us = np.stack([r.random((BLOCK, batch)) for r in rngs], 1)
            own = orders[np.arange(len(seeds))[None, :, None], rows]
            want = move_from_private(
                key.prob[rows.ravel()], us.ravel(), own.reshape(-1, game.n_actions)).reshape(rows.shape)
            rows, us, want = map(torch.from_numpy, (rows, us.astype(np.float32), want))
        k = t % BLOCK
        for g in opt.param_groups:
            g["lr"] = lr * 0.5 * (1 + np.cos(np.pi * t / steps)) + 1e-6
        x = torch.cat([base[rows[k]], us[k][..., None]], -1)
        out = masked(net(x), legal[rows[k]])
        loss = F.cross_entropy(out.flatten(0, 1), want[k].flatten(), reduction="sum") / batch
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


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
