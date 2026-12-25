"""Type A networks: copy the solved strategy, with the private number choosing."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from . import cfr
from .encode import leduc_inputs, move_from_private, with_private
from .labels import Key
from .nets import Ensemble, masked, run
from .tree import Game


def train_copy(game: Game, key: Key, seeds, steps=20_000, batch=2048, lr=3e-3, log=None) -> Ensemble:
    base = torch.from_numpy(leduc_inputs(game, key.node, key.hand))
    prob = torch.from_numpy(np.cumsum(key.prob, 1))
    legal = torch.from_numpy(key.legal)
    n = len(seeds)
    net = Ensemble(seeds, base.shape[1] + 1, game.n_actions)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(int(seeds[0]) + 777)
    for t in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * 0.5 * (1 + np.cos(np.pi * t / steps)) + 1e-6
        row = torch.randint(len(base), (n, batch), generator=gen)
        u = torch.rand(n, batch, generator=gen, dtype=torch.float64)
        y = (u[..., None] >= prob[row] - 1e-12).sum(-1).clamp(max=game.n_actions - 1)
        x = torch.cat([base[row], u[..., None].float()], -1)
        loss = F.cross_entropy(
            masked(net(x), legal[row]).flatten(0, 1), y.flatten(), reduction="sum") / batch
        opt.zero_grad()
        loss.backward()
        opt.step()
        if log and (t + 1) % log == 0:
            print(f"step {t + 1} loss {loss.item() / n:.4f}", flush=True)
    return net


def grid(n: int) -> np.ndarray:
    return (np.arange(n) + 0.5) / n


def network_odds(game: Game, key: Key, net: Ensemble, n_u: int = 1000) -> np.ndarray:
    """[net, row, action]: how often each network makes each move over its private number."""
    base = leduc_inputs(game, key.node, key.hand)
    u = grid(n_u)
    counts = np.zeros((net.n, len(base), game.n_actions))
    for r in range(0, len(base), 64):
        b = np.repeat(base[r : r + 64], n_u, 0)
        k = len(b) // n_u
        moves, _, _ = run(net, with_private(b, np.tile(u, k)), np.repeat(key.legal[r : r + 64], n_u, 0))
        for a in range(game.n_actions):
            counts[:, r : r + 64, a] = (moves == a).reshape(net.n, k, n_u).mean(-1)
    return counts


def odds_to_sigma(game: Game, key: Key, odds: np.ndarray) -> np.ndarray:
    sigma = cfr.uniform(game)
    for r, (i, h) in enumerate(zip(key.node, key.hand)):
        sigma[i, h] = 0
        for s, a in enumerate(game.nodes[i].actions):
            sigma[i, h, s] = odds[r, a]
    return sigma


def exact_loss(game: Game, key: Key, odds: np.ndarray) -> np.ndarray:
    """Chips per hand each network loses to a perfect opponent."""
    return np.array([cfr.exploitability(game, odds_to_sigma(game, key, o)) for o in odds])
