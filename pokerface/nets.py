"""Small ReLU networks, trained many seeds at a time with batched matrices.

Networks in one Ensemble share nothing: each has its own weights and its own
stream of training data, so a seed gives the same network whatever it is
grouped with.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

WIDTH, DEPTH = 128, 3
ILLEGAL = -1e9


def init_weights(seed: int, sizes: list) -> list:
    """He-style uniform start, one (weights, bias) pair per layer."""
    out = []
    for k, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        gen = torch.Generator().manual_seed(int(seed) * 1000 + k)
        bound = ((1.0 if k == len(sizes) - 2 else 6.0) / a) ** 0.5
        out.append(((torch.rand(a, b, generator=gen) * 2 - 1) * bound, torch.zeros(1, b)))
    return out


class Ensemble(nn.Module):
    def __init__(self, seeds, layers: list):
        """layers: one list of (weights, bias) per network."""
        super().__init__()
        self.seeds = tuple(int(s) for s in seeds)
        depth = len(layers[0])
        self.w = nn.ParameterList(nn.Parameter(torch.stack([l[k][0] for l in layers])) for k in range(depth))
        self.b = nn.ParameterList(nn.Parameter(torch.stack([l[k][1] for l in layers])) for k in range(depth))

    @classmethod
    def fresh(cls, seeds, n_in: int, n_out: int, width: int = WIDTH, depth: int = DEPTH) -> "Ensemble":
        sizes = [n_in] + [width] * depth + [n_out]
        return cls(seeds, [init_weights(s, sizes) for s in seeds])

    @property
    def n(self) -> int:
        return len(self.seeds)

    def forward(self, x: torch.Tensor, layers: bool = False):
        """x: [batch, in] shared by all networks, or [n, batch, in]."""
        h = x.expand(self.n, *x.shape) if x.dim() == 2 else x
        acts = []
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            h = torch.baddbmm(b, h, w)
            if i < len(self.w) - 1:
                h = torch.relu(h)
                acts.append(h)
        return (h, acts) if layers else h

    def only(self, i: int) -> "Ensemble":
        """A copy of network number i alone, on the processor."""
        return Ensemble([self.seeds[i]], [[(w[i].detach().cpu().clone(), b[i].detach().cpu().clone()) for w, b in zip(self.w, self.b)]])

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for i, s in enumerate(self.seeds):
            arrays = {f"w{k}": w[i].detach().cpu().numpy() for k, w in enumerate(self.w)}
            arrays |= {f"b{k}": b[i].detach().cpu().numpy() for k, b in enumerate(self.b)}
            np.savez(folder / f"seed{s}.npz", **arrays)

    @classmethod
    def load(cls, folder: Path, seeds) -> "Ensemble":
        layers = []
        for s in seeds:
            z = np.load(folder / f"seed{s}.npz")
            layers.append([(torch.from_numpy(z[f"w{k}"]), torch.from_numpy(z[f"b{k}"])) for k in range(len(z.files) // 2)])
        return cls(seeds, layers)


def masked(logits: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(~legal, ILLEGAL)


@torch.no_grad()
def run(net: Ensemble, x: np.ndarray, legal: np.ndarray, chunk: int = 32768):
    """Returns (moves [n, N], logits [n, N, A], activations [layer][n, N, width])."""
    moves, logits, acts, device = [], [], [], net.w[0].device
    for i in range(0, len(x), chunk):
        out, hid = net(torch.from_numpy(x[i : i + chunk]).to(device), layers=True)
        out = masked(out, torch.from_numpy(legal[i : i + chunk]).to(device))
        moves.append(out.argmax(-1).cpu().numpy())
        logits.append(out.cpu().numpy())
        acts.append([h.cpu().numpy() for h in hid])
    return (
        np.concatenate(moves, 1), np.concatenate(logits, 1),
        [np.concatenate([a[k] for a in acts], 1) for k in range(len(acts[0]))],
    )
