"""Small ReLU networks, trained many seeds at a time with batched matrices."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class Ensemble(nn.Module):
    """`n` separate networks with the same shape. They share data but no weights."""

    def __init__(self, seeds, n_in: int, n_out: int, width: int = 128, depth: int = 3):
        super().__init__()
        sizes = [n_in] + [width] * depth + [n_out]
        ws, bs = [], []
        for a, b in zip(sizes[:-1], sizes[1:]):
            w, v = [], []
            for s in seeds:
                g = torch.Generator().manual_seed(int(s) * 1000 + len(ws))
                bound = (6.0 / a) ** 0.5 if b != n_out else (1.0 / a) ** 0.5
                w.append((torch.rand(a, b, generator=g) * 2 - 1) * bound)
                v.append(torch.zeros(1, b))
            ws.append(nn.Parameter(torch.stack(w)))
            bs.append(nn.Parameter(torch.stack(v)))
        self.w, self.b = nn.ParameterList(ws), nn.ParameterList(bs)

    @property
    def n(self) -> int:
        return self.w[0].shape[0]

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


def masked(logits: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(~legal, -1e9)


@torch.no_grad()
def run(net: Ensemble, x: np.ndarray, legal: np.ndarray, chunk: int = 65536):
    """Returns (moves [n, N], logits [n, N, A], activations [layer][n, N, width])."""
    moves, logits, acts = [], [], []
    for i in range(0, len(x), chunk):
        out, hid = net(torch.from_numpy(x[i : i + chunk]), layers=True)
        out = masked(out, torch.from_numpy(legal[i : i + chunk]))
        moves.append(out.argmax(-1).numpy())
        logits.append(out.numpy())
        acts.append([h.numpy() for h in hid])
    return (
        np.concatenate(moves, 1), np.concatenate(logits, 1),
        [np.concatenate([a[k] for a in acts], 1) for k in range(len(acts[0]))],
    )
