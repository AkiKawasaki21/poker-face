"""What all training loops share: where to run, and which move a private number should pick."""

from __future__ import annotations

import os

import numpy as np
import torch

ALMOST_ONE = 1 - 2**-23  # the graphics chip works with 32-bit numbers, where a bit more than this is 1


def training_device() -> str:
    """The Mac's graphics chip if there is one. PF_DEVICE=cpu overrules it."""
    return os.environ.get("PF_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu")


class RightMoves:
    """`encode.move_from_private` for many networks at once, on the device that trains them.
    On the processor the two agree to the last bit."""

    def __init__(self, odds: np.ndarray, orders: np.ndarray, device):
        """odds and orders: [net, situation, move]."""
        self.dtype = torch.float64 if torch.device(device).type == "cpu" else torch.float32
        edges = np.cumsum(np.take_along_axis(odds, orders, 2), 2)
        edges = (edges / edges[..., -1:]).reshape(-1, odds.shape[2])
        self.edges = torch.from_numpy(edges).to(self.dtype).to(device)
        self.order = torch.from_numpy(orders.reshape(-1, orders.shape[2]).astype(np.int64)).to(device)
        self.start = torch.arange(len(odds), device=device) * odds.shape[1]

    def __call__(self, rows: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """rows and u: [net, ...]. The right move for each."""
        at = rows + self.start.view(-1, *[1] * (rows.dim() - 1))
        u = u.to(self.dtype)
        if self.dtype == torch.float32:
            u = u.clamp(max=ALMOST_ONE)
        slot = (u[..., None] >= self.edges[at]).sum(-1)
        return self.order[at].gather(-1, slot[..., None])[..., 0]
