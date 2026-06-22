"""Flattened-detector MLP baseline."""

from __future__ import annotations

import torch
import torch.nn as nn


class DetectorMLP(nn.Module):
    """Flatten all detector bits → MLP → logit.

    Every input bit has a direct gradient path to the output, which avoids
    the signal-dilution problem of mean-pooled transformers over many tokens.
    """

    def __init__(
        self,
        n_detectors: int,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [1024, 512, 256]
        layers: list[nn.Module] = []
        prev = n_detectors
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.float()).squeeze(-1)
