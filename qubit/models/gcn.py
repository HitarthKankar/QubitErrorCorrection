"""Graph convolutional network over the DEM detector graph."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from qubit.features import build_dem_edge_index, build_normalized_adjacency


class DetectorGCN(nn.Module):
    """GCN over the DEM-induced detector graph.

    Node features: embedding of the detector bit value (0/1) plus optional
    (row, col, slice, stab_type) coordinate vector.
    Layer: H' = LayerNorm(GELU(A_hat H W)) + H, with dropout.
    Readout: concatenate sum-pool and max-pool → small MLP head.
    """

    def __init__(
        self,
        n_detectors: int,
        edge_index: np.ndarray,
        d_model: int = 64,
        n_layers: int = 3,
        dropout: float = 0.1,
        coord_features: np.ndarray | None = None,
    ):
        super().__init__()
        A_norm = build_normalized_adjacency(edge_index, n_detectors)
        self.register_buffer("A_norm", A_norm, persistent=False)
        self.val_embed = nn.Embedding(2, d_model)

        if coord_features is not None:
            self.coord_proj = nn.Sequential(
                nn.Linear(coord_features.shape[1], d_model),
                nn.LayerNorm(d_model),
            )
            self.register_buffer(
                "coord_feats", torch.from_numpy(coord_features).float(), persistent=False
            )
        else:
            self.coord_proj = None

        self.layers = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.val_embed(x)
        if self.coord_proj is not None:
            h = h + self.coord_proj(self.coord_feats).unsqueeze(0)
        for W, norm in zip(self.layers, self.norms):
            agg = torch.matmul(self.A_norm, h)
            h = norm(torch.nn.functional.gelu(W(agg))) + h
            h = self.dropout(h)
        pooled = torch.cat([h.sum(dim=1), h.amax(dim=1)], dim=-1)
        return self.head(pooled).squeeze(-1)
