"""Flat detector transformer models (fixed n_detectors at construction time)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class DetectorTransformer(nn.Module):
    """Tokens-per-detector transformer with a learnable CLS token.

    Uses CLS output (not mean-pool) to avoid signal dilution over many tokens.
    Optionally adds per-detector coordinate features.
    """

    def __init__(
        self,
        n_detectors: int,
        d_model: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.1,
        coord_features: np.ndarray | None = None,
    ):
        super().__init__()
        self.val_embed = nn.Embedding(2, d_model)
        self.pos_embed = nn.Embedding(n_detectors, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)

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

        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True, norm_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc, n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        self.register_buffer(
            "positions", torch.arange(n_detectors).unsqueeze(0), persistent=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tok = self.val_embed(x) + self.pos_embed(self.positions)
        if self.coord_proj is not None:
            tok = tok + self.coord_proj(self.coord_feats).unsqueeze(0)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        h = self.encoder(torch.cat([cls, tok], dim=1))
        return self.head(h[:, 0]).squeeze(-1)


class SliceTransformer(nn.Module):
    """One token per time-slice. Sequence length = n_rounds + 1 (much shorter
    than DetectorTransformer for long circuits, suitable for d=5, r=25 on CPU).
    """

    def __init__(
        self,
        slice_layout: np.ndarray,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        n_slices, max_size = slice_layout.shape
        self.n_slices = n_slices
        mask = (slice_layout >= 0).astype(np.float32)
        gather = np.where(slice_layout >= 0, slice_layout, 0).astype(np.int64)
        self.register_buffer("slice_mask", torch.from_numpy(mask), persistent=False)
        self.register_buffer("slice_gather", torch.from_numpy(gather), persistent=False)

        self.input_proj = nn.Linear(max_size, d_model)
        self.pos_embed = nn.Embedding(n_slices, d_model)
        self.size_embed = nn.Embedding(max_size + 1, d_model)

        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True, norm_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc, n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        self.register_buffer(
            "positions", torch.arange(n_slices).unsqueeze(0), persistent=False
        )
        sizes = mask.sum(axis=1).astype(np.int64)
        self.register_buffer(
            "slice_sizes", torch.from_numpy(sizes).unsqueeze(0), persistent=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gathered = x[:, self.slice_gather].float() * self.slice_mask
        h = (
            self.input_proj(gathered)
            + self.pos_embed(self.positions)
            + self.size_embed(self.slice_sizes)
        )
        h = self.encoder(h)
        return self.head(h.mean(dim=1)).squeeze(-1)
