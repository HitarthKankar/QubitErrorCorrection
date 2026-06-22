"""Recurrent Syndrome Decoder family (AlphaQubit-style architecture).

Hierarchy
---------
RecurrentSyndromeDecoder  – single-folder; slice_layout baked in as buffers
RSDUnified                – multi-folder; layout passed at forward(); FP32
RSDUnifiedQAT             – QAT-friendly (all weights in nn.Linear); 21k INT4 params
RSDUnifiedQATSmall        – RSDUnifiedQAT with d_model=16 (~5k params)

Architecture (per round)
------------------------
1. Per-detector embedding (val + coord).
2. Gather slice tokens → prepend CLS → transformer encoder (shared across rounds).
3. CLS output → GRU update of cross-round hidden state h.
4. Final h → LayerNorm → Linear → single logit.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from qubit.models.qat import QATGRUCell, QATTransformerEncoderLayer


# ---------------------------------------------------------------------------
# Single-folder RSD (slice_layout baked in as buffers)
# ---------------------------------------------------------------------------

class RecurrentSyndromeDecoder(nn.Module):
    """RSD with fixed slice_layout and optional coordinate features.

    Use this for single-folder experiments where n_detectors and the slice
    layout are known at construction time.
    """

    def __init__(
        self,
        n_detectors: int,
        slice_layout: np.ndarray,
        coord_features: np.ndarray | None = None,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        n_slices, max_slice_size = slice_layout.shape
        self.n_slices = n_slices
        self.max_slice_size = max_slice_size
        self.d_model = d_model

        mask = (slice_layout >= 0).astype(np.float32)
        gather = np.where(slice_layout >= 0, slice_layout, 0).astype(np.int64)
        self.register_buffer("slice_mask", torch.from_numpy(mask), persistent=False)
        self.register_buffer("slice_gather", torch.from_numpy(gather), persistent=False)

        self.val_embed = nn.Embedding(2, d_model)
        self.pos_in_slice_embed = nn.Embedding(max_slice_size, d_model)
        self.slice_idx_embed = nn.Embedding(n_slices, d_model)
        self.round_cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.round_cls, std=0.02)

        if coord_features is not None:
            self.coord_proj = nn.Sequential(
                nn.Linear(coord_features.shape[1], d_model), nn.LayerNorm(d_model)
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
        self.gru = nn.GRUCell(input_size=d_model, hidden_size=d_model)
        self.h0 = nn.Parameter(torch.zeros(1, d_model))
        nn.init.normal_(self.h0, std=0.02)
        self.head_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        device = x.device
        val_tok = self.val_embed(x)
        if self.coord_proj is not None:
            val_tok = val_tok + self.coord_proj(self.coord_feats).unsqueeze(0)
        h = self.h0.expand(B, -1)
        for s in range(self.n_slices):
            idx = self.slice_gather[s]
            tokens = val_tok[:, idx, :]
            pos_ids = torch.arange(self.max_slice_size, device=device)
            tokens = tokens + self.pos_in_slice_embed(pos_ids).unsqueeze(0)
            tokens = tokens + self.slice_idx_embed(
                torch.tensor(s, device=device)
            ).view(1, 1, -1)
            tokens = tokens * self.slice_mask[s].view(1, -1, 1)
            cls = self.round_cls.expand(B, -1, -1)
            seq = torch.cat([cls, tokens], dim=1)
            base_pad = self.slice_mask[s] == 0
            pad_mask = torch.cat(
                [torch.zeros(1, dtype=torch.bool, device=device), base_pad]
            ).unsqueeze(0).expand(B, -1)
            enc_out = self.encoder(seq, src_key_padding_mask=pad_mask)
            h = self.gru(self.dropout(enc_out[:, 0, :]), h)
        return self.head(self.head_norm(h)).squeeze(-1)


# ---------------------------------------------------------------------------
# Multi-folder V1 (layout passed at forward time; uses nn.GRUCell)
# ---------------------------------------------------------------------------

class RSDUnified(nn.Module):
    """Multi-folder RSD, FP32 (uses nn.GRUCell / nn.TransformerEncoder).

    Layout tensors (slice_gather, slice_mask, coord_feats) are passed at
    every forward() call so the same weight set handles all folders.
    slice_idx_embed has a fixed MAX_R size so the parameter count is
    independent of the number of rounds.
    """

    MAX_R = 32
    MAX_SLICE_SIZE = 24

    def __init__(
        self,
        d_model: int = 32,
        n_layers: int = 1,
        n_heads: int = 4,
        dropout: float = 0.1,
        max_r: int | None = None,
        max_slice_size: int | None = None,
        coord_dim: int = 4,
    ):
        super().__init__()
        self.max_r = max_r or self.MAX_R
        self.max_slice_size = max_slice_size or self.MAX_SLICE_SIZE
        self.d_model = d_model

        self.val_embed = nn.Embedding(2, d_model)
        self.pos_in_slice_embed = nn.Embedding(self.max_slice_size, d_model)
        self.slice_idx_embed = nn.Embedding(self.max_r, d_model)
        self.round_cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.round_cls, std=0.02)
        self.coord_proj = nn.Sequential(
            nn.Linear(coord_dim, d_model), nn.LayerNorm(d_model)
        )

        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True, norm_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc, n_layers)
        self.gru = nn.GRUCell(input_size=d_model, hidden_size=d_model)
        self.h0 = nn.Parameter(torch.zeros(1, d_model))
        nn.init.normal_(self.h0, std=0.02)
        self.head_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        slice_gather: torch.Tensor,
        slice_mask: torch.Tensor,
        coord_feats: torch.Tensor,
    ) -> torch.Tensor:
        B = x.shape[0]
        device = x.device
        n_slices, max_size_local = slice_gather.shape
        if n_slices > self.max_r:
            raise ValueError(f"n_slices={n_slices} > max_r={self.max_r}")
        if max_size_local > self.max_slice_size:
            raise ValueError(f"max_size_local={max_size_local} > max_slice_size={self.max_slice_size}")

        val_tok = self.val_embed(x) + self.coord_proj(coord_feats).unsqueeze(0)
        h = self.h0.expand(B, -1)
        pos_ids = torch.arange(max_size_local, device=device)

        for s in range(n_slices):
            idx = slice_gather[s]
            tokens = val_tok[:, idx, :]
            tokens = tokens + self.pos_in_slice_embed(pos_ids).unsqueeze(0)
            tokens = tokens + self.slice_idx_embed(
                torch.tensor(s, device=device)
            ).view(1, 1, -1)
            tokens = tokens * slice_mask[s].view(1, -1, 1)
            cls = self.round_cls.expand(B, -1, -1)
            seq = torch.cat([cls, tokens], dim=1)
            base_pad = slice_mask[s] == 0
            pad_mask = torch.cat(
                [torch.zeros(1, dtype=torch.bool, device=device), base_pad]
            ).unsqueeze(0).expand(B, -1)
            enc_out = self.encoder(seq, src_key_padding_mask=pad_mask)
            h = self.gru(self.dropout(enc_out[:, 0, :]), h)

        return self.head(self.head_norm(h)).squeeze(-1)


# ---------------------------------------------------------------------------
# Multi-folder V2: QAT-friendly (all weights in nn.Linear)
# ---------------------------------------------------------------------------

class RSDUnifiedQAT(nn.Module):
    """Multi-folder RSD, QAT-friendly: every weight is in an nn.Linear.

    replace_linear_with_qat() converts ALL weight matmuls to INT-N in a
    single call — GRU input/hidden projections and all Q/K/V/out attention
    projections are covered because they live in QATGRUCell and
    QATMultiheadAttention (both use nn.Linear internally).

    Default configuration (21k INT4 params):
      d_model=32, n_layers=1, n_heads=4
    BigTeacher configuration (129k FP32 params):
      d_model=64, n_layers=2, n_heads=8
    """

    MAX_R = 32
    MAX_SLICE_SIZE = 24

    def __init__(
        self,
        d_model: int = 32,
        n_layers: int = 1,
        n_heads: int = 4,
        dropout: float = 0.1,
        max_r: int | None = None,
        max_slice_size: int | None = None,
        coord_dim: int = 4,
    ):
        super().__init__()
        self.max_r = max_r or self.MAX_R
        self.max_slice_size = max_slice_size or self.MAX_SLICE_SIZE
        self.d_model = d_model

        self.val_embed = nn.Embedding(2, d_model)
        self.pos_in_slice_embed = nn.Embedding(self.max_slice_size, d_model)
        self.slice_idx_embed = nn.Embedding(self.max_r, d_model)
        self.round_cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.round_cls, std=0.02)
        self.coord_proj = nn.Sequential(
            nn.Linear(coord_dim, d_model), nn.LayerNorm(d_model)
        )

        self.encoder_layers = nn.ModuleList([
            QATTransformerEncoderLayer(
                d_model=d_model, n_heads=n_heads,
                dim_feedforward=4 * d_model, dropout=dropout, batch_first=True,
            )
            for _ in range(n_layers)
        ])
        self.gru = QATGRUCell(input_size=d_model, hidden_size=d_model)
        self.h0 = nn.Parameter(torch.zeros(1, d_model))
        nn.init.normal_(self.h0, std=0.02)
        self.head_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        slice_gather: torch.Tensor,
        slice_mask: torch.Tensor,
        coord_feats: torch.Tensor,
    ) -> torch.Tensor:
        B = x.shape[0]
        device = x.device
        n_slices, max_size_local = slice_gather.shape
        if n_slices > self.max_r:
            raise ValueError(f"n_slices={n_slices} > max_r={self.max_r}")
        if max_size_local > self.max_slice_size:
            raise ValueError(f"max_size_local={max_size_local} > max_slice_size={self.max_slice_size}")

        val_tok = self.val_embed(x) + self.coord_proj(coord_feats).unsqueeze(0)
        h = self.h0.expand(B, -1)
        pos_ids = torch.arange(max_size_local, device=device)

        for s in range(n_slices):
            idx = slice_gather[s]
            tokens = val_tok[:, idx, :]
            tokens = tokens + self.pos_in_slice_embed(pos_ids).unsqueeze(0)
            tokens = tokens + self.slice_idx_embed(
                torch.tensor(s, device=device)
            ).view(1, 1, -1)
            tokens = tokens * slice_mask[s].view(1, -1, 1)
            cls = self.round_cls.expand(B, -1, -1)
            seq = torch.cat([cls, tokens], dim=1)
            base_pad = slice_mask[s] == 0
            pad_mask = torch.cat(
                [torch.zeros(1, dtype=torch.bool, device=device), base_pad]
            ).unsqueeze(0).expand(B, -1)
            x_in = seq
            for layer in self.encoder_layers:
                x_in = layer(x_in, src_key_padding_mask=pad_mask)
            h = self.gru(self.dropout(x_in[:, 0, :]), h)

        return self.head(self.head_norm(h)).squeeze(-1)


# ---------------------------------------------------------------------------
# Multi-folder V3: V2 with halved widths (d_model=16 default)
# ---------------------------------------------------------------------------

class RSDUnifiedQATSmall(RSDUnifiedQAT):
    """RSDUnifiedQAT with halved widths: d_model=16, ff=64 (≈3.5× fewer params).

    Defaults are tuned for d=3 surface code (4 X-stabilisers per cycle).
    """

    def __init__(
        self,
        d_model: int = 16,
        n_layers: int = 1,
        n_heads: int = 4,
        dropout: float = 0.1,
        max_r: int | None = None,
        max_slice_size: int | None = None,
        coord_dim: int = 4,
    ):
        super().__init__(
            d_model=d_model, n_layers=n_layers, n_heads=n_heads,
            dropout=dropout, max_r=max_r,
            max_slice_size=max_slice_size, coord_dim=coord_dim,
        )


# ---------------------------------------------------------------------------
# Backward-compatible aliases (old V-number names still work)
# ---------------------------------------------------------------------------
RecurrentSyndromeDecoderUnified = RSDUnified
RecurrentSyndromeDecoderUnifiedV2 = RSDUnifiedQAT
RecurrentSyndromeDecoderUnifiedV3 = RSDUnifiedQATSmall
