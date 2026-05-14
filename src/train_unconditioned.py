#!/usr/bin/env python3
"""
Unconditioned neural-decoder baseline: a 2-layer transformer over detector
tokens. Single-folder training and evaluation, to establish that a simple
neural model can match (and ideally beat) PyMatching on Google 2022
Sycamore surface-code data.

Usage:
  python src/train_unconditioned.py --folder surface_code_bX_d3_r05_center_3_5
  python src/train_unconditioned.py --folder surface_code_bX_d5_r25_center_5_5 \
                                        --d-model 64 --epochs 20 --batch-size 256

The script:
  1. Loads detectors (uint8 bit-unpacked) and labels for every shot.
  2. Splits 80/10/10 by a deterministic hash of shot index.
  3. Trains a small transformer encoder on BCE loss (AdamW, cosine decay).
  4. Reports logical error rate (LER) on the held-out test split for:
       - our model
       - PyMatching (re-run, same split)
       - the four shipped baseline decoders (same split)
     so the numbers are directly comparable.
  5. Saves the best-val model, full training log, and a summary report.

Outputs go under artifacts/<folder>/ by default.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# `stim` and `pymatching` are imported lazily inside the functions that
# need them (load_folder, rerun_pymatching). This lets reviewers do
# lightweight model-only verification (load checkpoint, count params,
# inspect QAT wrappers) without installing the QEC simulators.


# ---------------------------- data loading -----------------------------------

def parse_properties(path: Path) -> dict:
    out: dict[str, str] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and ":" in line:
                k, _, v = line.partition(":")
                out[k.strip()] = v.strip()
    return out


def read_01(path: Path) -> np.ndarray:
    with open(path) as f:
        return np.fromiter((int(line.strip()) for line in f if line.strip()),
                           dtype=np.uint8)


def read_b8(path: Path, num_bits: int, num_shots: int) -> np.ndarray:
    bpp = (num_bits + 7) // 8
    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size != num_shots * bpp:
        raise ValueError(
            f"{path.name}: {raw.size} bytes, expected {num_shots * bpp} "
            f"({num_shots} shots * {bpp} bytes/shot)"
        )
    bits = np.unpackbits(raw.reshape(num_shots, bpp), axis=1, bitorder="little")
    return bits[:, :num_bits].astype(np.uint8)


BASELINE_FILES = [
    ("pymatching",          "obs_flips_predicted_by_pymatching.01"),
    ("correlated_matching", "obs_flips_predicted_by_correlated_matching.01"),
    ("belief_matching",     "obs_flips_predicted_by_belief_matching.01"),
    ("tensor_network",      "obs_flips_predicted_by_tensor_network_contraction.01"),
]


def load_folder(folder: Path) -> dict:
    import stim  # lazy: only needed when loading raw Sycamore folders
    props = parse_properties(folder / "properties.yml")
    n_shots = int(props["shots"])
    n_dets = int(props["circuit_detectors"])
    dets = read_b8(folder / "detection_events.b8", n_dets, n_shots)
    labels = read_01(folder / "obs_flips_actual.01")
    if labels.size != n_shots:
        raise ValueError(
            f"{folder/'obs_flips_actual.01'}: {labels.size} labels, "
            f"expected {n_shots}"
        )
    baselines: dict[str, np.ndarray] = {}
    for name, fname in BASELINE_FILES:
        p = folder / fname
        if p.exists():
            arr = read_01(p)
            if arr.size != n_shots:
                raise ValueError(
                    f"{p}: baseline length {arr.size} != shots {n_shots}; "
                    f"baseline file is corrupt or from a different dataset"
                )
            baselines[name] = arr
    # detector coords from circuit (for optional position features)
    circuit = stim.Circuit.from_file(str(folder / "circuit_ideal.stim"))
    coords = circuit.get_detector_coordinates()
    det_coords = np.array([coords[i] for i in range(n_dets)], dtype=np.float32)
    return {
        "folder": folder.name,
        "props": props,
        "dets": dets,
        "labels": labels,
        "baselines": baselines,
        "det_coords": det_coords,
        "circuit": circuit,
    }


# ---------------------------- split ------------------------------------------

def deterministic_split(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """80/10/10 split by a deterministic hash of the shot index."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_train = int(0.8 * n)
    n_val = int(0.1 * n)
    train = np.sort(perm[:n_train])
    val = np.sort(perm[n_train:n_train + n_val])
    test = np.sort(perm[n_train + n_val:])
    return train, val, test


# ---------------------------- feature helpers --------------------------------


def build_detector_features(det_coords: np.ndarray) -> np.ndarray:
    """Return per-detector feature vector (row, col, slice, stab_type).

    Stabilizer type heuristic: in Google 2022 Sycamore layout, X-stabilizers
    have even column, Z-stabilizers have odd column. This is verified for
    both d=3 and d=5 memory experiments.
    """
    n = det_coords.shape[0]
    rows = det_coords[:, 0]
    cols = det_coords[:, 1]
    slices = det_coords[:, 2]
    stab_type = (cols % 2 != 0).astype(np.float32)  # 0 = X, 1 = Z
    feats = np.stack([rows, cols, slices, stab_type], axis=1).astype(np.float32)
    # center each raw dimension for stable training
    feats[:, 0] -= feats[:, 0].mean()
    feats[:, 1] -= feats[:, 1].mean()
    feats[:, 2] -= feats[:, 2].mean()
    return feats


def build_slice_layout(det_coords: np.ndarray) -> np.ndarray:
    """Return (n_slices, max_size) detector-index layout, -1 where padded.

    Robust to non-contiguous, non-zero-based, or non-integer time coords:
    we build a compact ROW = rank(unique_time) mapping rather than using
    the raw time value as a row index. This avoids creating phantom empty
    slices when times look like {1, 2, 3, ...} or {0, 2, 4, ...}; an
    empty slice is not harmless because the model still prepends a CLS
    token and runs a GRU step for every row.
    """
    times = det_coords[:, 2]
    if not np.allclose(times, np.round(times)):
        raise ValueError(
            "build_slice_layout: detector time coordinates must be "
            f"integer-like, got {sorted(set(times.tolist()))[:8]}..."
        )
    unique_times = sorted(set(int(round(t)) for t in times))
    time_to_row = {t: i for i, t in enumerate(unique_times)}

    slices_of: dict[int, list[int]] = {i: [] for i in range(len(unique_times))}
    for det_idx in range(det_coords.shape[0]):
        row = time_to_row[int(round(det_coords[det_idx, 2]))]
        slices_of[row].append(det_idx)

    max_size = max(len(v) for v in slices_of.values())
    layout = np.full((len(unique_times), max_size), -1, dtype=np.int64)
    for row, dets in slices_of.items():
        layout[row, :len(dets)] = dets
    return layout


# ---------------------------- models -----------------------------------------


class DetectorTransformer(nn.Module):
    """Tokens-per-detector transformer with a learnable CLS token.

    Uses the CLS output (not mean-pool) to avoid signal dilution over many
    tokens; optionally adds coordinate features.
    """

    def __init__(self, n_detectors: int, d_model: int = 64,
                 n_layers: int = 2, n_heads: int = 4, dropout: float = 0.1,
                 coord_features: np.ndarray | None = None):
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
            self.register_buffer("coord_feats",
                                 torch.from_numpy(coord_features).float(),
                                 persistent=False)
        else:
            self.coord_proj = None
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True, norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc, n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        self.register_buffer("positions",
                             torch.arange(n_detectors).unsqueeze(0),
                             persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_detectors) int64
        tok = self.val_embed(x) + self.pos_embed(self.positions)
        if self.coord_proj is not None:
            tok = tok + self.coord_proj(self.coord_feats).unsqueeze(0)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        h = torch.cat([cls, tok], dim=1)
        h = self.encoder(h)
        return self.head(h[:, 0]).squeeze(-1)  # use CLS output


class _FakeQuantSTE(torch.autograd.Function):
    """Straight-through estimator for symmetric per-tensor quantization.

    Forward (n_bits >= 3):
        scale = max(|w|) / qmax,        qmax = 2^(n-1) - 1
        w_q   = round(w / scale).clamp(-qmax, qmax) * scale

    For n_bits=4 this gives codes {-7, -6, ..., +6, +7} (15 levels).
    The asymmetric -8 code is left unused so the grid is symmetric
    around zero; this is the standard choice for activations and
    weights at training time.

    Special cases:
        n_bits == 1 -> binary  : sign(w) * mean(|w|)
        n_bits == 2 -> ternary : {-1, 0, +1} * (per-tensor scale),
                                 threshold at 0.7 * mean(|w|)
        n_bits >= 32 -> identity (FP32)

    Backward: gradient flows straight through to the FP32 weight. The
    optimizer continues to update the underlying FP32 storage; the
    INT-N grid is only seen by the forward pass.
    """

    @staticmethod
    def forward(ctx, w: torch.Tensor, n_bits: int) -> torch.Tensor:  # noqa: D401
        if n_bits >= 32 or w.numel() == 0:
            return w
        wmax = w.detach().abs().max()
        if wmax == 0:
            return w
        if n_bits == 1:
            # Binary: weight -> sign * mean(|w|)
            scale = w.detach().abs().mean()
            return torch.sign(w) * scale
        if n_bits == 2:
            # Ternary: {-1, 0, +1} * scale, threshold at 0.7 * mean(|w|)
            thresh = 0.7 * w.detach().abs().mean()
            mask_pos = (w > thresh).float()
            mask_neg = (w < -thresh).float()
            keep = (w.abs() > thresh).float()
            scale = (w.detach().abs() * keep).sum() / max(keep.sum().item(), 1.0)
            return scale * (mask_pos - mask_neg)
        # Symmetric signed grid: codes in [-qmax, +qmax] for n_bits >= 3.
        # The asymmetric `-2^(n-1)` code is intentionally unused so the
        # grid is centred on zero. This matches the documented behaviour
        # (15 levels for INT4: -7..+7).
        qmax = 2 ** (n_bits - 1) - 1
        scale = wmax / qmax
        return torch.round(w / scale).clamp(-qmax, qmax) * scale

    @staticmethod
    def backward(ctx, grad_out):  # noqa: D401
        # straight-through: grad flows back to the underlying FP32 weight
        return grad_out, None


def fake_quant_weight(w: torch.Tensor, n_bits: int) -> torch.Tensor:
    return _FakeQuantSTE.apply(w, n_bits)


class QATLinear(nn.Linear):
    """Linear layer that fake-quantises its weight on every forward pass.

    The underlying ``self.weight`` is stored as FP32 and updated by the
    optimizer normally. On every forward pass the weight is projected
    onto the symmetric signed INT-N grid (codes -qmax..+qmax, where
    qmax = 2^(n-1)-1) before the matmul. For n_bits=4 the grid has 15
    levels (the -8 code is unused by symmetric design).

    This module is a TRAINING-time wrapper, not a deployment artifact.
    A saved ``state_dict`` contains FP32 tensors, not packed INT-N
    codes; the FP32 values are NOT guaranteed to lie exactly on the
    grid between forward passes (Adam updates can move them
    fractionally). To produce a deployment-ready INT-N representation,
    use ``scripts/export_qat_int4.py`` (or equivalent), which:
      - reads the FP32 weight,
      - quantizes once to INT codes + per-tensor FP32 scale,
      - writes a packed-byte file,
      - verifies that the dequantized model matches the fake-QAT model
        on a held-out batch.

    ``self.n_bits`` is a plain Python attribute, NOT a parameter or
    buffer, so it does not appear in the state_dict. Bit width must
    therefore be tracked in checkpoint metadata (see ``make_manifest``
    in pretrain_finetune_multifolder.py) and validated at load time.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 n_bits: int = 4):
        super().__init__(in_features, out_features, bias=bias)
        self.n_bits = int(n_bits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D401
        wq = fake_quant_weight(self.weight, self.n_bits)
        return torch.nn.functional.linear(x, wq, self.bias)


def replace_linear_with_qat(model: nn.Module, n_bits: int) -> int:
    """Replace every nn.Linear (and torch.nn.modules.linear.NonDynamicallyQuantizableLinear,
    used inside MultiheadAttention) with a QATLinear at the given bit-width.
    Returns the number of layers replaced."""
    n_replaced = 0
    for name, mod in list(model.named_children()):
        is_linear = isinstance(mod, nn.Linear) and not isinstance(mod, QATLinear)
        if is_linear:
            new = QATLinear(mod.in_features, mod.out_features,
                            bias=mod.bias is not None, n_bits=n_bits)
            new.weight.data.copy_(mod.weight.data)
            if mod.bias is not None:
                new.bias.data.copy_(mod.bias.data)
            new.to(mod.weight.device)
            setattr(model, name, new)
            n_replaced += 1
        else:
            n_replaced += replace_linear_with_qat(mod, n_bits)
    return n_replaced


class RecurrentSyndromeDecoder(nn.Module):
    """Recurrent Syndrome Decoder: AlphaQubit-style architecture (Bausch et al. 2024).

    Processes detector data round-by-round:
      1. Per-round encoder: small transformer over the round's stabilizer tokens.
      2. Cross-round recurrence: GRU updates a fixed-size hidden state.
      3. Linear head on the final hidden state -> single logit.

    Designed to be a small (sub-million-parameter) clone of the AlphaQubit
    recurrent transformer architecture, suitable for laptop GPU training.
    """

    def __init__(self,
                 n_detectors: int,
                 slice_layout: np.ndarray,        # (n_slices, max_slice_size) int64, -1 = pad
                 coord_features: np.ndarray | None = None,
                 d_model: int = 128,
                 n_layers: int = 2,
                 n_heads: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        n_slices, max_slice_size = slice_layout.shape
        self.n_slices = n_slices
        self.max_slice_size = max_slice_size
        self.d_model = d_model

        # Buffer: gather indices and a 0/1 mask for valid detectors per slice
        mask = (slice_layout >= 0).astype(np.float32)
        gather = np.where(slice_layout >= 0, slice_layout, 0).astype(np.int64)
        self.register_buffer("slice_mask",
                             torch.from_numpy(mask), persistent=False)
        self.register_buffer("slice_gather",
                             torch.from_numpy(gather), persistent=False)

        # Token embeddings
        self.val_embed = nn.Embedding(2, d_model)
        # Position-within-slice embedding (re-used across slices)
        self.pos_in_slice_embed = nn.Embedding(max_slice_size, d_model)
        # Slice-index embedding (which round)
        self.slice_idx_embed = nn.Embedding(n_slices, d_model)
        # CLS token to pool the per-round encoder
        self.round_cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.round_cls, std=0.02)

        # Optional per-detector coordinate features (row, col, slice, stab_type)
        if coord_features is not None:
            self.coord_proj = nn.Sequential(
                nn.Linear(coord_features.shape[1], d_model),
                nn.LayerNorm(d_model),
            )
            self.register_buffer("coord_feats",
                                 torch.from_numpy(coord_features).float(),
                                 persistent=False)
        else:
            self.coord_proj = None

        # Per-round transformer encoder (shared across rounds)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True, norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, n_layers)

        # Cross-round recurrence
        self.gru = nn.GRUCell(input_size=d_model, hidden_size=d_model)
        # Initial hidden state (learnable)
        self.h0 = nn.Parameter(torch.zeros(1, d_model))
        nn.init.normal_(self.h0, std=0.02)

        # Final head
        self.head_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)
        self.dropout = nn.Dropout(dropout)

        # Precompute per-detector coord-feature contributions to add at gather time.
        # We store coord_feats (n_detectors, dim) and project once when used.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_detectors) int64 with values in {0, 1}
        B = x.shape[0]
        device = x.device

        # Per-detector token embeddings (shared across batch)
        # val: (B, n_dets, d)
        val_tok = self.val_embed(x)
        if self.coord_proj is not None:
            val_tok = val_tok + self.coord_proj(self.coord_feats).unsqueeze(0)

        # Initial hidden state replicated across batch
        h = self.h0.expand(B, -1)  # (B, d)

        # Per-slice indices into the detector tensor
        # slice_gather: (n_slices, max_slice_size) int64
        # slice_mask: (n_slices, max_slice_size) float32
        # We'll loop over slices (n_slices is small: 6 for d=3 r=5, 26 for d=5 r=25).
        for s in range(self.n_slices):
            # Gather this slice's detector token vectors.
            # idx: (max_slice_size,) -> tokens (B, max_slice_size, d)
            idx = self.slice_gather[s]
            tokens = val_tok[:, idx, :]
            # Add position-within-slice embedding and slice-index embedding
            pos_ids = torch.arange(self.max_slice_size, device=device)
            tokens = tokens + self.pos_in_slice_embed(pos_ids).unsqueeze(0)
            tokens = tokens + self.slice_idx_embed(
                torch.tensor(s, device=device)).view(1, 1, -1)
            # Mask out padded positions: zero them
            tok_mask = self.slice_mask[s].view(1, -1, 1)
            tokens = tokens * tok_mask

            # Prepend CLS token
            cls = self.round_cls.expand(B, -1, -1)
            seq = torch.cat([cls, tokens], dim=1)  # (B, 1+max, d)

            # Build attention key-padding mask: True at padded positions
            # CLS slot is always valid (False).
            base_pad = (self.slice_mask[s] == 0)  # (max,)
            pad_mask = torch.cat(
                [torch.zeros(1, dtype=torch.bool, device=device), base_pad]
            ).unsqueeze(0).expand(B, -1)  # (B, 1+max)

            # Run per-round encoder
            enc_out = self.encoder(seq, src_key_padding_mask=pad_mask)
            # Round summary = CLS output
            round_summary = enc_out[:, 0, :]  # (B, d)
            # Update recurrent hidden state
            h = self.gru(self.dropout(round_summary), h)

        # Final readout
        return self.head(self.head_norm(h)).squeeze(-1)


class RecurrentSyndromeDecoderUnified(nn.Module):
    """r-agnostic / multi-folder RSD.

    Differences from RecurrentSyndromeDecoder:
      - slice_layout, slice_mask, coord_features are NOT registered as
        buffers. They are passed in at every forward() call.
      - slice_idx_embed has fixed size MAX_R (not per-folder n_slices),
        so the parameter count is independent of the round count.
      - max_slice_size is fixed at construction (worst-case across all
        folders to be trained on).

    Designed for multi-folder mixture training so a single weight set
    decodes any r up to MAX_R-1 rounds.
    """

    MAX_R = 32
    MAX_SLICE_SIZE = 24  # accommodates d<=5; d=3 needs only 8

    def __init__(self, d_model: int = 32, n_layers: int = 1,
                 n_heads: int = 4, dropout: float = 0.1,
                 max_r: int | None = None,
                 max_slice_size: int | None = None,
                 coord_dim: int = 4):
        super().__init__()
        self.max_r = max_r or self.MAX_R
        self.max_slice_size = max_slice_size or self.MAX_SLICE_SIZE
        self.d_model = d_model

        # Token embeddings
        self.val_embed = nn.Embedding(2, d_model)
        self.pos_in_slice_embed = nn.Embedding(self.max_slice_size, d_model)
        self.slice_idx_embed = nn.Embedding(self.max_r, d_model)
        self.round_cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.round_cls, std=0.02)

        # Coordinate projection (always on; coord_feats are per-folder)
        self.coord_proj = nn.Sequential(
            nn.Linear(coord_dim, d_model),
            nn.LayerNorm(d_model),
        )

        # Per-round transformer encoder (shared across rounds and folders)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True, norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, n_layers)

        # Recurrence + head
        self.gru = nn.GRUCell(input_size=d_model, hidden_size=d_model)
        self.h0 = nn.Parameter(torch.zeros(1, d_model))
        nn.init.normal_(self.h0, std=0.02)
        self.head_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self,
                x: torch.Tensor,
                slice_gather: torch.Tensor,
                slice_mask: torch.Tensor,
                coord_feats: torch.Tensor) -> torch.Tensor:
        """
        x:             (B, n_detectors)  int64, values in {0,1}
        slice_gather:  (n_slices, max_slice_size_local)  int64; gather indices
                       into x (padded entries can be any valid index since
                       slice_mask zeros them).
        slice_mask:    (n_slices, max_slice_size_local)  float32; 0 at padded
                       positions, 1 elsewhere.
        coord_feats:   (n_detectors, coord_dim) float32; (row, col, slice, stab_type).
        """
        B = x.shape[0]
        device = x.device
        n_slices, max_size_local = slice_gather.shape
        if n_slices > self.max_r:
            raise ValueError(
                f"n_slices={n_slices} exceeds max_r={self.max_r} "
                f"(slice_idx_embed range)"
            )
        if max_size_local > self.max_slice_size:
            raise ValueError(
                f"max_size_local={max_size_local} exceeds "
                f"max_slice_size={self.max_slice_size} "
                f"(pos_in_slice_embed range)"
            )

        # val + coord embedding
        val_tok = self.val_embed(x)                                # (B, n_dets, d)
        val_tok = val_tok + self.coord_proj(coord_feats).unsqueeze(0)

        h = self.h0.expand(B, -1)
        pos_ids = torch.arange(max_size_local, device=device)

        for s in range(n_slices):
            idx = slice_gather[s]                                  # (max_size_local,)
            tokens = val_tok[:, idx, :]                            # (B, max_size_local, d)
            tokens = tokens + self.pos_in_slice_embed(pos_ids).unsqueeze(0)
            tokens = tokens + self.slice_idx_embed(
                torch.tensor(s, device=device)
            ).view(1, 1, -1)
            tok_mask = slice_mask[s].view(1, -1, 1)
            tokens = tokens * tok_mask

            cls = self.round_cls.expand(B, -1, -1)
            seq = torch.cat([cls, tokens], dim=1)                  # (B, 1+max, d)

            base_pad = (slice_mask[s] == 0)
            pad_mask = torch.cat([
                torch.zeros(1, dtype=torch.bool, device=device),
                base_pad,
            ]).unsqueeze(0).expand(B, -1)

            enc_out = self.encoder(seq, src_key_padding_mask=pad_mask)
            round_summary = enc_out[:, 0, :]
            h = self.gru(self.dropout(round_summary), h)

        return self.head(self.head_norm(h)).squeeze(-1)


# ===================================================================
# V2: QAT-friendly building blocks --- every weight tensor is an
# nn.Linear so replace_linear_with_qat() catches them all.
# ===================================================================

class QATMultiheadAttention(nn.Module):
    """Multi-head attention with Q, K, V as three separate nn.Linear modules.

    PyTorch's nn.MultiheadAttention combines Q+K+V into a single nn.Parameter
    (`in_proj_weight`), so it bypasses replace_linear_with_qat. This rewrite
    uses three nn.Linear modules so all projections become INT4 after QAT.

    Total parameter count is identical to nn.MultiheadAttention: 4*d^2 + 4*d.

    SCOPE: this module implements only the SUBSET of nn.MultiheadAttention
    used by the Recurrent Syndrome Decoder encoder, namely:
        - batch_first=True path
        - additive float `attn_mask` (broadcastable to (B, h, Lq, Lk))
          and boolean `attn_mask` (True = mask out via -inf fill)
        - boolean `key_padding_mask` of shape (B, Lk)
          (True = pad position to be masked)
    Supported `attn_mask` shapes are limited to those that broadcast
    against the internal score tensor shape (B, h, Lq, Lk), e.g.
    (Lq, Lk), (1, Lk), (1, 1, Lq, Lk), or (B, h, Lq, Lk). The
    PyTorch-style 3D shape (B*h, Lq, Lk) is NOT supported -- this
    module does not reshape between batch-times-heads form and
    (B, h, ...) form.
    The following nn.MultiheadAttention features are explicitly NOT
    supported by this module:
        - `need_weights=True`            (always returns None weights)
        - `is_causal=True`               (accepted as a kwarg but never read)
        - float `key_padding_mask`       (additive form)
        - (B*h, Lq, Lk) `attn_mask`      (no batch-head reshape)
    Re-using this module outside the RSD encoder requires extending
    forward() to cover those modes. The RSD path does not use them.
    """
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0,
                 bias: bool = True, batch_first: bool = True):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model={d_model} must be divisible by n_heads={n_heads}"
            )
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5
        self.batch_first = batch_first

        self.q_proj   = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj   = nn.Linear(d_model, d_model, bias=bias)
        self.v_proj   = nn.Linear(d_model, d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)
        self.dropout_p = float(dropout)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                key_padding_mask: torch.Tensor | None = None,
                need_weights: bool = False,
                attn_mask: torch.Tensor | None = None,
                is_causal: bool = False,
                ) -> tuple[torch.Tensor, None]:
        # query/key/value: (B, L, d)  (batch_first=True)
        if not self.batch_first:
            query = query.transpose(0, 1)
            key   = key.transpose(0, 1)
            value = value.transpose(0, 1)
        B, Lq, _ = query.shape
        Lk = key.shape[1]

        Q = self.q_proj(query).view(B, Lq, self.n_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(key  ).view(B, Lk, self.n_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(value).view(B, Lk, self.n_heads, self.head_dim).transpose(1, 2)
        # Q, K, V : (B, h, L, d_h)

        attn = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # (B, h, Lq, Lk)
        if key_padding_mask is not None:
            # key_padding_mask: (B, Lk), True = pad position to be masked
            mask = key_padding_mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, Lk)
            attn = attn.masked_fill(mask, float("-inf"))
        if attn_mask is not None:
            # PyTorch supports two flavours:
            #   (a) bool: True = mask out (set to -inf)
            #   (b) float additive: 0 / -inf added directly to logits
            if attn_mask.dtype == torch.bool:
                attn = attn.masked_fill(attn_mask, float("-inf"))
            else:
                attn = attn + attn_mask
        attn = torch.softmax(attn, dim=-1)
        if self.training and self.dropout_p > 0.0:
            attn = nn.functional.dropout(attn, p=self.dropout_p, training=True)
        out = torch.matmul(attn, V)                  # (B, h, Lq, d_h)
        out = out.transpose(1, 2).contiguous().view(B, Lq, self.d_model)
        out = self.out_proj(out)
        if not self.batch_first:
            out = out.transpose(0, 1)
        return out, None


class QATTransformerEncoderLayer(nn.Module):
    """A single Transformer-encoder layer (norm-first, GELU) using QATMHA so
    every weight is in an nn.Linear.

    Parameter count is identical to nn.TransformerEncoderLayer with the same hp.
    """
    def __init__(self, d_model: int, n_heads: int,
                 dim_feedforward: int, dropout: float = 0.1,
                 batch_first: bool = True):
        super().__init__()
        self.batch_first = batch_first
        self.self_attn = QATMultiheadAttention(d_model, n_heads, dropout=dropout,
                                               bias=True, batch_first=batch_first)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, dim_feedforward, bias=True)
        self.linear2 = nn.Linear(dim_feedforward, d_model, bias=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src: torch.Tensor,
                src_mask: torch.Tensor | None = None,
                src_key_padding_mask: torch.Tensor | None = None,
                ) -> torch.Tensor:
        # norm-first
        x = src
        a = self.norm1(x)
        a, _ = self.self_attn(a, a, a, key_padding_mask=src_key_padding_mask,
                              attn_mask=src_mask)
        x = x + self.dropout(a)
        b = self.norm2(x)
        b = self.linear2(self.dropout(nn.functional.gelu(self.linear1(b))))
        x = x + self.dropout(b)
        return x


class QATGRUCell(nn.Module):
    """GRU cell with input and hidden projections as nn.Linear modules.

    Equivalent to nn.GRUCell but stores weight_ih and weight_hh inside two
    nn.Linear modules so replace_linear_with_qat() catches them.
    Total parameter count is identical.
    """
    def __init__(self, input_size: int, hidden_size: int, bias: bool = True):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.x2h = nn.Linear(input_size,  3 * hidden_size, bias=bias)
        self.h2h = nn.Linear(hidden_size, 3 * hidden_size, bias=bias)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        gates_x = self.x2h(x)            # (B, 3h)
        gates_h = self.h2h(h)            # (B, 3h)
        i_r, i_z, i_n = gates_x.chunk(3, dim=-1)
        h_r, h_z, h_n = gates_h.chunk(3, dim=-1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_z + h_z)
        n = torch.tanh(i_n + r * h_n)
        return (1.0 - z) * n + z * h


class RecurrentSyndromeDecoderUnifiedV2(nn.Module):
    """V2 of the unified RSD: identical architecture and parameter count, but
    every weight tensor is held inside an nn.Linear module so a single call to
    replace_linear_with_qat() converts ALL weight matmuls to INT4.

    Differences vs. V1:
      - nn.MultiheadAttention -> QATMultiheadAttention (3 separate Linears).
      - nn.GRUCell           -> QATGRUCell (2 separate Linears).
    """
    MAX_R = 32
    MAX_SLICE_SIZE = 24

    def __init__(self, d_model: int = 32, n_layers: int = 1,
                 n_heads: int = 4, dropout: float = 0.1,
                 max_r: int | None = None,
                 max_slice_size: int | None = None,
                 coord_dim: int = 4):
        super().__init__()
        self.max_r = max_r or self.MAX_R
        self.max_slice_size = max_slice_size or self.MAX_SLICE_SIZE
        self.d_model = d_model

        # Token embeddings (intentionally kept FP32: <= 4% of params, sensitive)
        self.val_embed = nn.Embedding(2, d_model)
        self.pos_in_slice_embed = nn.Embedding(self.max_slice_size, d_model)
        self.slice_idx_embed = nn.Embedding(self.max_r, d_model)
        self.round_cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.round_cls, std=0.02)

        # Coordinate projection
        self.coord_proj = nn.Sequential(
            nn.Linear(coord_dim, d_model),
            nn.LayerNorm(d_model),
        )

        # QAT-friendly transformer encoder (replaces nn.TransformerEncoder)
        self.encoder_layers = nn.ModuleList([
            QATTransformerEncoderLayer(
                d_model=d_model, n_heads=n_heads,
                dim_feedforward=4 * d_model,
                dropout=dropout, batch_first=True,
            )
            for _ in range(n_layers)
        ])

        # QAT-friendly GRU cell (replaces nn.GRUCell)
        self.gru = QATGRUCell(input_size=d_model, hidden_size=d_model)
        self.h0 = nn.Parameter(torch.zeros(1, d_model))
        nn.init.normal_(self.h0, std=0.02)
        self.head_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self,
                x: torch.Tensor,
                slice_gather: torch.Tensor,
                slice_mask: torch.Tensor,
                coord_feats: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        device = x.device
        n_slices, max_size_local = slice_gather.shape
        if n_slices > self.max_r:
            raise ValueError(
                f"n_slices={n_slices} exceeds max_r={self.max_r}"
            )
        if max_size_local > self.max_slice_size:
            raise ValueError(
                f"max_size_local={max_size_local} exceeds "
                f"max_slice_size={self.max_slice_size}"
            )

        val_tok = self.val_embed(x)
        val_tok = val_tok + self.coord_proj(coord_feats).unsqueeze(0)

        h = self.h0.expand(B, -1)
        pos_ids = torch.arange(max_size_local, device=device)
        for s in range(n_slices):
            idx = slice_gather[s]
            tokens = val_tok[:, idx, :]
            tokens = tokens + self.pos_in_slice_embed(pos_ids).unsqueeze(0)
            tokens = tokens + self.slice_idx_embed(
                torch.tensor(s, device=device)
            ).view(1, 1, -1)
            tok_mask = slice_mask[s].view(1, -1, 1)
            tokens = tokens * tok_mask

            cls = self.round_cls.expand(B, -1, -1)
            seq = torch.cat([cls, tokens], dim=1)

            base_pad = (slice_mask[s] == 0)
            pad_mask = torch.cat([
                torch.zeros(1, dtype=torch.bool, device=device),
                base_pad,
            ]).unsqueeze(0).expand(B, -1)

            x_in = seq
            for layer in self.encoder_layers:
                x_in = layer(x_in, src_key_padding_mask=pad_mask)
            round_summary = x_in[:, 0, :]
            h = self.gru(self.dropout(round_summary), h)

        return self.head(self.head_norm(h)).squeeze(-1)


class RecurrentSyndromeDecoderUnifiedV3(RecurrentSyndromeDecoderUnifiedV2):
    """V3 = V2 with halved widths (d_model=16 default, ff=64).

    Identical QAT-friendly architecture as V2 (10 nn.Linear modules), just
    smaller. Drops parameter count ~3.5x and per-cycle MAC count ~3.8x.

    Defaults are tuned for d=3 surface code (4 X-stabs/cycle):
      d_model=16, n_heads=4 (head_dim=4), ff=64 (=4*d_model), GRU(d=16).
    """
    def __init__(self, d_model: int = 16, n_layers: int = 1,
                 n_heads: int = 4, dropout: float = 0.1,
                 max_r: int | None = None,
                 max_slice_size: int | None = None,
                 coord_dim: int = 4):
        super().__init__(d_model=d_model, n_layers=n_layers, n_heads=n_heads,
                         dropout=dropout, max_r=max_r,
                         max_slice_size=max_slice_size, coord_dim=coord_dim)
        # The QATTransformerEncoderLayer constructed by V2 already uses
        # dim_feedforward = 4*d_model, so passing d_model=16 already gives ff=64.
        # Nothing else to override.


def build_dem_edge_index(dem_path, n_detectors: int) -> np.ndarray:
    """Edge index (2, E) from a Stim DEM file.

    Clique-expands every error mechanism: any two detectors that co-fire
    in some error term are connected. Same graph PyMatching/MWPM operates on.
    """
    import stim as _stim
    dem = _stim.DetectorErrorModel.from_file(str(dem_path))
    edges = set()
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        dets = [t.val for t in inst.targets_copy() if t.is_relative_detector_id()]
        for i in range(len(dets)):
            for j in range(i + 1, len(dets)):
                a, b = sorted([dets[i], dets[j]])
                edges.add((a, b))
    if not edges:
        return np.zeros((2, 0), dtype=np.int64)
    edge_index = np.zeros((2, 2 * len(edges)), dtype=np.int64)
    for k, (a, b) in enumerate(edges):
        edge_index[0, 2 * k]     = a
        edge_index[1, 2 * k]     = b
        edge_index[0, 2 * k + 1] = b
        edge_index[1, 2 * k + 1] = a
    return edge_index


def build_normalized_adjacency(edge_index: np.ndarray, n: int) -> torch.Tensor:
    """A_hat = D^{-1/2} (A + I) D^{-1/2} as a dense (n, n) tensor."""
    A = np.eye(n, dtype=np.float32)
    if edge_index.size > 0:
        A[edge_index[0], edge_index[1]] = 1.0
    deg = A.sum(axis=1)
    d_inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-10))
    A_norm = A * d_inv_sqrt[:, None] * d_inv_sqrt[None, :]
    return torch.from_numpy(A_norm)


class DetectorGCN(nn.Module):
    """Hand-rolled graph convolutional network over the DEM graph.

    Per-detector node features are an embedding of the bit value (and
    optionally the (row, col, slice, stab_type) coordinate vector).
    Each layer: H' = LayerNorm(GELU(A_hat H W)) + H, with dropout.
    Pool by concatenating sum-pool and max-pool, then MLP head.
    """

    def __init__(self, n_detectors: int, edge_index: np.ndarray,
                 d_model: int = 64, n_layers: int = 3, dropout: float = 0.1,
                 coord_features: np.ndarray | None = None):
        super().__init__()
        A_norm = build_normalized_adjacency(edge_index, n_detectors)
        self.register_buffer("A_norm", A_norm, persistent=False)
        self.val_embed = nn.Embedding(2, d_model)
        if coord_features is not None:
            self.coord_proj = nn.Sequential(
                nn.Linear(coord_features.shape[1], d_model),
                nn.LayerNorm(d_model),
            )
            self.register_buffer("coord_feats",
                                 torch.from_numpy(coord_features).float(),
                                 persistent=False)
        else:
            self.coord_proj = None
        self.layers = nn.ModuleList([nn.Linear(d_model, d_model)
                                     for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model)
                                    for _ in range(n_layers)])
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_detectors) int64 of {0,1}
        h = self.val_embed(x)  # (B, n_dets, d_model)
        if self.coord_proj is not None:
            h = h + self.coord_proj(self.coord_feats).unsqueeze(0)
        for W, norm in zip(self.layers, self.norms):
            agg = torch.matmul(self.A_norm, h)  # (B, n_dets, d_model)
            new = W(agg)
            h = norm(torch.nn.functional.gelu(new)) + h
            h = self.dropout(h)
        # Pool: concatenate sum and max
        pooled_sum = h.sum(dim=1)
        pooled_max = h.amax(dim=1)
        pooled = torch.cat([pooled_sum, pooled_max], dim=-1)
        return self.head(pooled).squeeze(-1)


class DetectorMLP(nn.Module):
    """Flatten all detectors -> MLP -> logit. Strong inductive bias: every
    input bit gets a direct gradient path to the output, avoiding the
    signal-dilution problem of mean-pooled transformers over hundreds of
    tokens."""

    def __init__(self, n_detectors: int, hidden_dims: list[int] = None,
                 dropout: float = 0.1):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [1024, 512, 256]
        layers: list[nn.Module] = []
        prev = n_detectors
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.LayerNorm(h),
                       nn.GELU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_detectors) int64 with {0,1}
        return self.net(x.float()).squeeze(-1)


class SliceTransformer(nn.Module):
    """One token per time slice. Slice bit vector projected into d_model.

    Much cheaper than DetectorTransformer for long circuits (seq length = r+1
    instead of n_detectors), suitable for d=5, r=25 on CPU.
    """

    def __init__(self, slice_layout: np.ndarray, d_model: int = 128,
                 n_layers: int = 2, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        n_slices, max_size = slice_layout.shape
        self.n_slices = n_slices
        self.max_size = max_size
        mask = (slice_layout >= 0).astype(np.float32)
        gather = np.where(slice_layout >= 0, slice_layout, 0).astype(np.int64)
        self.register_buffer("slice_mask",
                             torch.from_numpy(mask), persistent=False)
        self.register_buffer("slice_gather",
                             torch.from_numpy(gather), persistent=False)
        # Input: padded bit vector per slice, plus a slice-size indicator.
        self.input_proj = nn.Linear(max_size, d_model)
        self.pos_embed = nn.Embedding(n_slices, d_model)
        self.size_embed = nn.Embedding(max_size + 1, d_model)
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True, norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc, n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        self.register_buffer("positions",
                             torch.arange(n_slices).unsqueeze(0),
                             persistent=False)
        # Pre-compute the per-slice valid-count for the size embedding.
        sizes = mask.sum(axis=1).astype(np.int64)
        self.register_buffer("slice_sizes",
                             torch.from_numpy(sizes).unsqueeze(0),
                             persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_detectors) int64 with values 0/1
        # Gather bits into (B, n_slices, max_size) and mask out padding
        gathered = x[:, self.slice_gather].float() * self.slice_mask
        h = (self.input_proj(gathered)
             + self.pos_embed(self.positions)
             + self.size_embed(self.slice_sizes))
        h = self.encoder(h)
        return self.head(h.mean(dim=1)).squeeze(-1)


# ---------------------------- training ---------------------------------------

def ler(preds: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean(preds != labels))


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device
             ) -> tuple[float, float, np.ndarray]:
    model.eval()
    all_logits = []
    all_y = []
    total_loss = 0.0
    total_n = 0
    bce = nn.BCEWithLogitsLoss(reduction="sum")
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device).float()
            logits = model(x)
            total_loss += bce(logits, y).item()
            total_n += y.numel()
            all_logits.append(logits.cpu().numpy())
            all_y.append(y.cpu().numpy())
    logits = np.concatenate(all_logits)
    y = np.concatenate(all_y).astype(np.uint8)
    preds = (logits > 0.0).astype(np.uint8)
    return total_loss / total_n, ler(preds, y), preds


def rerun_pymatching(folder: Path, n_shots: int, n_dets: int,
                     dets: np.ndarray) -> np.ndarray:
    import stim          # lazy: classical baseline only
    import pymatching    # lazy: classical baseline only
    dem = stim.DetectorErrorModel.from_file(
        str(folder / "circuit_detector_error_model.dem"))
    matcher = pymatching.Matching.from_detector_error_model(dem)
    return np.asarray(matcher.decode_batch(dets)[:, 0], dtype=np.uint8)


def train(args):
    folder = Path(args.data_root) / args.folder
    run_name = args.run_name or (
        f"{args.model_type}{'_coords' if args.use_coords else ''}"
        f"_d{args.d_model}_e{args.epochs}")
    out_dir = Path(args.out_root) / args.folder / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {folder} ...")
    data = load_folder(folder)
    props = data["props"]
    n_shots = int(props["shots"])
    n_dets = int(props["circuit_detectors"])
    print(f"  basis={props.get('basis')}  d={props.get('distance')}  "
          f"r={props.get('rounds')}  shots={n_shots}  detectors/shot={n_dets}")

    # Split
    train_idx, val_idx, test_idx = deterministic_split(n_shots, seed=args.split_seed)
    print(f"  split: train={train_idx.size}  val={val_idx.size}  test={test_idx.size}")

    # Tensors
    dets_t = torch.from_numpy(data["dets"]).long()     # (N, n_dets)
    labels_t = torch.from_numpy(data["labels"]).float()  # (N,)

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu)
                          else "cpu")
    print(f"  device: {device}")

    train_ds = TensorDataset(dets_t[train_idx], labels_t[train_idx])
    val_ds   = TensorDataset(dets_t[val_idx],   labels_t[val_idx])
    test_ds  = TensorDataset(dets_t[test_idx],  labels_t[test_idx])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader   = DataLoader(val_ds,   batch_size=max(args.batch_size, 1024))
    test_loader  = DataLoader(test_ds,  batch_size=max(args.batch_size, 1024))

    # Model
    torch.manual_seed(args.seed)
    det_coords = data["det_coords"]
    coord_features = build_detector_features(det_coords) if args.use_coords else None

    if args.model_type == "det":
        model = DetectorTransformer(
            n_detectors=n_dets,
            d_model=args.d_model, n_layers=args.n_layers,
            n_heads=args.n_heads, dropout=args.dropout,
            coord_features=coord_features,
        ).to(device)
    elif args.model_type == "slice":
        slice_layout = build_slice_layout(det_coords)
        model = SliceTransformer(
            slice_layout=slice_layout,
            d_model=args.d_model, n_layers=args.n_layers,
            n_heads=args.n_heads, dropout=args.dropout,
        ).to(device)
    elif args.model_type == "mlp":
        # d_model argument overloaded: treat as width of each hidden layer
        hidden = [args.d_model * 4, args.d_model * 2, args.d_model]
        model = DetectorMLP(
            n_detectors=n_dets,
            hidden_dims=hidden,
            dropout=args.dropout,
        ).to(device)
    elif args.model_type == "gcn":
        dem_path = folder / "circuit_detector_error_model.dem"
        edge_index = build_dem_edge_index(dem_path, n_dets)
        print(f"  GCN edges: {edge_index.shape[1] // 2} undirected "
              f"({edge_index.shape[1]} directed entries), "
              f"avg degree {edge_index.shape[1] / n_dets:.2f}")
        model = DetectorGCN(
            n_detectors=n_dets,
            edge_index=edge_index,
            d_model=args.d_model, n_layers=args.n_layers,
            dropout=args.dropout,
            coord_features=coord_features,
        ).to(device)
    elif args.model_type == "rsd":
        slice_layout = build_slice_layout(det_coords)
        print(f"  RSD slices: {slice_layout.shape[0]} time slices, "
              f"max_size={slice_layout.shape[1]}, "
              f"per-slice sizes={(slice_layout >= 0).sum(axis=1).tolist()}")
        model = RecurrentSyndromeDecoder(
            n_detectors=n_dets,
            slice_layout=slice_layout,
            coord_features=coord_features,
            d_model=args.d_model, n_layers=args.n_layers,
            n_heads=args.n_heads, dropout=args.dropout,
        ).to(device)
    else:
        raise ValueError(f"unknown model-type: {args.model_type}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  model_type={args.model_type}  use_coords={args.use_coords}")
    print(f"  model parameters: {n_params:,}")

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr,
                              weight_decay=args.weight_decay)
    total_steps = args.epochs * math.ceil(train_idx.size / args.batch_size)
    warmup = max(100, total_steps // 20)
    def lr_schedule(step):
        if step < warmup:
            return step / max(1, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lr_schedule)
    bce = nn.BCEWithLogitsLoss()

    best_val_ler = 1.0
    best_state = None
    log: list[dict] = []
    step = 0
    t_all = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_n = 0
        t_epoch = time.time()
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True).float()
            logits = model(x)
            loss = bce(logits, y)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            scheduler.step()
            running_loss += loss.item() * y.numel()
            running_n += y.numel()
            step += 1
        train_loss = running_loss / running_n
        val_loss, val_ler, _ = evaluate(model, val_loader, device)
        dt = time.time() - t_epoch
        log.append({"epoch": epoch, "train_loss": train_loss,
                    "val_loss": val_loss, "val_ler": val_ler,
                    "seconds": dt})
        improved = val_ler < best_val_ler
        if improved:
            best_val_ler = val_ler
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
        print(f"  epoch {epoch:>3d}  "
              f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
              f"val_LER={val_ler:.5f}"
              f"{'  *' if improved else ''}  ({dt:.1f}s)",
              flush=True)

    # Load best state
    if best_state is not None:
        model.load_state_dict(best_state)
    _, test_ler_model, test_preds = evaluate(model, test_loader, device)
    print(f"\nTest LER (our transformer):        {test_ler_model:.5f}")

    # Comparisons on the SAME test split
    labels_np = data["labels"]
    print(f"\nComparisons on the same test split ({test_idx.size} shots):")
    baseline_results = {}
    for name, preds in data["baselines"].items():
        lers = ler(preds[test_idx], labels_np[test_idx])
        baseline_results[name] = lers
        print(f"  {name:<22s} {lers:.5f}")

    # Re-run PyMatching freshly, so we have a "live" baseline under identical conditions
    t0 = time.time()
    our_pm = rerun_pymatching(folder, n_shots, n_dets, data["dets"])
    baseline_results["pymatching_rerun"] = ler(our_pm[test_idx], labels_np[test_idx])
    print(f"  pymatching_rerun       {baseline_results['pymatching_rerun']:.5f} "
          f"({time.time() - t0:.1f}s)")

    # Save artifacts
    report = {
        "folder": folder.name,
        "properties": props,
        "model": {
            "type": args.model_type, "use_coords": args.use_coords,
            "d_model": args.d_model, "n_layers": args.n_layers,
            "n_heads": args.n_heads, "dropout": args.dropout,
            "parameters": n_params,
        },
        "training": {
            "epochs": args.epochs, "batch_size": args.batch_size,
            "lr": args.lr, "weight_decay": args.weight_decay,
            "seed": args.seed, "split_seed": args.split_seed,
            "total_seconds": time.time() - t_all,
        },
        "splits": {"train": int(train_idx.size),
                   "val": int(val_idx.size), "test": int(test_idx.size)},
        "test_ler": {"model": test_ler_model, **baseline_results},
        "best_val_ler": best_val_ler,
        "epoch_log": log,
    }
    with open(out_dir / "report.json", "w") as f:
        json.dump(report, f, indent=2)
    torch.save({"state_dict": best_state, "config": report["model"],
                "n_detectors": n_dets},
               out_dir / "best_model.pt")
    np.save(out_dir / "test_predictions.npy", test_preds)

    # Headline comparison
    print()
    print("=" * 60)
    mwpm = baseline_results.get("pymatching_rerun",
                                baseline_results.get("pymatching"))
    delta = mwpm - test_ler_model
    rel = delta / mwpm if mwpm > 0 else 0.0
    verdict = "BEAT" if test_ler_model < mwpm else (
        "TIE" if abs(delta) < 1e-4 else "LOST TO")
    print(f"Transformer LER = {test_ler_model:.5f}")
    print(f"PyMatching  LER = {mwpm:.5f}")
    print(f"Delta (PyMatching - Transformer) = {delta:+.5f}  "
          f"({100*rel:+.2f}% relative)")
    print(f"VERDICT: transformer {verdict} PyMatching on {folder.name}")
    print("=" * 60)
    print(f"\nArtifacts saved to: {out_dir}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default="data/raw/google_2022_sycamore")
    ap.add_argument("--folder", required=True,
                    help="Experiment folder name, e.g. surface_code_bX_d3_r05_center_3_5")
    ap.add_argument("--out-root", default="artifacts")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--model-type",
                    choices=["det", "slice", "mlp", "gcn", "rsd"], default="det",
                    help="det=per-detector transformer, slice=per-time-slice "
                         "transformer, mlp=flattened-detectors MLP, "
                         "gcn=graph-conv over DEM-induced detector graph, "
                         "rsd=recurrent syndrome decoder (AlphaQubit-style).")
    ap.add_argument("--use-coords", action="store_true",
                    help="Add detector coordinate + stabilizer-type features "
                         "(det mode only; slice mode uses position/size embeddings).")
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--run-name", type=str, default=None,
                    help="Sub-directory name under artifacts/<folder>/ for this run "
                         "(default: auto from model-type + use-coords).")
    args = ap.parse_args(argv)
    return train(args)


if __name__ == "__main__":
    sys.exit(main())
