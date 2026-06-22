"""Quantization-aware training (QAT) building blocks.

All weight matrices are held inside nn.Linear modules so a single call to
replace_linear_with_qat() converts every matmul to INT-N fake-quantisation.

Bit-width conventions
---------------------
n_bits=1  → binary:  sign(w) × mean(|w|)
n_bits=2  → ternary: {-1, 0, +1} × scale, threshold at 0.7×mean(|w|)
n_bits≥3  → symmetric signed INT-N: codes [-qmax, +qmax], qmax=2^(n-1)-1
             (e.g. n_bits=4 gives 15 levels, -7..+7; the -8 code is unused)
n_bits≥32 → identity (no quantisation, used for FP32 ablations)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class _FakeQuantSTE(torch.autograd.Function):
    """Straight-through estimator for symmetric per-tensor weight quantisation."""

    @staticmethod
    def forward(ctx, w: torch.Tensor, n_bits: int) -> torch.Tensor:
        if n_bits >= 32 or w.numel() == 0:
            return w
        wmax = w.detach().abs().max()
        if wmax == 0:
            return w
        if n_bits == 1:
            scale = w.detach().abs().mean()
            return torch.sign(w) * scale
        if n_bits == 2:
            thresh = 0.7 * w.detach().abs().mean()
            mask_pos = (w > thresh).float()
            mask_neg = (w < -thresh).float()
            keep = (w.abs() > thresh).float()
            scale = (w.detach().abs() * keep).sum() / max(keep.sum().item(), 1.0)
            return scale * (mask_pos - mask_neg)
        qmax = 2 ** (n_bits - 1) - 1
        scale = wmax / qmax
        return torch.round(w / scale).clamp(-qmax, qmax) * scale

    @staticmethod
    def backward(ctx, grad_out):
        return grad_out, None  # straight-through


def fake_quant_weight(w: torch.Tensor, n_bits: int) -> torch.Tensor:
    return _FakeQuantSTE.apply(w, n_bits)


class QATLinear(nn.Linear):
    """nn.Linear that fake-quantises its weight on every forward pass.

    ``self.n_bits`` is a plain Python int (not a buffer/parameter) so it does
    not appear in the state_dict.  Track it via checkpoint metadata instead.
    """

    def __init__(
        self, in_features: int, out_features: int, bias: bool = True, n_bits: int = 4
    ):
        super().__init__(in_features, out_features, bias=bias)
        self.n_bits = int(n_bits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wq = fake_quant_weight(self.weight, self.n_bits)
        return nn.functional.linear(x, wq, self.bias)


def replace_linear_with_qat(model: nn.Module, n_bits: int) -> int:
    """Replace every nn.Linear in *model* with QATLinear at the given bit-width.

    Returns the number of layers replaced.  Recurses into all child modules.
    """
    n_replaced = 0
    for name, mod in list(model.named_children()):
        if isinstance(mod, nn.Linear) and not isinstance(mod, QATLinear):
            new = QATLinear(
                mod.in_features, mod.out_features,
                bias=mod.bias is not None, n_bits=n_bits,
            )
            new.weight.data.copy_(mod.weight.data)
            if mod.bias is not None:
                new.bias.data.copy_(mod.bias.data)
            new.to(mod.weight.device)
            setattr(model, name, new)
            n_replaced += 1
        else:
            n_replaced += replace_linear_with_qat(mod, n_bits)
    return n_replaced


class QATGRUCell(nn.Module):
    """GRU cell with input/hidden projections as separate nn.Linear modules.

    Identical parameter count to nn.GRUCell; replace_linear_with_qat catches both.
    """

    def __init__(self, input_size: int, hidden_size: int, bias: bool = True):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.x2h = nn.Linear(input_size, 3 * hidden_size, bias=bias)
        self.h2h = nn.Linear(hidden_size, 3 * hidden_size, bias=bias)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        gates_x = self.x2h(x)
        gates_h = self.h2h(h)
        i_r, i_z, i_n = gates_x.chunk(3, dim=-1)
        h_r, h_z, h_n = gates_h.chunk(3, dim=-1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_z + h_z)
        n = torch.tanh(i_n + r * h_n)
        return (1.0 - z) * n + z * h


class QATMultiheadAttention(nn.Module):
    """Multi-head attention with Q, K, V as three separate nn.Linear modules.

    PyTorch's nn.MultiheadAttention stores Q+K+V in a single in_proj_weight
    parameter that bypasses replace_linear_with_qat.  This rewrite puts each
    projection in its own nn.Linear.

    Scope: batch_first=True, boolean key_padding_mask (True=pad), additive or
    boolean attn_mask.  Does NOT support need_weights=True or the (B*h,Lq,Lk)
    attn_mask shape.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        batch_first: bool = True,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5
        self.batch_first = batch_first

        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)
        self.dropout_p = float(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        need_weights: bool = False,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
    ) -> tuple[torch.Tensor, None]:
        if not self.batch_first:
            query, key, value = query.transpose(0, 1), key.transpose(0, 1), value.transpose(0, 1)
        B, Lq, _ = query.shape
        Lk = key.shape[1]

        Q = self.q_proj(query).view(B, Lq, self.n_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(key).view(B, Lk, self.n_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(value).view(B, Lk, self.n_heads, self.head_dim).transpose(1, 2)

        attn = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        if key_padding_mask is not None:
            attn = attn.masked_fill(
                key_padding_mask.unsqueeze(1).unsqueeze(2), float("-inf")
            )
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                attn = attn.masked_fill(attn_mask, float("-inf"))
            else:
                attn = attn + attn_mask
        attn = torch.softmax(attn, dim=-1)
        if self.training and self.dropout_p > 0.0:
            attn = nn.functional.dropout(attn, p=self.dropout_p, training=True)

        out = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, Lq, self.d_model)
        out = self.out_proj(out)
        if not self.batch_first:
            out = out.transpose(0, 1)
        return out, None


class QATTransformerEncoderLayer(nn.Module):
    """Norm-first transformer encoder layer using QATMultiheadAttention.

    Identical parameter count to nn.TransformerEncoderLayer with the same hp.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        batch_first: bool = True,
    ):
        super().__init__()
        self.self_attn = QATMultiheadAttention(
            d_model, n_heads, dropout=dropout, bias=True, batch_first=batch_first
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, dim_feedforward, bias=True)
        self.linear2 = nn.Linear(dim_feedforward, d_model, bias=True)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        src: torch.Tensor,
        src_mask: torch.Tensor | None = None,
        src_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = src
        a = self.norm1(x)
        a, _ = self.self_attn(a, a, a, key_padding_mask=src_key_padding_mask,
                               attn_mask=src_mask)
        x = x + self.dropout(a)
        b = self.norm2(x)
        b = self.linear2(self.dropout(nn.functional.gelu(self.linear1(b))))
        return x + self.dropout(b)
