#!/usr/bin/env python3
"""Export a trained QAT-FP32 checkpoint to a packed-INT4 deployment file.

A QAT checkpoint stores FP32 weights that are projected to the INT-N grid
on every forward pass. The .pt file is therefore NOT a deployment
artifact -- the FP32 storage is what makes the optimizer converge during
training, but at inference time we want to ship integer codes plus a
per-tensor FP32 scale.

This script:

    1. Reads a checkpoint produced by pretrain_finetune_multifolder.py.
    2. ASSERTS that the checkpoint was trained at qat_bits == 4. The
       byte accounting and nibble packing below assume INT4
       specifically.
    3. For every QATLinear layer, computes:
         qcodes = round(W / scale).clamp(-qmax, qmax)   (int8 container)
         scale  = max(|W|) / qmax                       (FP32)
       For n_bits=4 this gives codes in [-7, +7] -- 15 effective levels
       in a symmetric signed grid.
    4. Physically packs two INT4 nibbles per byte (two's-complement
       4-bit codes) into a uint8 byte tensor. The deployment bundle
       stores the packed bytes, NOT int8 containers; storage on disk
       therefore matches the printed byte count.
    5. Verifies that running the de-quantized model on a NON-TRIVIAL
       synthetic batch (random gather indices, ones mask, random coord
       features) matches the fake-QAT model. The previous all-zero
       layout was too weak.
    6. Writes a deployment bundle containing per-layer packed bytes,
       per-layer scales, biases, non-quantized parameters, and the
       run manifest.

V1 ARCHITECTURE WARNING
-----------------------
V1 is built on stock PyTorch ``nn.MultiheadAttention``,
``nn.TransformerEncoderLayer``, and ``nn.GRUCell``. These modules
read child Linear weight tensors directly via the functional API
(or via the optimized fast-path in eval mode), bypassing
QATLinear.forward() entirely. As a result, in eval mode V1's
effective fake-QAT coverage is only 2 of its 5 wrapped Linear
layers (coord_proj and head); ``self_attn.out_proj``, ``linear1``,
and ``linear2`` are bypassed. Export verification with V1 will
therefore FAIL with a difference around 0.2 -- this is expected
and reflects a real V1 limitation, not an export bug. V1 is
appropriate as a REFERENCE TEACHER, not as a deployable INT4
model. V3 (custom QATMultiheadAttention + QATGRUCell) is the
deployable architecture; V3 export verification passes at
1e-7 or better.

Usage:
    python src/export_qat_int4.py \\
        --checkpoint artifacts/unified/unified_qat4_long_v3/best_finetune.pt \\
        --output     artifacts/deploy/v3_int4.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from train_unconditioned import (
    QATLinear,
    RecurrentSyndromeDecoderUnified,
    RecurrentSyndromeDecoderUnifiedV2,
    RecurrentSyndromeDecoderUnifiedV3,
    replace_linear_with_qat,
)


# ---- INT4 nibble packing ------------------------------------------

def pack_signed_int4(qcodes: torch.Tensor) -> torch.Tensor:
    """Pack signed-INT4 codes (in [-7, +7]) two-per-byte.

    Two's-complement representation: code -1 -> nibble 0xF, -7 -> 0x9,
    +7 -> 0x7. The low 4 bits of each input byte are kept; the high
    bits are masked out. Even-indexed codes go into the low nibble,
    odd-indexed codes into the high nibble.
    """
    q = qcodes.detach().cpu().to(torch.int8).contiguous().view(-1)
    nibbles = (q.numpy().astype(np.int8) & 0x0F).astype(np.uint8)
    if nibbles.size % 2:
        nibbles = np.concatenate([nibbles, np.zeros(1, dtype=np.uint8)])
    packed = nibbles[0::2] | (nibbles[1::2] << 4)
    return torch.from_numpy(packed.copy())


def unpack_signed_int4(packed: torch.Tensor, n_values: int) -> torch.Tensor:
    """Inverse of pack_signed_int4. Returns int8 codes in [-7, +7]."""
    p = packed.detach().cpu().numpy().astype(np.uint8)
    lo = p & 0x0F
    hi = (p >> 4) & 0x0F
    n = np.empty(2 * p.size, dtype=np.int8)
    n[0::2] = lo
    n[1::2] = hi
    n = n[:n_values]
    n = np.where(n >= 8, n - 16, n).astype(np.int8)
    return torch.from_numpy(n.copy())


def packed_int4_nbytes(num_values: int) -> int:
    """Two INT4 codes per byte, rounded up."""
    return (num_values + 1) // 2


# ---- Model / layer reconstruction --------------------------------

def build_model_from_manifest(meta: dict, device: torch.device) -> nn.Module:
    version = meta.get("model_version", "v1")
    if version == "v3":
        cls = RecurrentSyndromeDecoderUnifiedV3
    elif version == "v2":
        cls = RecurrentSyndromeDecoderUnifiedV2
    else:
        cls = RecurrentSyndromeDecoderUnified
    m = cls(
        d_model=meta["d_model"],
        n_layers=meta["n_layers"],
        n_heads=meta["n_heads"],
        dropout=0.0,
        max_r=meta["max_r"],
        max_slice_size=meta["max_slice_size"],
    ).to(device)
    qb = meta.get("qat_bits")
    if qb is not None and 0 < qb < 32:
        replace_linear_with_qat(m, qb)
    return m


def export_qat_layer(layer: QATLinear) -> dict:
    """Quantize one QATLinear's weight to INT4 codes + per-tensor scale,
    then physically pack the codes into bytes."""
    if layer.n_bits != 4:
        raise ValueError(
            f"export_qat_layer requires n_bits=4; got {layer.n_bits}"
        )
    w = layer.weight.detach().cpu().to(torch.float32)
    qmax = 7  # 2^(4-1) - 1
    wmax = w.abs().max()
    if wmax == 0:
        scale = torch.tensor(1.0, dtype=torch.float32)
    else:
        scale = wmax / qmax
    qcodes = torch.round(w / scale).clamp(-qmax, qmax).to(torch.int8)
    packed_bytes = pack_signed_int4(qcodes)
    bias = (None if layer.bias is None
            else layer.bias.detach().cpu().to(torch.float32))
    return {
        "packed_bytes":  packed_bytes,    # uint8, ceil(numel/2) bytes
        "shape":         tuple(qcodes.shape),
        "n_values":      int(qcodes.numel()),
        "scale":         scale,            # FP32 per-tensor scale
        "bias":          bias,             # FP32, optional
        "n_bits":        layer.n_bits,
        "in_features":   layer.in_features,
        "out_features":  layer.out_features,
    }


def dequantize_layer(entry: dict) -> torch.Tensor:
    """Reconstruct an FP32 weight tensor from packed INT4 + scale."""
    codes = unpack_signed_int4(entry["packed_bytes"], entry["n_values"])
    return codes.to(torch.float32).view(*entry["shape"]) * entry["scale"]


# ---- Verification synthesis --------------------------------------

def _is_v1_stock_pytorch(meta: dict) -> bool:
    """V1 uses stock nn.MultiheadAttention / nn.TransformerEncoderLayer
    / nn.GRUCell, whose internals bypass QATLinear.forward() in eval
    mode. V2 and V3 use the custom QAT* classes."""
    return meta.get("model_version") == "v1"


def make_synthetic_batch(meta: dict, device: torch.device,
                          rng_seed: int = 0) -> tuple:
    """Build a non-trivial batch: random gather indices into a real-sized
    detector tensor, all-ones mask, random coord features. This actually
    exercises the embedding + attention + GRU path, unlike an all-zero
    mask."""
    g = torch.Generator(device="cpu").manual_seed(rng_seed)
    # Real Sycamore d=3 r=5 has ~24 detectors; pick something reasonable
    # but bounded by max_slice_size * max_r.
    n_dets = 40
    B = 8
    n_slices = min(5, meta.get("max_r", 32))
    max_size = min(8, meta.get("max_slice_size", 24))
    # Random non-overlapping detector indices per slice (on CPU, then move)
    sg = torch.zeros((n_slices, max_size), dtype=torch.long)
    for s in range(n_slices):
        sg[s] = torch.randperm(n_dets, generator=g)[:max_size]
    sg = sg.to(device)
    sm = torch.ones((n_slices, max_size), dtype=torch.float32, device=device)
    cf = torch.randn(n_dets, 4, generator=g, dtype=torch.float32).to(device)
    x = torch.randint(0, 2, (B, n_dets), generator=g, dtype=torch.long).to(device)
    return x, sg, sm, cf


# ---- Main ---------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True, type=Path,
                    help="Path to a .pt file from "
                         "pretrain_finetune_multifolder.py")
    ap.add_argument("--output", required=True, type=Path,
                    help="Where to write the packed-INT4 deployment bundle.")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--no-verify", action="store_true",
                    help="Skip the dequantize-and-compare verification.")
    ap.add_argument("--allow-v1", action="store_true",
                    help="Allow exporting a V1 checkpoint despite the "
                         "stock-PyTorch QAT bypass. Verification will "
                         "still fail; output is for reference only.")
    args = ap.parse_args(argv)

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu)
                          else "cpu")
    print(f"Device: {device}")

    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    sd = ck["state_dict"] if "state_dict" in ck else ck
    meta = ck.get("manifest")
    if meta is None:
        ameta = ck.get("args") or {}
        meta = {
            "model_version": ameta.get("model_version", "v1"),
            "d_model":       ameta.get("d_model", 32),
            "n_layers":      ameta.get("n_layers", 1),
            "n_heads":       ameta.get("n_heads", 4),
            "max_r":         ameta.get("max_r", 32),
            "max_slice_size": ameta.get("max_slice_size", 24),
            "qat_bits":      ameta.get("qat_bits", 4),
        }
        print("WARN: checkpoint has no manifest; reconstructed from "
              "legacy args dict.")

    print("Manifest:")
    for k in ("model_version", "d_model", "n_layers", "n_heads",
              "max_r", "max_slice_size", "qat_bits"):
        print(f"  {k:>15s} = {meta.get(k)}")

    # --- ASSERT INT4 (issue 11) -----------------------------------
    if meta.get("qat_bits") != 4:
        raise SystemExit(
            f"export_qat_int4.py only supports qat_bits=4; got "
            f"qat_bits={meta.get('qat_bits')}. Use a generic exporter "
            f"or retrain at INT4."
        )

    # --- V1 stock-PyTorch warning (issue 1) -----------------------
    if _is_v1_stock_pytorch(meta) and not args.allow_v1:
        raise SystemExit(
            "REFUSING to export V1: V1 uses stock nn.MultiheadAttention\n"
            "and nn.TransformerEncoderLayer, whose internals bypass\n"
            "QATLinear.forward() in eval mode. Of V1's 5 wrapped Linear\n"
            "layers, only 2 (coord_proj.0 and head) are actually\n"
            "fake-quantized at inference time; out_proj, linear1, and\n"
            "linear2 are read directly via PyTorch's optimized path.\n"
            "\n"
            "V1 is appropriate as a REFERENCE TEACHER (the fake-QAT\n"
            "training behavior is what produced its weights), but the\n"
            "exported INT4 representation is NOT equivalent to the\n"
            "trained V1 forward pass. Export verification will fail.\n"
            "\n"
            "If you understand this and want a V1 export anyway (e.g.\n"
            "for storage accounting), pass --allow-v1. The deployable\n"
            "INT4 architecture is V3 (custom QATMultiheadAttention +\n"
            "QATGRUCell); V3 export verification passes at 1e-7 or\n"
            "better."
        )
    if _is_v1_stock_pytorch(meta) and args.allow_v1:
        print("WARNING: --allow-v1 is set; this V1 export is for "
              "reference only.\n  Verification WILL FAIL by ~0.2; "
              "this is expected, not an export bug.")

    # --- Build model + load weights -------------------------------
    model = build_model_from_manifest(meta, device)
    model.load_state_dict(sd, strict=True)
    model.eval()

    # --- Walk QAT layers and export -------------------------------
    deploy_layers: dict[str, dict] = {}
    int_weight_total_values = 0
    int4_packed_total_bytes = 0
    scale_total_bytes = 0
    bias_total_bytes = 0
    for name, mod in model.named_modules():
        if isinstance(mod, QATLinear):
            entry = export_qat_layer(mod)
            deploy_layers[name] = entry
            int_weight_total_values += entry["n_values"]
            int4_packed_total_bytes += entry["packed_bytes"].numel()
            scale_total_bytes += 4    # one FP32 scale per tensor
            if entry["bias"] is not None:
                bias_total_bytes += entry["bias"].numel() * 4

    # --- Non-QAT params (FP32) ------------------------------------
    nonqat_state: dict[str, torch.Tensor] = {}
    nonqat_total_bytes = 0
    qat_param_ids = set()
    for name, mod in model.named_modules():
        if isinstance(mod, QATLinear):
            qat_param_ids.add(id(mod.weight))
            if mod.bias is not None:
                qat_param_ids.add(id(mod.bias))
    for name, p in model.named_parameters():
        if id(p) in qat_param_ids:
            continue
        nonqat_state[name] = p.detach().cpu()
        nonqat_total_bytes += p.numel() * 4

    expected_packed = packed_int4_nbytes(int_weight_total_values)
    if int4_packed_total_bytes != expected_packed:
        raise SystemExit(
            f"INTERNAL: packed-byte count mismatch -- "
            f"actual {int4_packed_total_bytes}, "
            f"expected {expected_packed}"
        )
    total_bytes = (int4_packed_total_bytes + scale_total_bytes
                    + bias_total_bytes + nonqat_total_bytes)

    print()
    print("=== Deployment storage breakdown (model PAYLOAD, not file size) ===")
    print(f"  INT4 packed nibbles : {int4_packed_total_bytes:>8d} B  "
          f"({int_weight_total_values} codes @ 4 bits, packed 2/byte)")
    print(f"  FP32 per-tensor scales : {scale_total_bytes:>8d} B  "
          f"({len(deploy_layers)} layers)")
    print(f"  FP32 layer biases      : {bias_total_bytes:>8d} B")
    print(f"  FP32 non-QAT params    : {nonqat_total_bytes:>8d} B  "
          f"(embeddings, LayerNorm, learned tokens)")
    print(f"  ------------------------------------------------------")
    print(f"  PAYLOAD TOTAL          : {total_bytes:>8d} B  "
          f"(~ {total_bytes/1024:.1f} KB)")
    print()
    print("  Note: this is the model PAYLOAD -- the bytes a flat-binary")
    print("  firmware/C-struct deployment would actually ship. The")
    print("  torch.save(.pt) container below is larger because pickle/")
    print("  zip metadata adds overhead; that overhead does not exist")
    print("  in a real deployment runtime.")
    print()

    # --- Verification: real layout, not all-zero mask -------------
    if not args.no_verify:
        print("Verifying fake-QAT vs dequantized output equivalence...")
        print("  (using a non-trivial synthetic layout that exercises")
        print("   detector tokens, attention, and GRU path)")
        x, sg, sm, cf = make_synthetic_batch(meta, device)
        with torch.no_grad():
            fake_out = model(x, sg, sm, cf)

        # Build a 'dequantized' twin
        twin = build_model_from_manifest(meta, device)
        twin.load_state_dict(sd, strict=True)
        for name, mod in twin.named_modules():
            if isinstance(mod, QATLinear):
                e = deploy_layers[name]
                new_w = dequantize_layer(e).to(device)
                with torch.no_grad():
                    mod.weight.copy_(new_w)
                mod.n_bits = 32   # disable fake quant on twin
        twin.eval()
        with torch.no_grad():
            deq_out = twin(x, sg, sm, cf)
        max_abs = (fake_out - deq_out).abs().max().item()
        print(f"  max |fake_QAT - dequantized| = {max_abs:.3e}")
        if max_abs < 1e-5:
            print("  PASS: dequantized model matches fake-QAT model.")
        elif _is_v1_stock_pytorch(meta):
            print(f"  EXPECTED FAIL for V1: stock-PyTorch fast paths bypass\n"
                  f"  QATLinear.forward() in eval mode. The exported INT4\n"
                  f"  representation is NOT what V1 actually computes at\n"
                  f"  inference; this is a known V1 architectural\n"
                  f"  limitation, not an export bug.")
        else:
            print(f"  FAIL: outputs disagree by {max_abs:.3e}; export\n"
                  f"  has a real bug. Investigate.")
            return 1

    # --- Write deployment bundle ----------------------------------
    args.output.parent.mkdir(parents=True, exist_ok=True)
    deploy = {
        "manifest": meta,
        "deploy_layers": deploy_layers,
        "nonqat_state": nonqat_state,
        "byte_breakdown": {
            "int4_packed":  int4_packed_total_bytes,
            "scales_fp32":  scale_total_bytes,
            "biases_fp32":  bias_total_bytes,
            "nonqat_fp32":  nonqat_total_bytes,
            "total":        total_bytes,
        },
        "format_version": 2,   # v2 = physically packed nibbles
    }
    torch.save(deploy, args.output)
    print(f"Wrote deployment bundle: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
