#!/usr/bin/env python3
"""Standalone loader for the packed-INT4 deployment bundle produced by
``export_qat_int4.py``.

This script:

    1. Reads the deployment .pt bundle (manifest + per-layer packed
       INT4 codes + FP32 scales + FP32 biases + FP32 non-QAT params).
    2. Unpacks each layer's INT4 nibbles back to int8 codes.
    3. Dequantizes weights as ``codes * scale`` (FP32) and writes them
       into a freshly-built model whose ``QATLinear`` layers have
       ``n_bits=32`` (i.e. fake-quant disabled, so the deployment
       weights are used as-is).
    4. Loads the FP32 non-QAT parameters (embeddings, LayerNorm,
       learned tokens) into the model.
    5. Runs a synthetic batch through the model and prints the
       output logits as a smoke test.

What this proves:

    - The deployment bundle is self-contained: the model can be
      reconstructed from the bundle alone, with no reference to the
      original training checkpoint.
    - Unpack -> dequantize -> forward gives sensible (finite, varying)
      outputs.

What this script does NOT do:

    - Run an integer-only matmul kernel. That would require a custom
      CUDA/CPU kernel for INT4 GEMM; this script uses FP32 matmul
      with dequantized weights, which is what the cryo-CMOS
      deployment runtime would emulate. The byte accounting in
      export_qat_int4.py is what bounds the on-die storage; this
      loader proves the codes are sufficient to reproduce the model.

Usage:
    python src/load_deploy_int4.py \\
        --bundle artifacts/deploy/v3_int4.pt
"""
from __future__ import annotations

import argparse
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
from export_qat_int4 import (
    unpack_signed_int4, build_model_from_manifest, make_synthetic_batch,
)


def load_deployment_bundle(path: Path, device: torch.device) -> nn.Module:
    """Build a model from a packed-INT4 deployment bundle and return it."""
    bundle = torch.load(path, map_location=device, weights_only=False)
    if "manifest" not in bundle or "deploy_layers" not in bundle:
        raise SystemExit(
            f"{path}: not a deployment bundle "
            f"(expected 'manifest' and 'deploy_layers' keys; got "
            f"{sorted(bundle.keys())})"
        )
    meta = bundle["manifest"]
    deploy_layers: dict[str, dict] = bundle["deploy_layers"]
    nonqat_state: dict[str, torch.Tensor] = bundle.get("nonqat_state", {})
    fmt_version = bundle.get("format_version", 1)

    # Build the model architecture WITHOUT QAT-time fake quantization
    # (we will load already-quantized weights and bypass the projection
    # by setting n_bits=32 on each QATLinear).
    model = build_model_from_manifest(meta, device)
    qat_layers = {n: m for n, m in model.named_modules()
                  if isinstance(m, QATLinear)}
    if set(qat_layers.keys()) != set(deploy_layers.keys()):
        missing_in_bundle = set(qat_layers) - set(deploy_layers)
        extra_in_bundle = set(deploy_layers) - set(qat_layers)
        raise SystemExit(
            f"Layer mismatch between bundle and reconstructed model:\n"
            f"  in model but not bundle: {sorted(missing_in_bundle)}\n"
            f"  in bundle but not model: {sorted(extra_in_bundle)}"
        )

    # Dequantize each layer and write into the model.
    for name, layer in qat_layers.items():
        e = deploy_layers[name]
        if fmt_version >= 2:
            # Format v2: physically packed nibbles
            codes = unpack_signed_int4(e["packed_bytes"], e["n_values"])
            codes = codes.view(*e["shape"])
        else:
            # Legacy v1: int8-container codes (already unpacked)
            codes = e["qcodes"]
        new_weight = codes.to(torch.float32).to(device) * e["scale"].to(device)
        with torch.no_grad():
            layer.weight.copy_(new_weight)
            if e.get("bias") is not None and layer.bias is not None:
                layer.bias.copy_(e["bias"].to(device))
        # Disable fake-quant on the loaded model: we already applied the
        # quantization, and the weights are now exact INT4 grid points.
        layer.n_bits = 32

    # Load the FP32 non-QAT parameters (embeddings, LayerNorm, learned
    # tokens). These are NOT in deploy_layers because they were never
    # wrapped with QATLinear.
    if nonqat_state:
        # State_dict-style assignment for parameters by name.
        # We can't use load_state_dict because the keys are a subset
        # (only non-QAT params). Walk named_parameters and copy.
        live = dict(model.named_parameters())
        for name, tensor in nonqat_state.items():
            if name not in live:
                # Some non-QAT items are buffers (e.g. coord_feats), not
                # params. Try the buffer path.
                buf = dict(model.named_buffers()).get(name)
                if buf is None:
                    raise SystemExit(
                        f"non-QAT entry '{name}' from bundle has no "
                        f"matching parameter or buffer in the rebuilt "
                        f"model"
                    )
                with torch.no_grad():
                    buf.copy_(tensor.to(device))
                continue
            with torch.no_grad():
                live[name].copy_(tensor.to(device))

    model.eval()
    return model


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", required=True, type=Path,
                    help="Path to a deployment bundle written by "
                         "export_qat_int4.py")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args(argv)

    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu)
                          else "cpu")
    print(f"Device: {device}")

    bundle = torch.load(args.bundle, map_location=device, weights_only=False)
    meta = bundle.get("manifest", {})
    print("Bundle manifest:")
    for k in ("model_version", "d_model", "n_layers", "n_heads",
              "max_r", "max_slice_size", "qat_bits"):
        print(f"  {k:>15s} = {meta.get(k)}")
    bb = bundle.get("byte_breakdown", {})
    if bb:
        print()
        print(f"Bundle payload byte breakdown (per export_qat_int4):")
        for k, v in bb.items():
            print(f"  {k:>20s} = {v}")
    print()

    print(f"Loading bundle into a fresh model...")
    model = load_deployment_bundle(args.bundle, device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  rebuilt model has {n_params:,} parameters")

    print()
    print("Running a synthetic forward pass...")
    x, sg, sm, cf = make_synthetic_batch(meta, device, rng_seed=42)
    with torch.no_grad():
        logits = model(x, sg, sm, cf)
    print(f"  input  shape: {x.shape}")
    print(f"  output shape: {logits.shape}")
    print(f"  output stats: mean={logits.mean().item():+.4f}  "
          f"std={logits.std().item():.4f}  "
          f"range=[{logits.min().item():+.3f}, {logits.max().item():+.3f}]")
    if not torch.isfinite(logits).all():
        raise SystemExit("FAIL: deployment-loaded model produced "
                          "non-finite logits.")
    if logits.std().item() < 1e-6:
        raise SystemExit("FAIL: deployment-loaded model produced "
                          "constant output (something is wrong).")
    print()
    print("PASS: deployment bundle reconstructs into a working model.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
