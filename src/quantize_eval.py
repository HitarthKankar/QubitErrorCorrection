#!/usr/bin/env python3
"""Post-training dynamic INT8 quantization of a trained RSD checkpoint.

Loads a saved RSD checkpoint, evaluates FP32 LER on the test split,
applies `torch.ao.quantization.quantize_dynamic` to all `nn.Linear`
layers (INT8 weights, FP activations on-the-fly), then re-evaluates.

Runs entirely on CPU so it does not compete with GPU training jobs.

Example:
  python src/quantize_eval.py \
      --folder surface_code_bX_d3_r05_center_3_5 \
      --run-name rsd_pretrain_small
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).parent))
from train_unconditioned import (
    load_folder, deterministic_split,
    build_detector_features, build_slice_layout,
    RecurrentSyndromeDecoder, evaluate,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", required=True)
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--data-root", default="data/raw/google_2022_sycamore")
    ap.add_argument("--out-root", default="artifacts")
    ap.add_argument("--checkpoint",
                    help="Filename inside the run dir; default tries "
                         "best_finetune.pt then best_model.pt")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--num-bits", type=int, default=8,
                    help="Quantization bit-width (1=binary, 2=ternary-ish, 4=INT4, 8=INT8)")
    args = ap.parse_args()

    folder = Path(args.data_root) / args.folder
    run_dir = Path(args.out_root) / args.folder / args.run_name

    # locate checkpoint
    if args.checkpoint:
        ckpt_path = run_dir / args.checkpoint
    else:
        ckpt_path = run_dir / "best_finetune.pt"
        if not ckpt_path.exists():
            ckpt_path = run_dir / "best_model.pt"
    if not ckpt_path.exists():
        print(f"ERROR: no checkpoint at {run_dir}", file=sys.stderr)
        return 1

    print(f"Folder    : {folder.name}")
    print(f"Run       : {args.run_name}")
    print(f"Checkpoint: {ckpt_path}")

    # data + split
    data = load_folder(folder)
    n_shots = int(data["props"]["shots"])
    n_dets = int(data["props"]["circuit_detectors"])
    train_idx, val_idx, test_idx = deterministic_split(n_shots, seed=0)
    print(f"  n_shots={n_shots}  n_detectors={n_dets}  test_size={test_idx.size}")

    # load checkpoint - format from pretrain_and_finetune.py is dict with
    # state_dict + config keys at top level; train_unconditioned.py wraps
    # config inside a "config" key.
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "config" in ckpt and "state_dict" in ckpt:
        cfg = ckpt["config"]
        state = ckpt["state_dict"]
    elif "state_dict" in ckpt:
        cfg = {k: v for k, v in ckpt.items() if k != "state_dict"}
        state = ckpt["state_dict"]
    else:
        # raw state dict
        cfg = {}
        state = ckpt

    # required fields with sensible fallbacks
    d_model = cfg.get("d_model", 128)
    n_layers = cfg.get("n_layers", 2)
    n_heads = cfg.get("n_heads", 4)
    dropout = cfg.get("dropout", 0.0)
    use_coords = cfg.get("use_coords", True)
    print(f"  model_cfg: d_model={d_model} n_layers={n_layers} "
          f"n_heads={n_heads} use_coords={use_coords}")

    # build model
    coord_features = (build_detector_features(data["det_coords"])
                      if use_coords else None)
    slice_layout = build_slice_layout(data["det_coords"])
    model = RecurrentSyndromeDecoder(
        n_detectors=n_dets,
        slice_layout=slice_layout,
        coord_features=coord_features,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        dropout=dropout,
    )
    model.load_state_dict(state)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    fp32_kb = n_params * 4 / 1024
    print(f"  parameters: {n_params:,}  ({fp32_kb:.1f} KB FP32)")

    # test loader (CPU)
    cpu = torch.device("cpu")
    dets = torch.from_numpy(data["dets"][test_idx]).long()
    labels = torch.from_numpy(data["labels"][test_idx]).float()
    test_ds = TensorDataset(dets, labels)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    # ------------------- FP32 eval ------------------------------------------
    print("\n=== FP32 EVAL (CPU) ===")
    t0 = time.time()
    fp32_loss, fp32_ler, fp32_preds = evaluate(model, test_loader, cpu)
    fp32_t = time.time() - t0
    print(f"  FP32 test LER = {fp32_ler:.5f}  (loss={fp32_loss:.4f}, {fp32_t:.1f}s)")

    # ------------------- Fake low-bit weight quantization -------------------
    # Per-tensor symmetric quantisation. Weights snapped to N-bit values via
    # absmax-scaling; activations remain FP32. Avoids torch.ao quantize_dynamic
    # incompatibility with TransformerEncoder fast-path while still measuring
    # the LER cost of weight precision.
    nbits = args.num_bits
    if nbits == 1:
        # Binary: weights become +/- mean(|w|) (sign + scale)
        label = "INT1 (BINARY)"
    elif nbits == 2:
        # Ternary: weights in {-1, 0, +1} * scale
        label = "INT2 (TERNARY)"
    else:
        label = f"INT{nbits}"
    print(f"\n=== FAKE {label} WEIGHT QUANT (CPU) ===")
    qmodel = RecurrentSyndromeDecoder(
        n_detectors=n_dets,
        slice_layout=slice_layout,
        coord_features=coord_features,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        dropout=dropout,
    )
    qmodel.load_state_dict(state)
    qmodel.eval()
    n_quantized_tensors = 0
    n_int_params = 0
    n_total_params = 0
    with torch.no_grad():
        for name, mod in qmodel.named_modules():
            if isinstance(mod, nn.Linear):
                w = mod.weight.data
                wmax = w.abs().max()
                if wmax > 0:
                    if nbits == 1:
                        # Binary: sign * mean abs
                        scale = w.abs().mean()
                        qw = torch.sign(w) * scale
                        mod.weight.data = qw
                    elif nbits == 2:
                        # Ternary {-1,0,+1} * scale; threshold at 0.7*mean(|w|)
                        thresh = 0.7 * w.abs().mean()
                        scale = w[w.abs() > thresh].abs().mean() if (w.abs() > thresh).any() else wmax
                        qw = torch.where(w > thresh, scale,
                                         torch.where(w < -thresh, -scale,
                                                     torch.zeros_like(w)))
                        mod.weight.data = qw
                    else:
                        qmax = 2 ** (nbits - 1) - 1     # e.g., 7 for INT4, 127 for INT8
                        qmin = -(2 ** (nbits - 1))      # e.g., -8 for INT4
                        scale = wmax / qmax
                        qw = torch.round(w / scale).clamp(qmin, qmax)
                        mod.weight.data = qw * scale
                    n_quantized_tensors += 1
                    n_int_params += w.numel()
                n_total_params += w.numel()
        for name, mod in qmodel.named_modules():
            if isinstance(mod, nn.Embedding):
                n_total_params += mod.weight.numel()
    bytes_per_quantized = max(nbits / 8.0, 0.125)  # binary still needs >=1 bit storage
    int_kb = (n_int_params * bytes_per_quantized
              + (n_total_params - n_int_params) * 4) / 1024
    print(f"  Quantized {n_quantized_tensors} Linear-weight tensors "
          f"({n_int_params:,} of {n_total_params:,} params)")
    t0 = time.time()
    int8_loss, int8_ler, int8_preds = evaluate(qmodel, test_loader, cpu)
    int8_t = time.time() - t0
    int8_kb = int_kb
    print(f"  {label} test LER = {int8_ler:.5f}  (loss={int8_loss:.4f}, {int8_t:.1f}s)")
    print(f"  Mixed weight memory: {fp32_kb:.1f} KB FP32  ->  ~{int_kb:.1f} KB "
          f"({label} Linear + FP32 Embed)")

    # ------------------- Compare --------------------------------------------
    delta_abs = int8_ler - fp32_ler
    delta_rel = (delta_abs / fp32_ler * 100) if fp32_ler > 0 else 0.0
    n_disagree = int((fp32_preds != int8_preds).sum())
    n_test = len(fp32_preds)

    print("\n=== SUMMARY ===")
    print(f"  FP32 LER : {fp32_ler:.5f}")
    print(f"  INT8 LER : {int8_ler:.5f}")
    print(f"  delta    : {delta_abs:+.5f}  ({delta_rel:+.2f}% relative)")
    print(f"  per-shot prediction disagreement: {n_disagree} / {n_test} "
          f"({n_disagree / n_test * 100:.2f}%)")
    if abs(delta_abs) < 0.001:
        verdict = "LOSSLESS within statistical noise"
    elif delta_abs < 0.005:
        verdict = "MINIMAL LER cost (<0.5 abs %)"
    elif delta_abs < 0.02:
        verdict = "MODEST LER cost"
    else:
        verdict = "NOTICEABLE LER cost - inspect"
    print(f"  verdict  : {verdict}")

    # ------------------- Save -----------------------------------------------
    out = run_dir / f"int{nbits}_quant_results.json"
    with open(out, "w") as f:
        json.dump({
            "folder": folder.name,
            "run_name": args.run_name,
            "checkpoint": ckpt_path.name,
            "parameters": n_params,
            "fp32_weight_kb": fp32_kb,
            "int8_weight_kb_estimate": int8_kb,
            "fp32_test_ler": fp32_ler,
            "int8_test_ler": int8_ler,
            "delta_abs": delta_abs,
            "delta_rel_pct": delta_rel,
            "n_test_shots": n_test,
            "n_disagreement": n_disagree,
            "fp32_eval_seconds": fp32_t,
            "int8_eval_seconds": int8_t,
            "verdict": verdict,
        }, f, indent=2)
    print(f"\nSaved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
