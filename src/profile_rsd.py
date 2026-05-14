#!/usr/bin/env python3
"""
Quick profiler for the Recurrent Syndrome Decoder.

Runs N forward+backward passes on a synthetic batch with the same shape
as a real shot from a chosen folder, with torch.profiler attached.
Prints:
    1. Total wall time per iteration (median).
    2. Top-K ops by self CUDA time and self CPU time.
    3. CUDA vs CPU breakdown.
    4. Whether the per-round Python for-loop or the dense matmul dominates.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import stim
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
from train_unconditioned import (
    RecurrentSyndromeDecoder, build_slice_layout, build_detector_features,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", required=True)
    ap.add_argument("--data-root", default="data/raw/google_2022_sycamore")
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--n-iters", type=int, default=10,
                    help="Number of profiled iterations (after warmup).")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    folder = Path(args.data_root) / args.folder
    circuit = stim.Circuit.from_file(str(folder / "circuit_ideal.stim"))
    n_dets = circuit.num_detectors
    coords = np.array([circuit.get_detector_coordinates()[i]
                       for i in range(n_dets)], dtype=np.float32)
    layout = build_slice_layout(coords)
    feats = build_detector_features(coords)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu
                          else "cpu")
    print(f"Folder: {folder.name}")
    print(f"  n_detectors = {n_dets}")
    print(f"  n_slices    = {layout.shape[0]}, max per slice = {layout.shape[1]}")
    print(f"  device      = {device}")
    print(f"  batch_size  = {args.batch_size}")

    model = RecurrentSyndromeDecoder(
        n_detectors=n_dets,
        slice_layout=layout,
        coord_features=feats,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  parameters  = {n_params:,}")

    optim = torch.optim.AdamW(model.parameters(), lr=1e-3)
    bce = nn.BCEWithLogitsLoss()

    # synthetic batch
    rng = torch.Generator(device=device).manual_seed(0)
    x = torch.randint(0, 2, (args.batch_size, n_dets),
                      device=device, generator=rng, dtype=torch.long)
    y = torch.randint(0, 2, (args.batch_size,),
                      device=device, generator=rng, dtype=torch.float32)

    # warmup
    print(f"\nWarming up ({args.warmup} iters)...", flush=True)
    for _ in range(args.warmup):
        optim.zero_grad(set_to_none=True)
        logits = model(x)
        loss = bce(logits, y)
        loss.backward()
        optim.step()
    if device.type == "cuda":
        torch.cuda.synchronize()

    # naive wall-time timing
    print(f"\nWall-time per iteration (n={args.n_iters})...", flush=True)
    times = []
    for _ in range(args.n_iters):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        optim.zero_grad(set_to_none=True)
        logits = model(x)
        loss = bce(logits, y)
        loss.backward()
        optim.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    times = np.array(times) * 1000
    print(f"  median = {np.median(times):.1f} ms")
    print(f"  mean   = {times.mean():.1f} ms")
    print(f"  min    = {times.min():.1f} ms")
    print(f"  max    = {times.max():.1f} ms")
    if device.type == "cuda":
        # estimate GPU FLOPs via trace
        import torch.profiler as tp
        activities = [tp.ProfilerActivity.CPU, tp.ProfilerActivity.CUDA]
    else:
        import torch.profiler as tp
        activities = [tp.ProfilerActivity.CPU]

    # detailed profiler
    print(f"\nProfiling {args.n_iters} iters with torch.profiler...", flush=True)
    with tp.profile(
        activities=activities, record_shapes=False, with_stack=False,
    ) as prof:
        for _ in range(args.n_iters):
            optim.zero_grad(set_to_none=True)
            logits = model(x)
            loss = bce(logits, y)
            loss.backward()
            optim.step()
        if device.type == "cuda":
            torch.cuda.synchronize()

    print("\n=== TOP 25 OPS BY SELF DEVICE TIME ===")
    sort_key = "self_cuda_time_total" if device.type == "cuda" else "self_cpu_time_total"
    print(prof.key_averages().table(
        sort_by=sort_key,
        row_limit=25,
        max_name_column_width=50,
    ))

    print("\n=== TOP 15 OPS BY CPU TIME (Python overhead) ===")
    print(prof.key_averages().table(
        sort_by="self_cpu_time_total",
        row_limit=15,
        max_name_column_width=50,
    ))

    return 0


if __name__ == "__main__":
    sys.exit(main())
