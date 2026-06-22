#!/usr/bin/env python3
"""Single-folder neural decoder training and evaluation.

Trains one model on one experiment folder and reports LER vs. all baselines
on the held-out test split.

Usage examples
--------------
# Train the default recurrent decoder on one d=3 r=5 folder:
python scripts/train_single.py \
    --folder surface_code_bX_d3_r05_center_3_5

# Train a larger detector transformer with coordinate features:
python scripts/train_single.py \
    --folder surface_code_bX_d5_r25_center_5_5 \
    --model-type det --use-coords --d-model 64 --epochs 20

Available model types
---------------------
det   – per-detector CLS transformer   (DetectorTransformer)
slice – per-time-slice transformer      (SliceTransformer)
mlp   – flattened detectors MLP         (DetectorMLP)
gcn   – GCN over DEM detector graph     (DetectorGCN)
rsd   – Recurrent Syndrome Decoder      (RecurrentSyndromeDecoder)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from qubit.io import load_folder, BASELINE_FILES
from qubit.split import deterministic_split
from qubit.features import (
    build_detector_features, build_slice_layout, build_dem_edge_index
)
from qubit.train import ler, evaluate, rerun_pymatching
from qubit.models import (
    DetectorTransformer, SliceTransformer, DetectorMLP, DetectorGCN,
    RecurrentSyndromeDecoder,
)


DEFAULT_DATA_ROOT = Path("data/raw/google_2022_sycamore")


def train(args):
    folder = Path(args.data_root) / args.folder
    run_name = args.run_name or (
        f"{args.model_type}{'_coords' if args.use_coords else ''}"
        f"_d{args.d_model}_e{args.epochs}"
    )
    out_dir = Path(args.out_root) / args.folder / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {folder} …")
    data = load_folder(folder)
    props = data["props"]
    n_shots = int(props["shots"])
    n_dets = int(props["circuit_detectors"])
    print(
        f"  basis={props.get('basis')}  d={props.get('distance')}  "
        f"r={props.get('rounds')}  shots={n_shots}  dets/shot={n_dets}"
    )

    train_idx, val_idx, test_idx = deterministic_split(n_shots, seed=args.split_seed)
    print(f"  split: train={train_idx.size}  val={val_idx.size}  test={test_idx.size}")

    dets_t = torch.from_numpy(data["dets"]).long()
    labels_t = torch.from_numpy(data["labels"]).float()
    device = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    print(f"  device: {device}")

    train_loader = DataLoader(
        TensorDataset(dets_t[train_idx], labels_t[train_idx]),
        batch_size=args.batch_size, shuffle=True, num_workers=0,
    )
    val_loader = DataLoader(
        TensorDataset(dets_t[val_idx], labels_t[val_idx]),
        batch_size=max(args.batch_size, 1024),
    )
    test_loader = DataLoader(
        TensorDataset(dets_t[test_idx], labels_t[test_idx]),
        batch_size=max(args.batch_size, 1024),
    )

    torch.manual_seed(args.seed)
    det_coords = data["det_coords"]
    coord_features = build_detector_features(det_coords) if args.use_coords else None

    if args.model_type == "det":
        model = DetectorTransformer(
            n_dets, d_model=args.d_model, n_layers=args.n_layers,
            n_heads=args.n_heads, dropout=args.dropout,
            coord_features=coord_features,
        ).to(device)
    elif args.model_type == "slice":
        model = SliceTransformer(
            build_slice_layout(det_coords), d_model=args.d_model,
            n_layers=args.n_layers, n_heads=args.n_heads, dropout=args.dropout,
        ).to(device)
    elif args.model_type == "mlp":
        model = DetectorMLP(
            n_dets, hidden_dims=[args.d_model * 4, args.d_model * 2, args.d_model],
            dropout=args.dropout,
        ).to(device)
    elif args.model_type == "gcn":
        edge_index = build_dem_edge_index(
            folder / "circuit_detector_error_model.dem", n_dets
        )
        model = DetectorGCN(
            n_dets, edge_index, d_model=args.d_model, n_layers=args.n_layers,
            dropout=args.dropout, coord_features=coord_features,
        ).to(device)
    elif args.model_type == "rsd":
        slice_layout = build_slice_layout(det_coords)
        model = RecurrentSyndromeDecoder(
            n_dets, slice_layout, coord_features=coord_features,
            d_model=args.d_model, n_layers=args.n_layers,
            n_heads=args.n_heads, dropout=args.dropout,
        ).to(device)
    else:
        raise ValueError(f"unknown model-type: {args.model_type}")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  model: {args.model_type}  params: {n_params:,}")

    optim = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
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
        running_loss = running_n = 0.0
        t0 = time.time()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device).float()
            loss = bce(model(x), y)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            scheduler.step()
            running_loss += loss.item() * y.numel()
            running_n += y.numel()
            step += 1
        train_loss = running_loss / running_n
        val_loss, val_ler_, _ = evaluate(model, val_loader, device)
        improved = val_ler_ < best_val_ler
        if improved:
            best_val_ler = val_ler_
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(
            f"  epoch {epoch:>3d}  train={train_loss:.4f}  val_LER={val_ler_:.5f}"
            f"{'  *' if improved else ''}  ({time.time()-t0:.1f}s)",
            flush=True,
        )
        log.append({"epoch": epoch, "train_loss": train_loss,
                     "val_loss": val_loss, "val_ler": val_ler_})

    if best_state is not None:
        model.load_state_dict(best_state)
    _, test_ler_model, test_preds = evaluate(model, test_loader, device)

    baseline_results = {}
    for name, preds in data["baselines"].items():
        baseline_results[name] = ler(preds[test_idx], data["labels"][test_idx])
    baseline_results["pymatching_rerun"] = ler(
        rerun_pymatching(folder, n_shots, n_dets, data["dets"])[test_idx],
        data["labels"][test_idx],
    )

    mwpm = baseline_results.get("pymatching_rerun", baseline_results.get("pymatching"))
    delta = mwpm - test_ler_model
    verdict = "BEAT" if test_ler_model < mwpm else ("TIE" if abs(delta) < 1e-4 else "LOST TO")

    print(f"\nTest LER  model={test_ler_model:.5f}  MWPM={mwpm:.5f}")
    print(f"VERDICT: model {verdict} PyMatching on {folder.name}")

    report = {
        "folder": folder.name, "properties": props,
        "model": {"type": args.model_type, "d_model": args.d_model,
                   "n_layers": args.n_layers, "n_heads": args.n_heads,
                   "parameters": n_params},
        "test_ler": {"model": test_ler_model, **baseline_results},
        "best_val_ler": best_val_ler, "epoch_log": log,
        "total_seconds": time.time() - t_all,
    }
    with open(out_dir / "report.json", "w") as f:
        json.dump(report, f, indent=2)
    torch.save({"state_dict": best_state, "config": report["model"],
                 "n_detectors": n_dets}, out_dir / "best_model.pt")
    np.save(out_dir / "test_predictions.npy", test_preds)
    print(f"Artifacts saved to: {out_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    ap.add_argument("--folder", required=True)
    ap.add_argument("--out-root", default="artifacts")
    ap.add_argument("--model-type",
                    choices=["det", "slice", "mlp", "gcn", "rsd"], default="rsd")
    ap.add_argument("--use-coords", action="store_true")
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--run-name", type=str, default=None)
    train(ap.parse_args())


if __name__ == "__main__":
    main()
