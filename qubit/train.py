"""Shared training utilities: metrics, evaluation loop, PyMatching re-run."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def ler(preds: np.ndarray, labels: np.ndarray) -> float:
    """Logical error rate: fraction of shots where prediction ≠ ground truth."""
    return float(np.mean(preds != labels))


def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[float, float, np.ndarray]:
    """Run model on loader; return (mean_bce_loss, ler, predictions)."""
    model.eval()
    all_logits, all_y = [], []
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
    logits_np = np.concatenate(all_logits)
    y_np = np.concatenate(all_y).astype(np.uint8)
    preds = (logits_np > 0.0).astype(np.uint8)
    return total_loss / total_n, ler(preds, y_np), preds


def rerun_pymatching(
    folder: Path, n_shots: int, n_dets: int, dets: np.ndarray
) -> np.ndarray:
    """Re-decode dets with PyMatching using the folder's DEM; returns (N,) uint8."""
    import stim
    import pymatching

    dem = stim.DetectorErrorModel.from_file(
        str(folder / "circuit_detector_error_model.dem")
    )
    matcher = pymatching.Matching.from_detector_error_model(dem)
    return np.asarray(matcher.decode_batch(dets)[:, 0], dtype=np.uint8)
