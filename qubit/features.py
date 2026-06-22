"""Detector feature extraction and graph construction."""

from __future__ import annotations

import numpy as np
import torch


def build_detector_features(det_coords: np.ndarray) -> np.ndarray:
    """Return (n_detectors, 4) float32 feature matrix: (row, col, slice, stab_type).

    Stabilizer-type heuristic for Google 2022 Sycamore layout:
      X-stabilizers → even column → stab_type = 0
      Z-stabilizers → odd  column → stab_type = 1
    Verified for both d=3 and d=5 memory experiments.
    Each raw dimension is mean-centred for stable training.
    """
    rows = det_coords[:, 0]
    cols = det_coords[:, 1]
    slices = det_coords[:, 2]
    stab_type = (cols % 2 != 0).astype(np.float32)
    feats = np.stack([rows, cols, slices, stab_type], axis=1).astype(np.float32)
    feats[:, 0] -= feats[:, 0].mean()
    feats[:, 1] -= feats[:, 1].mean()
    feats[:, 2] -= feats[:, 2].mean()
    return feats


def build_slice_layout(det_coords: np.ndarray) -> np.ndarray:
    """Return (n_slices, max_slice_size) int64 gather layout; -1 where padded.

    Uses rank(unique_time) as row index so non-contiguous or non-zero-based
    time coordinates don't create phantom empty slices.
    """
    times = det_coords[:, 2]
    if not np.allclose(times, np.round(times)):
        raise ValueError(
            "detector time coordinates must be integer-like, "
            f"got {sorted(set(times.tolist()))[:8]}…"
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
        layout[row, : len(dets)] = dets
    return layout


def build_dem_edge_index(dem_path, n_detectors: int) -> np.ndarray:
    """(2, 2E) int64 directed edge index from a Stim DEM file.

    Clique-expands every error mechanism: any two detectors that co-fire
    in the same error term are connected (undirected → stored twice).
    This is the same graph that PyMatching / MWPM operates on.
    """
    import stim as _stim

    dem = _stim.DetectorErrorModel.from_file(str(dem_path))
    edges: set[tuple[int, int]] = set()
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
        edge_index[0, 2 * k] = a
        edge_index[1, 2 * k] = b
        edge_index[0, 2 * k + 1] = b
        edge_index[1, 2 * k + 1] = a
    return edge_index


def build_normalized_adjacency(edge_index: np.ndarray, n: int) -> torch.Tensor:
    """Dense (n, n) symmetric normalized adjacency: D^{-1/2}(A+I)D^{-1/2}."""
    A = np.eye(n, dtype=np.float32)
    if edge_index.size > 0:
        A[edge_index[0], edge_index[1]] = 1.0
    deg = A.sum(axis=1)
    d_inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-10))
    A_norm = A * d_inv_sqrt[:, None] * d_inv_sqrt[None, :]
    return torch.from_numpy(A_norm)
