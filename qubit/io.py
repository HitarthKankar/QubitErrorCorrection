"""I/O helpers for the Google Sycamore surface-code dataset.

Each experiment folder contains:
  properties.yml          – metadata (shots, detectors, distance, rounds, …)
  detection_events.b8     – bit-packed detector events  (num_shots × n_dets)
  obs_flips_actual.01     – ground-truth logical flips  (num_shots lines of 0/1)
  obs_flips_predicted_by_*.01  – pre-computed baseline predictions
  circuit_ideal.stim      – ideal STIM circuit (used to extract detector coordinates)
  circuit_detector_error_model.dem  – DEM for PyMatching / belief matching
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


BASELINE_FILES = [
    ("pymatching",          "obs_flips_predicted_by_pymatching.01"),
    ("correlated_matching", "obs_flips_predicted_by_correlated_matching.01"),
    ("belief_matching",     "obs_flips_predicted_by_belief_matching.01"),
    ("tensor_network",      "obs_flips_predicted_by_tensor_network_contraction.01"),
]


def parse_properties(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and ":" in line:
                k, _, v = line.partition(":")
                out[k.strip()] = v.strip()
    return out


def read_01(path: Path) -> np.ndarray:
    """Read a file with one '0'/'1' per line → uint8 array."""
    with open(path) as f:
        return np.fromiter(
            (int(line.strip()) for line in f if line.strip()), dtype=np.uint8
        )


def read_b8(path: Path, num_bits: int, num_shots: int) -> np.ndarray:
    """Read a bit-packed b8 file → (num_shots, num_bits) uint8 array."""
    bpp = (num_bits + 7) // 8
    raw = np.fromfile(path, dtype=np.uint8)
    if raw.size != num_shots * bpp:
        raise ValueError(
            f"{path.name}: {raw.size} bytes, expected {num_shots * bpp} "
            f"({num_shots} shots × {bpp} bytes/shot)"
        )
    bits = np.unpackbits(raw.reshape(num_shots, bpp), axis=1, bitorder="little")
    return bits[:, :num_bits].astype(np.uint8)


def load_folder(folder: Path) -> dict:
    """Load one experiment folder into a dict.

    Returns
    -------
    folder      : str  – folder name
    props       : dict – parsed properties.yml
    dets        : (N, D) uint8 – detection events
    labels      : (N,) uint8   – actual logical flips
    baselines   : dict[name → (N,) uint8] – pre-computed baseline predictions
    det_coords  : (D, 3) float32 – (row, col, time) detector coordinates
    circuit     : stim.Circuit
    """
    import stim  # lazy: not needed by model-only code

    props = parse_properties(folder / "properties.yml")
    n_shots = int(props["shots"])
    n_dets = int(props["circuit_detectors"])

    dets = read_b8(folder / "detection_events.b8", n_dets, n_shots)
    labels = read_01(folder / "obs_flips_actual.01")
    if labels.size != n_shots:
        raise ValueError(
            f"{folder / 'obs_flips_actual.01'}: {labels.size} labels, "
            f"expected {n_shots}"
        )

    baselines: dict[str, np.ndarray] = {}
    for name, fname in BASELINE_FILES:
        p = folder / fname
        if p.exists():
            arr = read_01(p)
            if arr.size != n_shots:
                raise ValueError(
                    f"{p}: baseline length {arr.size} ≠ shots {n_shots}"
                )
            baselines[name] = arr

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
