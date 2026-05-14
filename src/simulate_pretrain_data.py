#!/usr/bin/env python3
"""
Generate simulated pre-training shots for one surface-code experiment folder.

Takes the shipped `circuit_noisy.stim` from a folder, repeats it with
variable Pauli-noise strengths (a cheap proxy for "drift"), and
emits:

    pretrain_dets.npy      : uint8 (n_shots, n_detectors)
    pretrain_labels.npy    : uint8 (n_shots,)
    pretrain_meta.json     : metadata (seed, noise levels, shot counts)

The generated detectors have exactly the same shape/order as
`detection_events.b8` for the source folder, so the same model can be
pre-trained on the simulated data and then fine-tuned on the real shots
without any input-pipeline changes.

Usage:
  python src/simulate_pretrain_data.py \
      --folder surface_code_bX_d5_r25_center_5_5 \
      --shots-per-noise 100000 \
      --noise-scales 0.5 0.75 1.0 1.25 1.5 \
      --out artifacts/pretrain/surface_code_bX_d5_r25_center_5_5
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import stim


# ---------------------------- circuit-rescaling helpers ----------------------


def rescale_noise_probabilities(circuit: stim.Circuit, scale: float
                                ) -> stim.Circuit:
    """Return a copy of `circuit` whose noise instruction probabilities
    have been multiplied by `scale` (clamped to [0, 0.5])."""
    NOISE_OPS = {
        "X_ERROR", "Y_ERROR", "Z_ERROR",
        "DEPOLARIZE1", "DEPOLARIZE2",
        "PAULI_CHANNEL_1", "PAULI_CHANNEL_2",
    }
    out = stim.Circuit()
    for inst in circuit.flattened():
        if inst.name in NOISE_OPS:
            args = list(inst.gate_args_copy())
            args = [min(0.5, max(0.0, scale * float(p))) for p in args]
            out.append(inst.name, inst.targets_copy(), args)
        else:
            out.append(inst.name, inst.targets_copy(), inst.gate_args_copy())
    return out


def sample_shots(circuit: stim.Circuit, shots: int
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Sample `shots` detector events + observable flips from `circuit`.

    Returns (dets_u8 of shape (shots, n_detectors), obs_u8 of shape (shots,)).
    """
    sampler = circuit.compile_detector_sampler()
    dets, obs = sampler.sample(shots=shots, separate_observables=True)
    return dets.astype(np.uint8), obs[:, 0].astype(np.uint8)


# ---------------------------- main -------------------------------------------


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root",
                    default="data/raw/google_2022_sycamore")
    ap.add_argument("--folder", required=True,
                    help="Source experiment folder for circuit_noisy.stim")
    ap.add_argument("--shots-per-noise", type=int, default=100_000)
    ap.add_argument("--noise-scales", type=float, nargs="+",
                    default=[0.5, 0.75, 1.0, 1.25, 1.5],
                    help="Multipliers applied to every noise probability.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, required=True,
                    help="Output directory")
    args = ap.parse_args(argv)

    src_folder = Path(args.data_root) / args.folder
    circuit_path = src_folder / "circuit_noisy.stim"
    if not circuit_path.exists():
        print(f"ERROR: missing {circuit_path}", file=sys.stderr)
        return 2

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    base_circuit = stim.Circuit.from_file(str(circuit_path))
    n_detectors = base_circuit.num_detectors
    print(f"Source: {circuit_path}")
    print(f"  n_detectors={n_detectors}  n_observables={base_circuit.num_observables}")
    print(f"  noise scales: {args.noise_scales}")
    print(f"  shots per noise: {args.shots_per_noise}  "
          f"total shots: {args.shots_per_noise * len(args.noise_scales)}")

    all_dets = []
    all_obs = []
    per_scale = []
    stim.set_bit_packed(False) if False else None  # no-op guard
    for i, scale in enumerate(args.noise_scales):
        t0 = time.time()
        circ = rescale_noise_probabilities(base_circuit, scale)
        # seeded sampler - stim uses NumPy RNG internally via compile_detector_sampler
        sampler = circ.compile_detector_sampler(seed=args.seed + i)
        d, o = sampler.sample(shots=args.shots_per_noise, separate_observables=True)
        d = d.astype(np.uint8); o = o[:, 0].astype(np.uint8)
        all_dets.append(d)
        all_obs.append(o)
        flip_rate = float(o.mean())
        per_scale.append({
            "scale": scale, "shots": int(d.shape[0]),
            "flip_rate": flip_rate,
            "elapsed_seconds": time.time() - t0,
        })
        print(f"  scale={scale:<5}  shots={d.shape[0]}  "
              f"flip_rate={flip_rate:.4f}  ({per_scale[-1]['elapsed_seconds']:.1f}s)",
              flush=True)

    dets = np.concatenate(all_dets, axis=0)
    obs = np.concatenate(all_obs, axis=0)

    # Shuffle so fine-tune-after-pretrain doesn't curriculum-learn by noise level.
    rng = np.random.default_rng(args.seed ^ 0xA5A5)
    perm = rng.permutation(dets.shape[0])
    dets = dets[perm]
    obs = obs[perm]

    np.save(out / "pretrain_dets.npy", dets)
    np.save(out / "pretrain_labels.npy", obs)
    meta = {
        "source_folder": args.folder,
        "n_detectors": n_detectors,
        "total_shots": int(dets.shape[0]),
        "noise_scales": args.noise_scales,
        "shots_per_noise": args.shots_per_noise,
        "seed": args.seed,
        "per_scale": per_scale,
    }
    with open(out / "pretrain_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nSaved {dets.shape[0]} shots to {out}")
    print(f"  detectors shape: {dets.shape}  dtype: {dets.dtype}")
    print(f"  label shape:     {obs.shape}")
    print(f"  mean flip rate:  {obs.mean():.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
