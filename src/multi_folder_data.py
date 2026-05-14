"""Multi-folder dataset for unified-weights training.

Each folder has its own slice_layout, coord_features, and detector vector
size. To train one model across all of them, we hold per-folder
preprocessed tensors and emit batches that come from a single folder
(so per-batch shapes are uniform). Folders are sampled uniformly
across batches.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator
import json

import numpy as np
import torch

import sys
sys.path.insert(0, str(Path(__file__).parent))
from train_unconditioned import (
    load_folder, deterministic_split,
    build_slice_layout, build_detector_features,
)


class MultiFolderDataset:
    """Collection of (real or simulated) shots from multiple folders.

    Each call to ``sample_batch`` picks one folder uniformly at random
    and returns a batch of shots from that folder, with the per-folder
    layout/coord tensors needed by the unified model.

    For each folder we precompute:
      - dets    : torch.long (N, n_detectors)
      - labels  : torch.float (N,)
      - slice_gather  : torch.long (n_slices, max_size_local)
      - slice_mask    : torch.float (n_slices, max_size_local)
      - coord_feats   : torch.float (n_detectors, 4)
    """

    def __init__(self,
                 folder_paths: list[Path],
                 mode: str,                  # 'real_train' | 'real_val' | 'real_test' | 'sim'
                 data_root: Path,
                 sim_root: Path | None = None,
                 sim_subdir_template: str = "d3_r{rr}_bX_2M",
                 split_seed: int = 0,
                 device: torch.device | str | None = None):
        self.mode = mode
        self.device = torch.device(device) if device is not None else None
        self.folders: list[dict] = []

        for fp in folder_paths:
            name = fp.name
            if mode in ("real_train", "real_val", "real_test"):
                data = load_folder(data_root / name)
                n_shots = int(data["props"]["shots"])
                tr, va, te = deterministic_split(n_shots, seed=split_seed)
                idx = {"real_train": tr, "real_val": va, "real_test": te}[mode]
                dets = data["dets"][idx]
                labels = data["labels"][idx]
                det_coords = data["det_coords"]
            elif mode == "sim":
                # Find r from folder name: e.g., surface_code_bX_d3_r05_center_3_5 -> 05
                rr = name.split("_r")[1].split("_")[0]
                sim_dir = (sim_root or (data_root.parent.parent / "artifacts/pretrain"))
                sim_dir = sim_dir / sim_subdir_template.format(rr=rr)
                if not (sim_dir / "pretrain_dets.npy").exists():
                    raise FileNotFoundError(f"missing sim corpus: {sim_dir}")
                dets = np.load(sim_dir / "pretrain_dets.npy")
                labels = np.load(sim_dir / "pretrain_labels.npy")
                # We still need per-folder layout + coord features
                data = load_folder(data_root / name)
                det_coords = data["det_coords"]

                # ---- Validate sim corpus matches folder geometry ------
                # A misaligned sim corpus would silently corrupt
                # pretraining: val_embed(x) still works, but slice_gather
                # would index detector positions that don't correspond
                # to the simulated data layout.
                if dets.ndim != 2:
                    raise ValueError(
                        f"{sim_dir}/pretrain_dets.npy: must be 2D, got "
                        f"shape {dets.shape}"
                    )
                if labels.ndim != 1:
                    raise ValueError(
                        f"{sim_dir}/pretrain_labels.npy: must be 1D, got "
                        f"shape {labels.shape}"
                    )
                if labels.shape[0] != dets.shape[0]:
                    raise ValueError(
                        f"{sim_dir}: labels rows {labels.shape[0]} != "
                        f"dets rows {dets.shape[0]}"
                    )
                if dets.shape[1] != det_coords.shape[0]:
                    raise ValueError(
                        f"{sim_dir}: sim detector count {dets.shape[1]} "
                        f"!= folder detector count {det_coords.shape[0]}; "
                        f"sim corpus belongs to a different geometry"
                    )
                # Check binary-ness with a small sample to keep cost low
                # (np.isin on 14M values is slow; mod-checking 100k is enough)
                sample = dets[:100_000].ravel() if dets.shape[0] > 100_000 else dets.ravel()
                if not np.isin(sample, [0, 1]).all():
                    raise ValueError(
                        f"{sim_dir}: detector array contains non-binary "
                        f"values; expected only 0/1"
                    )
                if not np.isin(labels[:100_000] if labels.shape[0] > 100_000 else labels,
                                [0, 1]).all():
                    raise ValueError(
                        f"{sim_dir}: labels contain non-binary values"
                    )
            else:
                raise ValueError(f"unknown mode: {mode}")

            slice_layout = build_slice_layout(det_coords)
            coord_features = build_detector_features(det_coords)
            mask = (slice_layout >= 0).astype(np.float32)
            gather = np.where(slice_layout >= 0, slice_layout, 0).astype(np.int64)

            dets_t = torch.from_numpy(dets).long()
            labels_t = torch.from_numpy(labels).float()
            gather_t = torch.from_numpy(gather)
            mask_t = torch.from_numpy(mask)
            coord_t = torch.from_numpy(coord_features).float()
            if self.device is not None:
                dets_t = dets_t.to(self.device)
                labels_t = labels_t.to(self.device)
                gather_t = gather_t.to(self.device)
                mask_t = mask_t.to(self.device)
                coord_t = coord_t.to(self.device)
            self.folders.append({
                "name": name,
                "n_shots": int(dets.shape[0]),
                "dets": dets_t,
                "labels": labels_t,
                "slice_gather": gather_t,
                "slice_mask": mask_t,
                "coord_feats": coord_t,
            })

    @property
    def num_folders(self) -> int:
        return len(self.folders)

    def sample_batch(self,
                     batch_size: int,
                     rng: np.random.Generator,
                     folder_idx: int | None = None,
                     ) -> dict:
        """Return one batch from a single (random or specified) folder."""
        if folder_idx is None:
            folder_idx = int(rng.integers(0, len(self.folders)))
        f = self.folders[folder_idx]
        idx_np = rng.integers(0, f["n_shots"], size=batch_size)
        idx = torch.from_numpy(idx_np)
        if self.device is not None:
            idx = idx.to(self.device, non_blocking=True)
        return {
            "x": f["dets"][idx],
            "y": f["labels"][idx],
            "slice_gather": f["slice_gather"],
            "slice_mask": f["slice_mask"],
            "coord_feats": f["coord_feats"],
            "folder_name": f["name"],
            "folder_idx": folder_idx,
        }

    def iter_round_robin(self,
                         batch_size: int,
                         n_batches: int,
                         rng: np.random.Generator,
                         ) -> Iterator[dict]:
        """Yield ``n_batches`` batches, cycling through folders one batch
        at a time, with shuffled within-folder shot indices."""
        for k in range(n_batches):
            yield self.sample_batch(batch_size, rng,
                                     folder_idx=k % len(self.folders))

    def iter_full_folder(self, folder_idx: int, batch_size: int) -> Iterator[dict]:
        """Yield ALL shots in a folder once, in order, in batches of
        ``batch_size``. Used for evaluation."""
        f = self.folders[folder_idx]
        n = f["n_shots"]
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            yield {
                "x": f["dets"][start:end],
                "y": f["labels"][start:end],
                "slice_gather": f["slice_gather"],
                "slice_mask": f["slice_mask"],
                "coord_feats": f["coord_feats"],
                "folder_name": f["name"],
                "folder_idx": folder_idx,
            }
