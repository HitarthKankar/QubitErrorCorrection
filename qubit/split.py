"""Deterministic 80/10/10 train/val/test split."""

from __future__ import annotations

import numpy as np


def deterministic_split(
    n: int, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (train, val, test) index arrays from an 80/10/10 permutation split.

    The split is stable: the same (n, seed) pair always produces the same
    partition, regardless of which subset is requested first.
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_train = int(0.8 * n)
    n_val = int(0.1 * n)
    train = np.sort(perm[:n_train])
    val = np.sort(perm[n_train : n_train + n_val])
    test = np.sort(perm[n_train + n_val :])
    return train, val, test
