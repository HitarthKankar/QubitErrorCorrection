"""qubit — multimodal neural decoder for surface codes under hardware drift.

Quick imports for the most common classes:

    from qubit.io import load_folder
    from qubit.models.rsd import RecurrentSyndromeDecoderUnifiedV2
    from qubit.hardware.estimate import run as hardware_estimate
"""

from qubit.io import load_folder, BASELINE_FILES
from qubit.split import deterministic_split
from qubit.features import build_slice_layout, build_detector_features

__all__ = [
    "load_folder",
    "BASELINE_FILES",
    "deterministic_split",
    "build_slice_layout",
    "build_detector_features",
]
