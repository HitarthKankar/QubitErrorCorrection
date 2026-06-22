"""Model zoo for the qubit neural decoder.

All models accept detector bits as input and return a single logit per shot.

Flat detector models (fixed n_detectors at construction):
  DetectorTransformer  – CLS-token transformer over all detector tokens
  SliceTransformer     – one token per time-slice (cheaper for long circuits)
  DetectorMLP          – flattened detectors → MLP
  DetectorGCN          – GCN over the DEM-induced detector graph

Recurrent models (variable rounds; single weight set across folders):
  RecurrentSyndromeDecoder          – per-folder slice_layout baked in as buffers
  RecurrentSyndromeDecoderUnified   – layout passed at forward() time (V1)
  RecurrentSyndromeDecoderUnifiedV2 – QAT-friendly (all weights in nn.Linear)
  RecurrentSyndromeDecoderUnifiedV3 – V2 with halved widths (d_model=16)

QAT helpers:
  QATLinear, QATGRUCell, QATMultiheadAttention, QATTransformerEncoderLayer
  replace_linear_with_qat
"""

from qubit.models.qat import (
    QATLinear,
    QATGRUCell,
    QATMultiheadAttention,
    QATTransformerEncoderLayer,
    replace_linear_with_qat,
)
from qubit.models.transformer import DetectorTransformer, SliceTransformer
from qubit.models.gcn import DetectorGCN
from qubit.models.mlp import DetectorMLP
from qubit.models.rsd import (
    RecurrentSyndromeDecoder,
    RecurrentSyndromeDecoderUnified,
    RecurrentSyndromeDecoderUnifiedV2,
    RecurrentSyndromeDecoderUnifiedV3,
)

__all__ = [
    "QATLinear",
    "QATGRUCell",
    "QATMultiheadAttention",
    "QATTransformerEncoderLayer",
    "replace_linear_with_qat",
    "DetectorTransformer",
    "SliceTransformer",
    "DetectorGCN",
    "DetectorMLP",
    "RecurrentSyndromeDecoder",
    "RecurrentSyndromeDecoderUnified",
    "RecurrentSyndromeDecoderUnifiedV2",
    "RecurrentSyndromeDecoderUnifiedV3",
]
