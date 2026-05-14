# BigTeacher Distillation Experiment

A two-step training pipeline that

1. trains a **larger FP32 teacher (~129k params, 6× V2)** to high accuracy on
   real Sycamore d=3 data, then
2. **distills that teacher's soft labels into a V2-shaped INT4 student**
   (21k params, the cryogenic-deployable architecture)

The goal is to push V2's mean test LER from **0.2696** down to **~0.260-0.265**
by giving the small INT4 student access to a smarter teacher's logits than V1.

---

## Why this experiment exists

V2 (21k params, INT4) currently has mean test LER **0.2696** on real Sycamore
d=3 — it beats MWPM (0.2828) by 1.29 pp on the 7-folder mean and on 5/7
individual folders.

The **information-theoretic ceiling** for this dataset is the bundled
tensor-network oracle at LER **0.2485** — that's what a perfect Bayes
decoder would achieve.

So there's ~2 pp of headroom between V2 and the ceiling. We can attempt to
close some of that by:

1. Training a substantially bigger model (BigTeacher) to push closer to the
   ceiling — projected to land at ~0.249-0.255 on FP32
2. Then distilling BigTeacher's soft labels into a V2-shaped INT4 student so
   the small INT4 model inherits richer probability information than what
   V1 (its previous teacher candidate) could offer

V1 itself is only 21k params — same size as V2. There's not much room for V1
to encode patterns V2 doesn't already learn from hard targets. A 6× larger
teacher gives the distillation step real signal.

---

## Folder Structure

```
.
├── README.md                              ← this file
├── requirements.txt
├── src/                                   ← Python source code
│   ├── train_unconditioned.py             (model definitions)
│   ├── pretrain_finetune_multifolder.py   (training entry point)
│   ├── multi_folder_data.py               (dataset loader)
│   ├── reproduce_baselines.py             (baseline comparison)
│   ├── export_qat_int4.py                 (INT4 deployment export)
│   ├── load_deploy_int4.py                (INT4 inference)
│   ├── simulate_pretrain_data.py          (synthetic data generation)
│   ├── profile_rsd.py
│   ├── quantize_eval.py
│   ├── aggregate_quant_results.py
│   └── v2_hardware_estimate.py
├── data/                                  ← Sycamore dataset (populate via symlink or copy)
│   └── raw/google_2022_sycamore/
│       ├── surface_code_bX_d3_r01_center_3_5/
│       ├── surface_code_bX_d3_r05_center_3_5/
│       ├── surface_code_bX_d3_r09_center_3_5/
│       ├── surface_code_bX_d3_r13_center_3_5/
│       ├── surface_code_bX_d3_r17_center_3_5/
│       ├── surface_code_bX_d3_r21_center_3_5/
│       └── surface_code_bX_d3_r25_center_3_5/
├── artifacts/                             ← training outputs
│   └── unified/
│       ├── big_teacher/                   (Step 1: BigTeacher checkpoints)
│       └── v2_bigdistill/                 (Step 2: Distilled student checkpoints)
└── reference/                             (reference models, optional)
    └── v1_teacher/best_finetune.pt
```

---

## Data Setup

The Sycamore dataset must be placed at `data/raw/google_2022_sycamore/`. You can either symlink from a shared location or copy locally.

### If you have access to a shared data location:

```bash
# Replace <DATA_PATH> with your actual data path
ln -s <DATA_PATH>/google_2022_sycamore data/raw/google_2022_sycamore
```

### Or copy data locally:

```bash
# Replace <DATA_PATH> with your actual data path
cp -r <DATA_PATH>/google_2022_sycamore data/raw/
```

### Verify the setup:

```bash
ls data/raw/google_2022_sycamore/ | wc -l
# Should print 7 (seven code distance 3 folders with varying rounds)

ls data/raw/google_2022_sycamore/surface_code_bX_d3_r05_center_3_5/ | head -5
# Should show detector error models, circuits, and measurement files
```

---

## How to Run

### Setup

```bash
pip install -r requirements.txt

# Set up data (see Data Setup section above)
ln -s <DATA_PATH>/google_2022_sycamore data/raw/google_2022_sycamore
```

### Step 1: Train BigTeacher (FP32, ~129k params)

```bash
python src/pretrain_finetune_multifolder.py \
  --folders surface_code_bX_d3_r01_center_3_5 surface_code_bX_d3_r05_center_3_5 \
            surface_code_bX_d3_r09_center_3_5 surface_code_bX_d3_r13_center_3_5 \
            surface_code_bX_d3_r17_center_3_5 surface_code_bX_d3_r21_center_3_5 \
            surface_code_bX_d3_r25_center_3_5 \
  --d-model 64 --n-layers 2 --n-heads 8 \
  --qat-bits 0 \
  --pretrain-batch-size 384 --finetune-batch-size 192 \
  --pretrain-lr 1e-3 --finetune-lr 2e-4 \
  --run-name big_teacher
```

**Expected:** mean test LER ≈ 0.249–0.255 (FP32, no quantization)  
**Runtime:** ~14–16 hours on RTX 4050  
**Output:** `artifacts/unified/big_teacher/best_finetune.pt`

### Step 2: Distill BigTeacher → V2 INT4 (21k params)

Run only after Step 1 completes successfully.

```bash
python src/pretrain_finetune_multifolder.py \
  --folders surface_code_bX_d3_r01_center_3_5 surface_code_bX_d3_r05_center_3_5 \
            surface_code_bX_d3_r09_center_3_5 surface_code_bX_d3_r13_center_3_5 \
            surface_code_bX_d3_r17_center_3_5 surface_code_bX_d3_r21_center_3_5 \
            surface_code_bX_d3_r25_center_3_5 \
  --d-model 32 --n-layers 1 --n-heads 4 \
  --qat-bits 4 \
  --teacher-path artifacts/unified/big_teacher/best_finetune.pt \
  --distill-alpha 0.4 --distill-beta 0.6 --distill-temp 3.0 \
  --pretrain-batch-size 256 --finetune-batch-size 256 \
  --pretrain-lr 1e-3 --finetune-lr 2e-4 \
  --run-name v2_bigdistill
```

**Expected:** mean test LER ≈ 0.260–0.265 (INT4 quantized)  
**Runtime:** ~7–9 hours on RTX 4050  
**Output:** `artifacts/unified/v2_bigdistill/best_finetune.pt`

---

## Hardware requirements

RTX-class NVIDIA GPU with ≥ 4 GB VRAM, 16 GB system RAM. 

If you run out of VRAM during Step 1:
- Drop `--pretrain-batch-size 384` to 256 or 192
- Drop `--finetune-batch-size 192` to 128 or 96

---

## Watching progress

Step 1 log:
```bash
tail -f artifacts/big_teacher_pipeline.log
```

Step 2 log:
```bash
tail -f artifacts/v2_bigdistill_pipeline.log
```

Per-epoch results format (matches V2 logs):
```
[pretrain] epoch  4  train_loss=0.4472  val_LER_avg=0.27156
   per-folder: [01=... | ... | 25=...]   *  (3000.5s)
```

---

## Inference on Test Data

After training completes, run inference on test data using the trained checkpoints.

### Example: Run inference on first 100 test shots

Save this to `inference.py`:

```python
import torch
from src.train_unconditioned import (
    RecurrentSyndromeDecoderUnifiedV2, load_folder, deterministic_split,
    build_detector_features, build_slice_layout
)
from pathlib import Path
import numpy as np

# Load BigTeacher (FP32, 129k params)
teacher_ckpt = torch.load("artifacts/unified/big_teacher/best_finetune.pt")
teacher = RecurrentSyndromeDecoderUnifiedV2(
    d_model=64, n_layers=2, n_heads=8
)
teacher.load_state_dict(teacher_ckpt["state_dict"])
teacher.eval()

# Load V2-BigDistill (INT4, 21k params)
student_ckpt = torch.load("artifacts/unified/v2_bigdistill/best_finetune.pt")
student = RecurrentSyndromeDecoderUnifiedV2(
    d_model=32, n_layers=1, n_heads=4
)
student.load_state_dict(student_ckpt["state_dict"])
student.eval()

# Load test data from sample folder
data = load_folder(Path("data/raw/google_2022_sycamore/surface_code_bX_d3_r05_center_3_5"))

# Build detector features and slice layout from coordinates
coord_features = build_detector_features(data["det_coords"])
slice_layout = build_slice_layout(data["det_coords"])

# Convert slice_layout to slice_gather and slice_mask
n_slices, max_size = slice_layout.shape
slice_gather = torch.from_numpy(slice_layout).long()
slice_mask = torch.from_numpy((slice_layout >= 0).astype(np.float32))
coord_feats = torch.from_numpy(coord_features).float()

# Get test data (first 100 test shots)
_, _, test_idx = deterministic_split(data["dets"].shape[0], seed=0)
detector_batch = torch.from_numpy(data["dets"][test_idx[:100]]).long()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
teacher = teacher.to(device)
student = student.to(device)
slice_gather = slice_gather.to(device)
slice_mask = slice_mask.to(device)
coord_feats = coord_feats.to(device)

with torch.no_grad():
    teacher_logits = teacher(detector_batch.to(device), slice_gather, slice_mask, coord_feats)
    teacher_predictions = (torch.sigmoid(teacher_logits) > 0.5).int()
    teacher_probabilities = torch.sigmoid(teacher_logits)
    
    student_logits = student(detector_batch.to(device), slice_gather, slice_mask, coord_feats)
    student_predictions = (torch.sigmoid(student_logits) > 0.5).int()
    student_probabilities = torch.sigmoid(student_logits)

print("\n" + "="*60)
print("INFERENCE RESULTS")
print("="*60)
print(f"BigTeacher (129k FP32 params):")
print(f"  Predictions: {teacher_predictions.cpu().numpy()[:10]}")
print(f"  Probabilities: {teacher_probabilities.cpu().numpy()[:10]}")
print(f"\nV2-BigDistill (21k INT4 params):")
print(f"  Predictions: {student_predictions.cpu().numpy()[:10]}")
print(f"  Probabilities: {student_probabilities.cpu().numpy()[:10]}")
print(f"\nAgreement rate: {(teacher_predictions == student_predictions).float().mean():.1%}")
print("="*60)
```

Run it with:

```bash
python inference.py
```

### Compare classical baselines

To compare PyMatching MWPM, belief matching, and tensor-network baseline predictions:

```bash
python src/reproduce_baselines.py \
  --folder surface_code_bX_d3_r05_center_3_5 \
  --skip-rerun
```

**Note:** This script compares **classical baseline predictions only** (PyMatching, Belief Matching, Tensor Network). For neural model evaluation, use the `inference.py` script above.

### Export INT4 model for deployment

To pack the distilled INT4 model into a deployable format (weights, scales, biases):

```bash
python src/export_qat_int4.py \
  --checkpoint artifacts/unified/v2_bigdistill/best_finetune.pt \
  --output artifacts/v2_bigdistill_deployed
```

This creates:
- `manifest.json`: model hyperparameters and weight/bias shapes
- `packed_weights.bin`: INT4 codes packed 2 per byte (11.2 KB)
- `scales.npy`: per-layer quantization scales
- `biases.npy`: per-layer biases (FP32)

The manifest and binaries can be loaded on resource-constrained hardware (FPGA, ASIC) for real-time inference.

---

## Expected timeline

```
Day 1: Step 1 starts
  Hour 0-13: 16 pretrain epochs (BigTeacher, ~50 min/epoch)
  Hour 13-14: 25 finetune epochs (BigTeacher, ~3 min/epoch)
  Hour 14-15: BigTeacher test eval

Day 2: Step 2 starts (assumes Step 1 completes)
  Hour 0-7: 16 pretrain epochs (V2 student, ~25 min/epoch with teacher)
  Hour 7-8: 25 finetune epochs (V2 student)
  Hour 8-9: V2-BigDistill test eval
```

**Total: ~22-24 hours** if Step 1 completes successfully and you launch Step 2 immediately. Each step is independent — you can pause between them.

---

## Outcome scenarios

| Step 1 result | Step 2 result | What to do |
|---|---|---|
| LER ≤ 0.250 | LER ≤ 0.2666 | **Success.** Ship V2-BigDistill. |
| LER ≤ 0.255 | LER ≤ 0.2666 | Success, but marginal teacher performance. |
| LER ≤ 0.255 | LER > 0.2666 | Distillation didn't improve. Use V2 as-is. |
| LER > 0.255 | — | BigTeacher underperformed. Re-tune or increase capacity. |

