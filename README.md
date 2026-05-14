# Qubit Decoder Distillation

This repository trains a neural surface-code decoder using a two-stage pipeline:

- Pretrain on simulated data generated from Stim circuits.
- Finetune on real Sycamore d=3 data.

It also supports knowledge distillation from a larger teacher into a small INT4
student model using quantization-aware training (QAT).

## Getting Started

1) Create or activate your Python environment (for example, your conda env).
2) Install dependencies:

```bash
pip install -r requirements.txt
```

## Expected Data Layout

This repo does not ship data. Place the Sycamore data at:

```
data/raw/google_2022_sycamore/
  surface_code_bX_d3_r01_center_3_5/
  surface_code_bX_d3_r05_center_3_5/
  ...
```

The scripts assume they are run from the repo root so these relative paths work.

## Artifacts

The `artifacts/` directory is intentionally empty. Training runs will write
checkpoints and reports there.

## Common Workflows

### 1) Generate simulated pretrain data

```bash
python -u src/simulate_pretrain_data.py \
  --folder surface_code_bX_d3_r05_center_3_5 \
  --shots-per-noise 100000 \
  --noise-scales 0.5 0.75 1.0 1.25 1.5 \
  --out artifacts/pretrain/d3_r05_bX_2M
```

### 2) Train on multi-folder mixture

```bash
python -u src/pretrain_finetune_multifolder.py \
  --folders surface_code_bX_d3_r01_center_3_5 surface_code_bX_d3_r05_center_3_5 \
  surface_code_bX_d3_r09_center_3_5 surface_code_bX_d3_r13_center_3_5 \
  surface_code_bX_d3_r17_center_3_5 surface_code_bX_d3_r21_center_3_5 \
  surface_code_bX_d3_r25_center_3_5 \
  --model-version v2 \
  --d-model 64 --n-layers 2 --n-heads 8 \
  --max-r 32 --max-slice-size 24 \
  --no-qat \
  --pretrain-epochs 16 --pretrain-batch-size 384 \
  --pretrain-lr 1e-3 --pretrain-weight-decay 1e-4 \
  --finetune-epochs 25 --finetune-batch-size 192 \
  --finetune-lr 2e-4 --finetune-weight-decay 1e-3 \
  --dropout 0.2 \
  --data-root data/raw/google_2022_sycamore \
  --run-name big_teacher \
  --out-root artifacts/unified
```

### 3) Distill into an INT4 student

```bash
python -u src/pretrain_finetune_multifolder.py \
  --folders surface_code_bX_d3_r01_center_3_5 surface_code_bX_d3_r05_center_3_5 \
  surface_code_bX_d3_r09_center_3_5 surface_code_bX_d3_r13_center_3_5 \
  surface_code_bX_d3_r17_center_3_5 surface_code_bX_d3_r21_center_3_5 \
  surface_code_bX_d3_r25_center_3_5 \
  --model-version v2 \
  --d-model 32 --n-layers 1 --n-heads 4 \
  --max-r 32 --max-slice-size 24 \
  --qat-bits 4 \
  --pretrain-epochs 16 --pretrain-batch-size 512 \
  --pretrain-lr 1e-3 --pretrain-weight-decay 1e-4 \
  --finetune-epochs 25 --finetune-batch-size 256 \
  --finetune-lr 2e-4 --finetune-weight-decay 1e-3 \
  --dropout 0.2 \
  --teacher-checkpoint artifacts/unified/big_teacher/best_finetune.pt \
  --teacher-version v2 \
  --distill-alpha 0.4 --distill-beta 0.6 --distill-temperature 3.0 \
  --data-root data/raw/google_2022_sycamore \
  --run-name v2_bigdistill \
  --out-root artifacts/unified
```

## Repo Layout

- `src/` : training, evaluation, quantization, and data utilities
- `artifacts/` : outputs and checkpoints
- `requirements.txt` : Python dependencies
