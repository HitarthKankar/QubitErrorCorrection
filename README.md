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

## Folder structure

```
big_teacher_training/
├── README.md                              ← this file
├── REPORT.md                              ← detailed plan, gates, expected results
├── requirements.txt
├── code/                                  ← copied from v2_release/code/
│   ├── train_unconditioned.py             (model defs)
│   ├── pretrain_finetune_multifolder.py   (training entry)
│   ├── multi_folder_data.py
│   ├── reproduce_baselines.py
│   ├── export_qat_int4.py
│   ├── load_deploy_int4.py
│   ├── aggregate_quant_results.py
│   ├── simulate_pretrain_data.py
│   ├── quantize_eval.py
│   ├── profile_rsd.py
│   └── v2_hardware_estimate.py
├── launcher/
│   ├── 01_queue_big_teacher_pipeline.sh   ← STEP 1: train BigTeacher (FP32, 129k)
│   └── 02_queue_v2_bigdistill_pipeline.sh ← STEP 2: distill into V2 (INT4, 21k)
├── reference/v1_teacher/
│   └── best_finetune.pt                   (V1 teacher; not used here, kept for reference)
├── data/                                  ← Sycamore dataset (populated via symlink or copy)
│   └── raw/google_2022_sycamore/
│       ├── surface_code_bX_d3_r01_center_3_5/
│       ├── surface_code_bX_d3_r05_center_3_5/
│       ├── surface_code_bX_d3_r09_center_3_5/
│       ├── surface_code_bX_d3_r13_center_3_5/
│       ├── surface_code_bX_d3_r17_center_3_5/
│       ├── surface_code_bX_d3_r21_center_3_5/
│       └── surface_code_bX_d3_r25_center_3_5/
└── artifacts/                             (training outputs land here)
    └── unified/
        ├── big_teacher/                   ← Step 1 outputs
        │   ├── best_pretrain.pt
        │   ├── best_finetune.pt           ← used as teacher in Step 2
        │   ├── last_finetune.pt
        │   └── report.json
        └── v2_bigdistill/                 ← Step 2 outputs
            ├── best_pretrain.pt
            ├── best_finetune.pt
            ├── last_finetune.pt
            └── report.json
```

---

## Data Setup

The Sycamore dataset is available at a shared location. You have two options to populate the `data/raw/google_2022_sycamore/` directory:

### Option 1: Create a symbolic link (recommended, saves disk space)

```bash
cd big_teacher_training
ln -s /projects/standard/csci5527/shared/qubit/data/google_2022_sycamore data/raw/google_2022_sycamore
```

This creates a symlink without copying data. All training scripts will read from the shared location transparently.

### Option 2: Copy the data locally (if you need local isolation)

```bash
cd big_teacher_training
cp -r /projects/standard/csci5527/shared/qubit/data/google_2022_sycamore data/raw/
```

This copies ~16 MB of data into your local directory. Useful if you want to avoid shared-filesystem latency or need guaranteed local access.

### Verify the setup

After either option, verify the data is accessible:

```bash
ls -l data/raw/google_2022_sycamore/
# Should list: surface_code_bX_d3_r{01,05,09,13,17,21,25}_center_3_5/

ls data/raw/google_2022_sycamore/surface_code_bX_d3_r05_center_3_5/ | head -5
# Should show: circuit_detector_error_model.dem, circuit_ideal.stim, etc.
```

---

## How to run

### Setup

```bash
cd big_teacher_training
pip install -r requirements.txt

# Set up data (choose one)
# Option 1: Symlink to shared data (recommended)
ln -s /projects/standard/csci5527/shared/qubit/data/google_2022_sycamore data/raw/google_2022_sycamore

# Option 2: Copy data locally
# cp -r /projects/standard/csci5527/shared/qubit/data/google_2022_sycamore data/raw/

# Verify data is accessible
ls data/raw/google_2022_sycamore/ | wc -l  # should print 7 (seven folders)
```

### Step 1: train BigTeacher (FP32, ~129k params)

```bash
bash launcher/01_queue_big_teacher_pipeline.sh
```

- Architecture: `RecurrentSyndromeDecoderUnifiedV2(d_model=64, n_layers=2, n_heads=8)`
- Precision: **FP32** (`--no-qat`, no quantization)
- Pretrain: 16 epochs × 14M sim shots, batch 384, lr 1e-3
- Finetune: 25 epochs × 280k real shots, batch 192, lr 2e-4
- **Runtime: ~14-16 hours on RTX 4050** (each pretrain epoch ~50 min)
- **Gate 1**: mean test LER ≤ 0.255 to proceed to Step 2

After Step 1 finishes, `artifacts/unified/big_teacher/report.json` contains
the per-folder LER comparison vs MWPM. The launcher prints a gate verdict at
the end (PASS / MARGINAL / FAIL).

### Step 2: distill BigTeacher → V2 INT4 (21k params)

Only run after Step 1 PASSes Gate 1.

```bash
bash launcher/02_queue_v2_bigdistill_pipeline.sh
```

- Student: `RecurrentSyndromeDecoderUnifiedV2(d_model=32, n_layers=1, n_heads=4)` + INT4 QAT
- Teacher: BigTeacher checkpoint from Step 1 (auto-loaded, hyperparameters
  read from teacher's manifest)
- Loss: 0.4 × BCE(student, truth) + 0.6 × BCE(student/T, σ(teacher/T)) at T=3.0
- Same pretrain + finetune protocol as V2
- **Runtime: ~7-9 hours on RTX 4050** (teacher forward pass adds ~30%)
- **Gate 2**: V2-BigDistill mean test LER ≤ V2(no_distill) − 0.3 pp = 0.2666

The Step 2 launcher will refuse to run if Step 1 hasn't produced
`artifacts/unified/big_teacher/best_finetune.pt`.

---

## Hardware requirements

Same as V2: RTX-class NVIDIA GPU with ≥ 4 GB VRAM, 16 GB system RAM. We
ship slightly smaller batch sizes for Step 1 (BigTeacher is 6× larger so it
takes more activation memory).

If you run out of VRAM during Step 1:
- Drop `--pretrain-batch-size 384` to 256 or 192
- Drop `--finetune-batch-size 192` to 128 or 96

---

## Watching progress

Step 1 log:
```bash
tail -f artifacts/big_teacher_pipeline.log
# or in PowerShell:
Get-Content -Path artifacts\big_teacher_pipeline.log -Wait -Tail 10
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

## Inference and Evaluation

After training completes, use the trained checkpoints for inference or evaluation on test data.

### Loading a trained model

```python
import torch
from code.train_unconditioned import RecurrentSyndromeDecoderUnifiedV2

# Load BigTeacher (FP32, 129k params)
teacher_ckpt = torch.load("artifacts/unified/big_teacher/best_finetune.pt")
teacher = RecurrentSyndromeDecoderUnifiedV2(
    d_model=64, n_layers=2, n_heads=8, qat_bits=None
)
teacher.load_state_dict(teacher_ckpt["model_state_dict"])
teacher.eval()

# Load V2-BigDistill (INT4, 21k params)
student_ckpt = torch.load("artifacts/unified/v2_bigdistill/best_finetune.pt")
student = RecurrentSyndromeDecoderUnifiedV2(
    d_model=32, n_layers=1, n_heads=4, qat_bits=4
)
student.load_state_dict(student_ckpt["model_state_dict"])
student.eval()
```

### Inference on detector measurements

```python
# detector_batch: shape (batch_size, num_detectors)
# Each row is a syndrome (binary detector measurements)
with torch.no_grad():
    logits = teacher(detector_batch.to(device))  # shape (batch_size, 1)
    predictions = (torch.sigmoid(logits) > 0.5).int()  # binary predictions
    probabilities = torch.sigmoid(logits)  # prediction confidence [0, 1]
```

### Evaluate on a held-out test folder

```bash
python code/reproduce_baselines.py \
  --folder surface_code_bX_d3_r05_center_3_5 \
  --model-path artifacts/unified/v2_bigdistill/best_finetune.pt \
  --model-arch v2-int4
```

This computes:
- **Logical Error Rate (LER)**: fraction of shots where prediction ≠ ground truth
- **Confidence intervals**: 95% Wilson binomial confidence intervals
- **Per-decoder comparison**: V2-BigDistill vs. PyMatching MWPM, Belief Matching, etc.

Output saved to `artifacts/v2_bigdistill_eval_<folder>.json`.

### Export INT4 model for deployment

To pack the INT4 model into a deployable format (weights, scales, biases):

```bash
python code/export_qat_int4.py \
  --checkpoint artifacts/unified/v2_bigdistill/best_finetune.pt \
  --output artifacts/v2_bigdistill_deployed
```

This creates:
- `manifest.json`: model hyperparameters and weight/bias shapes
- `packed_weights.bin`: INT4 codes packed 2 per byte (11.2 KB)
- `scales.npy`: per-layer quantization scales
- `biases.npy`: per-layer biases (FP32)

The manifest and binaries can be loaded on resource-constrained hardware (FPGA, ASIC) for real-time inference in the quantum control loop.

---

## Expected timeline

```
Day 1: Step 1 starts
  Hour 0-13: 16 pretrain epochs (BigTeacher, ~50 min/epoch)
  Hour 13-14: 25 finetune epochs (BigTeacher, ~3 min/epoch)
  Hour 14-15: BigTeacher test eval, Gate 1 verdict

Day 2: Step 2 starts (assumes Gate 1 PASS)
  Hour 0-7: 16 pretrain epochs (V2 student, ~25 min/epoch with teacher)
  Hour 7-8: 25 finetune epochs (V2 student)
  Hour 8-9: V2-BigDistill test eval, Gate 2 verdict
```

**Total: ~22-24 hours** if Step 1 passes Gate 1 and you launch Step 2
immediately. Each step is independent — you can pause between them.

---

## Outcome scenarios

| Step 1 verdict | Step 2 verdict | What to do |
|---|---|---|
| Gate 1 PASS strong (≤ 0.250) | Gate 2 PASS (V2-BigDistill ≤ 0.2666) | **Best case.** Ship V2-BigDistill as new headline. |
| Gate 1 PASS strong | Gate 2 marginal/tie | Distillation didn't add signal. Keep V2(no_distill). |
| Gate 1 PASS strong | Gate 2 FAIL (regression) | V3.2-style mismatch failure. Keep V2. |
| Gate 1 marginal (0.250-0.255) | (any) | Still try Step 2; less expected gain. |
| Gate 1 FAIL (> 0.255) | — | BigTeacher too small / didn't converge. Re-tune or grow. |

---

## NOT to do

- Don't run both launchers in parallel — Step 2 depends on Step 1's checkpoint.
- Don't change the V2 student architecture during Step 2 (`--d-model 32 --n-layers 1 --n-heads 4 --qat-bits 4`) — that's the deployable target we're optimizing for.
- Don't claim "V2-BigDistill beats MWPM" until Gate 2 PASSes on the held-out test set.

---

## Status

**SETUP ONLY.** No training has been launched yet. Run
`launcher/01_queue_big_teacher_pipeline.sh` to start Step 1 when ready.

See `REPORT.md` for the detailed rationale, parameter scaling analysis, and
expected outcomes.
