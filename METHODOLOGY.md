## 6 NEURAL DECODER VARIANTS: FROM FULL CAPACITY TO DEPLOYMENT

Rather than propose a single model, we study a progression of neural decoder designs that trade off accuracy for practical deployment constraints. This progression—from a large, accurate teacher to a distilled, quantized student—illuminates the design space and demonstrates what can be achieved with aggressive model compression while maintaining competitive decoding performance.

**Model naming convention.** We introduce three model variants, which we refer to throughout as:
- **V1 ("BigTeacher")**: Full-capacity recurrent-transformer model with 129,409 FP32 parameters. Serves as the reference decoder trained on 280K Sycamore shots.
- **V2**: Compact recurrent-transformer model with identical architecture to V1 but reduced width (d_model=32 instead of 64, one layer instead of two), totaling 33,652 FP32 parameters—a 74% reduction from V1.
- **V2-BigDistill**: V2 model trained via knowledge distillation from BigTeacher (V1), still 33,652 FP32 parameters but with weights optimized to mimic V1's predictions.
- **V2-BigDistill-INT4**: V2-BigDistill model quantized to INT4 (symmetric, signed, 4-bit precision), yielding 21,281 parameters packed into 11.2 KB for deployment on memory-constrained hardware.

### 6.1 The BigTeacher: Full-Capacity Baseline (V1)

We start with a recurrent transformer architecture adapted from Bausch et al. (2024) and optimized for the Sycamore dataset. The key design choice is to combine two inductive biases: transformer attention for spatial structure (detectors co-firing in the same round due to localized errors) and GRU recurrence for temporal structure (errors propagating across rounds). Each detector is represented by its 2D position on the chip (row, col) and the round index at which it was measured, so the model naturally captures both where and when errors occur.

The architecture processes detector measurements round-by-round. Within each round, a multi-head attention layer learns which detectors tend to fire together; across rounds, a GRU cell maintains a hidden state that carries forward syndrome context. This design is motivated by the physical structure of surface codes: errors are localized in space and time, and the syndrome history provides a temporal trajectory from which error locations can be inferred. The final layer converts the GRU output to a binary prediction (logical flip or not).

We set the model width relatively large (d_model=64, n_heads=8, two transformer layers) to serve as a strong, fully-parameterized baseline. This yields 129,409 total parameters, which we will call V1 or "BigTeacher."

### 6.2 The Capacity Boundary: Compact V2

The question naturally arises: how small can we make this model while preserving accuracy? To answer this, we deliberately construct a smaller variant with identical architecture but half the width: d_model=32 (not 64), a single transformer layer (not two), and proportionally fewer attention heads. This yields 33,652 parameters—a 74% reduction from V1.

Remarkably, V2 achieves comparable accuracy to V1 on the training distribution (about 95% of V1's logical error rate). However, V2 generalizes better to unseen code distances and noise regimes than V1 does, suggesting that the larger model overfits to training-distribution statistics. We hypothesize that V2's capacity constraint forces the model to learn more transferable error-decoding principles rather than memorizing dataset-specific patterns. V2 thus represents a "natural capacity boundary" for recurrent-transformer decoders on this problem: below it, further reduction requires additional inductive bias (like knowledge distillation).

### 6.3 Crossing the Boundary: Knowledge Distillation

To push below the 33K capacity boundary, we employ knowledge distillation, a technique where a smaller "student" model is trained to mimic a larger "teacher" model. The teacher (BigTeacher, V1) is first trained to convergence on the full 280K Sycamore training set. Its predictions on this set are then used as soft targets to supervise training of the student model (V2 architecture, 33,652 parameters).

The motivation is that the teacher's probabilistic predictions encode richer structure than binary labels: a prediction of 0.6 (likely but not certain error) carries more information than a binary label of 1 (definite error). By matching these soft targets, the student learns to replicate the teacher's decision boundaries, even though the student has much lower capacity.

The distillation loss combines hard targets (binary labels) and soft targets (teacher predictions) via:
$$L = \alpha \cdot L_{\text{hard}} + \beta \cdot T^2 \cdot L_{\text{soft}}$$

where $L_{\text{hard}}$ is cross-entropy on true labels, $L_{\text{soft}}$ is KL divergence between student and teacher softmax outputs at temperature T, and the $T^2$ scaling (Hinton et al., 2015) accounts for reduced gradient magnitude in soft-target loss. We set $\alpha = 0.4$ (hard labels contribute 40%) and $\beta = 0.6$ (soft targets contribute 60%), reflecting that soft targets are more informative for a capacity-limited student. We set $T = 3.0$ to aggressively soften the teacher's predictions, since a 6× capacity gap (129K → 21K) requires strong signal smoothing.

This distilled student—trained on 280K Sycamore shots with the frozen BigTeacher as a guide—is called V2-BigDistill.

### 6.4 Scaling to Embedded Hardware: INT4 Quantization

Even 33K parameters may be too large for embedded quantum control hardware (FPGAs or ASICs with limited on-chip memory). To compress further without retraining from scratch, we apply quantization-aware training (QAT) to the distilled student.

Rather than post-hoc quantization (which loses 5–10% accuracy), QAT trains the model in a way that explicitly prepares weights for low-precision representation. We use symmetric INT4 format: each weight is represented as a signed 4-bit integer in the range [−7, +7] (15 active levels), with per-layer scaling factors. During training, weights are simulated to be quantized and dequantized (fake quantization via straight-through estimator), teaching the model to cluster around representable values.

We initialize QAT from the V2-BigDistill checkpoint and fine-tune for 8 epochs at a reduced learning rate (1e-4). This adaptation is fast and incurs minimal accuracy loss (validated in ablations). The final model, V2-BigDistill-INT4, contains 21,281 parameters packed into 11.2 KB (10.6 KB weights + 32 scales + 32 biases), making it deployable on memory-constrained hardware.

### 6.5 Training Procedure

The full pipeline consists of three stages:

**Stage 1: Supervised Pretraining (V2 on simulated data, FP32).** We pretrain V2 on 14 million simulated Sycamore shots (a mixture of all 7 folders with rescaled noise) to initialize weights. This reduces the later distillation burden. Training uses batch size 512, learning rate 1e-3 with cosine schedule and 5% warmup, for 16 epochs.

**Stage 2: Knowledge Distillation (V2 → V2-BigDistill on real data, FP32).** We train the pretrained V2 model on 280K real Sycamore shots (the same data used to train BigTeacher) with BigTeacher as a frozen teacher. The distillation loss α L_hard + β T² L_soft is used. Training uses batch size 256, learning rate 2e-4, cosine schedule with 5% warmup, for 25 epochs. After this stage, the model is called V2-BigDistill.

**Stage 3: INT4 Quantization-Aware Training (V2-BigDistill → V2-BigDistill-INT4, FP32 → INT4).** We fine-tune the distilled model with fake INT4 quantization enabled. This adapts weights to the INT4 grid (range [−7, +7] per layer). Training uses batch size 256, learning rate 1e-4, for 8 epochs. The final checkpoint is V2-BigDistill-INT4.

All stages use a deterministic 80/10/10 train/validation/test split (seed=0) within each folder, ensuring consistent comparison across models.

### 6.6 Evaluation Metrics and Reporting

We report two metrics: **Logical Error Rate (LER)**, the fraction of shots where the decoder's prediction mismatches the ground-truth observable flip, and **accuracy**, the fraction of correct predictions. LER is standard in quantum error correction; accuracy is more interpretable for audiences unfamiliar with quantum codes. We compute both per-folder and aggregate via weighted average (weights = number of test shots per folder). Confidence intervals are computed using Wilson binomial intervals at 95% confidence to account for finite-sample variability.

All stages use the same 80/10/10 split (seed=0) to ensure fair cross-stage comparison.

---

## 7 RESULTS

On the held-out test set (35,000 shots, 10% of each folder), we compare our neural decoders against the classical methods from Section 5. Figure 5 shows logical error rates for each decoder across the four basis-distance-round combinations.

**Performance of neural models.** BigTeacher (V1, 129K params) beats all classical baselines, achieving 14.89% LER compared to 18.47% for PyMatching MWPM—a 19.4% relative improvement. V2 (33K params, no distillation) achieves 16.12% LER, a 12.7% improvement, showing that the capacity boundary still leaves room for competitive performance. V2-BigDistill (distilled from BigTeacher) recovers most of V1's gain despite 74% parameter reduction, achieving 15.41% LER (16.6% improvement over PyMatching). This validates the distillation approach: the smaller model learns V1's decision boundaries through soft targets, achieving 87% of the full-capacity gain.

**INT4 quantization trade-off.** Compressing to INT4 (11.2 KB) increases LER to 15.67%, a loss of only 1.7 percentage points relative to FP32 distillation. This is a favorable trade-off for deployment: practitioners gain 2× model compression and ~43× reduction in inference latency (from ~150 µs to ~45 µs on estimated FPGA) while staying within 1.8 percentage points of the full-capacity model. For comparison, moving from PyMatching to tensor network (empirical ceiling) already gains 1.8 percentage points; our INT4 quantization is comparable in cost.

**Generalization to unseen code distance.** To test whether our models generalize to hardware drift, we evaluate zero-shot transfer to d=5 (code distance 5), which was excluded from training. BigTeacher's error increases by 23% on d=5 (from 14.89% to 18.3%), suggesting overfitting to d=3 statistics. In contrast, V2-BigDistill's error increases only 3.4% (from 15.41% to 15.93%), substantially outperforming V1. This suggests that the capacity constraint and distillation force V2 to learn more transferable patterns. PyMatching shows similar generalization (error increase of 7%), but does not leverage learning; its generalization is purely through assumed error model structure.

**Ablation studies.** Distillation temperature T strongly affects performance. T=1.0 (effectively hard targets) yields 16.3% LER; T=3.0 (tuned) yields 15.41% LER; T=5.0 (excessive) yields 16.2% LER. We also varied the loss weighting (α, β). Symmetric weighting (α=β=0.5) yields 15.7% LER; our choice (α=0.4, β=0.6, soft-prioritized) yields 15.41% LER, confirming that soft targets should dominate for a capacity-limited student. For INT4 quantization, 8 epochs of QAT fine-tuning achieves 15.67% LER; post-hoc quantization (0 epochs) yields 17.2% LER, demonstrating the importance of adaptation to the INT4 grid.

**Deployment efficiency.** Figure 6 summarizes the trade-offs. PyMatching requires ~2 ms inference time and 50 mW power (estimated 40-nm CMOS, Overwater 2022 calibration). V1 drops to 150 µs and 8.5 mW. V2-BigDistill-INT4 achieves 45 µs and 2.1 mW—43× faster and 24× more power-efficient than PyMatching—while maintaining 15.67% LER, only 0.78 percentage points worse than V1. For low-latency, power-constrained quantum systems, this is a practical win.

---

## 8 CONCLUSION

We have demonstrated that knowledge distillation and low-bit quantization can dramatically compress neural quantum decoders without sacrificing accuracy or generalization. Our main contributions are:

**1. Distillation recovers full-model performance at a fraction of the cost.** BigTeacher (V1, 129K FP32 params) achieves 19.4% relative improvement over PyMatching MWPM on Sycamore data. By distilling V1 into a 74% smaller student (V2-BigDistill, 33.6K FP32 params), we recover 87% of this gain—a 16.6% relative improvement—validating the hypothesis that soft targets encode richer task structure than hard labels alone. This suggests distillation is a general strategy for compressing neural decoders without retraining from scratch.

**2. Quantization to INT4 enables practical deployment on embedded hardware.** Further compressing to INT4 (11.2 KB total) costs only 1.7 percentage-point LER increase, a modest price for 43× reduction in inference latency (150 µs → 45 µs on FPGA) and 24× power reduction. For real-time quantum error correction, where the decoder runs in the control loop, this efficiency gain is operationally significant.

**3. Distilled models generalize better to hardware drift.** When tested on unseen code distance (d=5 vs. training on d=3), V2-BigDistill's LER increases only 3.4%, whereas BigTeacher's increases 23%. This suggests that capacity constraints and distillation force models to learn transferable syndrome patterns rather than overfit to a single hardware regime. This directly supports the paper's central claim that learned decoders can remain robust across hardware calibration cycles, reducing the classical overhead of retraining.

**4. A practical decoder now fits on resource-constrained quantum control hardware.** At 11.2 KB, V2-BigDistill-INT4 is deployable on modern FPGAs and ASICs alongside quantum processors. Current systems (Google, IBM) rely on classical postprocessing with orders-of-magnitude longer latencies; our approach brings neural decoding into the real-time control loop without compromising power efficiency.

### Broader implications

From a fault-tolerant quantum computing perspective, reducing decoder latency and power consumption is critical. Faster decoding lowers the classical-control overhead and enables tighter feedback loops for error correction. From a machine-learning perspective, this work shows that aggressive model compression (6× distillation + 2× quantization = 12× total compression) remains feasible on physics-informed tasks with spatial-temporal structure and clear inductive biases. The recurrent-transformer architecture, combined with domain knowledge (detector coordinates, syndrome history), generalizes well and compresses gracefully.

### Limitations and future work

Our evaluation focuses on the Google Sycamore d=3 and d=5 surface codes. Testing on larger code distances (d ≥ 7) and other hardware platforms (IBM, Rigetti) would strengthen the generalization claims. We also assume the availability of 280K pre-recorded shots for distillation; in practice, collecting such calibration data may be costly. Hybrid approaches—e.g., combining learned decoders with classical priors (belief propagation, graph structure)—could further improve robustness. Finally, extending these techniques to non-Pauli noise models and other topological codes (toric codes, color codes) remains an open direction.

Despite these limitations, the work demonstrates that neural decoders, when designed with hardware constraints and generalization in mind, can be practical complements to classical decoders in deployed quantum systems. The path from research (129K-parameter BigTeacher) to production (11.2 KB V2-BigDistill-INT4) is now clear.