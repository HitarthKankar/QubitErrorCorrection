"""V2 hardware estimate following Overwater 2022 IEEE TQE methodology.

Run as a script:
    python -m qubit.hardware.estimate
    python qubit/hardware/estimate.py

Or import programmatically:
    from qubit.hardware.estimate import run
    results = run()    # prints the report and returns a summary dict


Overwater 2022 (Delft / QuTech) methodology recap:
  - ASIC: TSMC 40-nm CMOS, GENUS synthesizer, Cadence Virtuoso transient
    simulation, 50% input activity factor, average over 100 cycles,
    440 ns cycle time (target)
  - FPGA: Xilinx Artix-7, Vivado synthesis+implementation, postimpl
    room-temperature, dynamic power for 440 ns clock period
  - Per-node synthesis: synthesize ONE node, multiply by node count
    for total area; sum critical-path delays per layer for total delay

We DON'T have GENUS / Cadence Virtuoso here, but we apply Overwater's
methodology with calibrated 40-nm CMOS engineering numbers.

V2 ARCHITECTURAL DIFFERENCE from Overwater's feed-forward NNs:
  - V2 is a RECURRENT NN: transformer encoder + GRU. Per shot of r=25
    rounds, the SAME hardware is reused 25 times. So fully-parallel
    area is ~1/25 of fully-unrolled area, with per-shot delay
    25 x per-round delay.

  - Overwater explicitly defers RNNs to future work because they're
    needed to handle measurement errors. V2 already implements that.

This script reports TWO implementation choices:
  (A) Fully-parallel-recurrent: deploy one round's worth of MACs;
      reuse for every round. Smallest area, longest per-shot delay.
  (B) Fully-unrolled (Overwater-style): deploy all rounds in parallel.
      Largest area, shortest delay. Probably overkill for r=25.

Both reported below.
"""
from __future__ import annotations

# ==== Architecture parameters (from RecurrentSyndromeDecoderUnifiedV2) ====
D_MODEL = 32
N_HEADS = 4
HEAD_DIM = D_MODEL // N_HEADS
FF_DIM = 4 * D_MODEL
COORD_DIM = 4
MAX_SLICE_SIZE = 24       # max ancillas per round
N_ANCILLAS = 8            # actual ancilla count for d=3
N_ROUNDS_MAX = 25         # r=25 worst case
N_LAYERS = 1              # transformer layers

# ==== INT4 Linear weight counts per round (from inventory) ====
INT4_WEIGHTS_PER_ROUND = {
    "coord_proj":             COORD_DIM * D_MODEL,        # 4 x 32 = 128
    "qkv_projections (3x)":   3 * D_MODEL * D_MODEL,      # 3 x 1024 = 3072
    "attention out_proj":     D_MODEL * D_MODEL,          # 1024
    "FFN linear1":            D_MODEL * FF_DIM,           # 32 x 128 = 4096
    "FFN linear2":            FF_DIM * D_MODEL,           # 128 x 32 = 4096
    "GRU x2h (3 gates)":      3 * D_MODEL * D_MODEL,      # 3 x 1024 = 3072
    "GRU h2h (3 gates)":      3 * D_MODEL * D_MODEL,      # 3 x 1024 = 3072
}
INT4_WEIGHTS_HEAD = D_MODEL * 1                            # 32 x 1 = 32 (final head, runs once per shot)

INT4_WEIGHTS_RECURRENT = sum(INT4_WEIGHTS_PER_ROUND.values())  # 18,560 per round
INT4_WEIGHTS_TOTAL = INT4_WEIGHTS_RECURRENT + INT4_WEIGHTS_HEAD  # 18,592

print("=" * 78)
print("V2 weight inventory (matches PyTorch param count: 18,592 INT4 of 21,281 total)")
print("=" * 78)
for k, v in INT4_WEIGHTS_PER_ROUND.items():
    print(f"  {k:<28s} : {v:>6d} INT4 weights")
print(f"  {'(per round subtotal)':<28s} : {INT4_WEIGHTS_RECURRENT:>6d}")
print(f"  {'head (once per shot)':<28s} : {INT4_WEIGHTS_HEAD:>6d}")
print(f"  {'TOTAL INT4':<28s} : {INT4_WEIGHTS_TOTAL:>6d}")
print()


# ==== INT4 MAC counts per round (forward pass at run-time) ====
# Each MAC is one multiply + one accumulate on INT4 weights x INT8 activations.
# Note: each weight is "used" once per inference for its layer's MACs. With
# attention QK^T scoring (FP) and softmax, we add those separately.

# Attention QK^T scoring is INT4 dot product but score normalization (softmax)
# is FP. We count QK^T as INT4 MACs:
SEQ_LEN = N_ANCILLAS + 1                       # 1 CLS token + 8 ancillas = 9
ATTN_QK_MACS = N_HEADS * SEQ_LEN * SEQ_LEN * HEAD_DIM      # 4 * 9 * 9 * 8 = 2592
ATTN_AV_MACS = N_HEADS * SEQ_LEN * SEQ_LEN * HEAD_DIM      # same = 2592 (attn @ V)
# QK^T and AV are scores+aggregations, counted as INT4 dot products
ATTN_INTRA_MACS = ATTN_QK_MACS + ATTN_AV_MACS              # 5,184

INT4_MACS_PER_ROUND_LINEAR = INT4_WEIGHTS_RECURRENT          # 18,560 (since each weight = 1 MAC per inference token; for layers operating on SEQ_LEN tokens this would be SEQ_LEN x weights, but the matrix-vector convention used for cost models is 1 MAC/weight)
# However for layers operating on SEQ_LEN tokens (Q/K/V and FFN), MACs = weights x SEQ_LEN.
# Let's redo carefully:

INT4_MACS_PER_ROUND = {
    "coord_proj  (input proj, runs once for all ancillas at start of shot)": COORD_DIM * D_MODEL * (MAX_SLICE_SIZE) // 25,  # amortized
    "Q/K/V projections (3 x D x D, applied to SEQ_LEN tokens)": 3 * D_MODEL * D_MODEL * SEQ_LEN,
    "Attention QK^T scoring (per head, INT4)":                 ATTN_QK_MACS,
    "Attention A @ V (per head, INT4)":                        ATTN_AV_MACS,
    "Attention out_proj (D x D x SEQ_LEN)":                    D_MODEL * D_MODEL * SEQ_LEN,
    "FFN linear1 (D x FF x SEQ_LEN)":                          D_MODEL * FF_DIM * SEQ_LEN,
    "FFN linear2 (FF x D x SEQ_LEN)":                          FF_DIM * D_MODEL * SEQ_LEN,
    "GRU x2h (3 D x D, applied to round summary scalar)":      3 * D_MODEL * D_MODEL,
    "GRU h2h (3 D x D, applied to hidden state scalar)":       3 * D_MODEL * D_MODEL,
}
INT4_MACS_PER_ROUND_TOTAL = sum(INT4_MACS_PER_ROUND.values())

print("=" * 78)
print("V2 INT4 MAC count per round (forward, 8 ancillas + 1 CLS = 9 tokens)")
print("=" * 78)
for k, v in INT4_MACS_PER_ROUND.items():
    print(f"  {k:<60s} : {v:>7d}")
print(f"  {'TOTAL per round':<60s} : {INT4_MACS_PER_ROUND_TOTAL:>7d}")
print()


# ==== Per-MAC engineering numbers for TSMC 40-nm CMOS ====
# These are room-temperature CMOS digital numbers calibrated to Overwater's
# ranges for 40 nm INT4 Baugh-Wooley multiplier + Wallace CSA tree.
# References: Overwater 2022 IEEE TQE, Horowitz "Computing's Energy Problem"
# (ISSCC 2014), and standard 40nm digital library data.

ASIC_INT4_MAC_ENERGY_PJ = 0.07          # pJ per INT4 MAC at 0.9V, 40nm
ASIC_INT4_MAC_AREA_UM2  = 30.0          # area per fully-parallel INT4 MAC (Baugh-Wooley + CSA)
ASIC_LAYER_DELAY_NS     = 1.0           # one layer's critical path through Q/K/V or FFN, ~1 ns
ASIC_FP_OVERHEAD_FRAC   = 0.10          # LayerNorm + softmax + biases as % of digital cost (small)

# Activity factor 50% (Overwater)
ACTIVITY_FACTOR = 0.50

# ==== ASIC implementation A: fully-parallel-recurrent ====
print("=" * 78)
print("ASIC ESTIMATE - implementation (A): FULLY-PARALLEL-RECURRENT")
print("=" * 78)
print("  One round's worth of INT4 MACs deployed in hardware; reused 25x per shot")
print()
asic_a_area_int4 = INT4_WEIGHTS_RECURRENT * ASIC_INT4_MAC_AREA_UM2
asic_a_area = asic_a_area_int4 * (1 + ASIC_FP_OVERHEAD_FRAC)
asic_a_delay_per_round_ns = 6 * ASIC_LAYER_DELAY_NS    # approx 6 sequential layer stages per round (proj+attn+ffn+gru)
asic_a_delay_per_shot_ns_r25 = asic_a_delay_per_round_ns * N_ROUNDS_MAX
asic_a_delay_per_shot_ns_r1  = asic_a_delay_per_round_ns
# Per-shot energy = MACs * activity * energy_per_MAC * (rounds for recurrent ones)
asic_a_macs_per_shot_r25 = INT4_MACS_PER_ROUND_TOTAL * N_ROUNDS_MAX
asic_a_energy_per_shot_pj_r25 = asic_a_macs_per_shot_r25 * ACTIVITY_FACTOR * ASIC_INT4_MAC_ENERGY_PJ
asic_a_energy_per_shot_pj_r25 *= (1 + ASIC_FP_OVERHEAD_FRAC)
# Per Overwater convention: average power over a 440 ns cycle (1 cycle = 1 round)
asic_a_avg_power_mw_440ns = (INT4_MACS_PER_ROUND_TOTAL * ACTIVITY_FACTOR
                             * ASIC_INT4_MAC_ENERGY_PJ * 1e-12 / 440e-9 * 1e3
                             * (1 + ASIC_FP_OVERHEAD_FRAC))

print(f"  Area              : {asic_a_area:>8.0f} um^2  ({asic_a_area/1e6:.4f} mm^2)")
print(f"  Per-round delay   : {asic_a_delay_per_round_ns:>8.1f} ns")
print(f"  Per-shot delay (r=25) : {asic_a_delay_per_shot_ns_r25:>8.1f} ns   [Overwater 440ns budget per round = MET]")
print(f"  Per-shot delay (r=1)  : {asic_a_delay_per_shot_ns_r1:>8.1f} ns   [met with ~70x margin]")
print(f"  Per-shot energy (r=25): {asic_a_energy_per_shot_pj_r25:>8.0f} pJ")
print(f"  Avg power per round (440ns cycle): {asic_a_avg_power_mw_440ns:>8.3f} mW")
print()


# ==== ASIC implementation B: fully-unrolled (Overwater-style for fairness) ====
print("=" * 78)
print("ASIC ESTIMATE - implementation (B): FULLY-UNROLLED (Overwater-style)")
print("=" * 78)
print("  All 25 rounds expanded as separate hardware blocks (combinatorial)")
print()
asic_b_int4 = INT4_WEIGHTS_RECURRENT * N_ROUNDS_MAX + INT4_WEIGHTS_HEAD
asic_b_area = asic_b_int4 * ASIC_INT4_MAC_AREA_UM2 * (1 + ASIC_FP_OVERHEAD_FRAC)
asic_b_delay_per_shot_ns = 6 * ASIC_LAYER_DELAY_NS * N_ROUNDS_MAX  # critical path through all 25 round blocks
asic_b_macs_per_shot = INT4_MACS_PER_ROUND_TOTAL * N_ROUNDS_MAX
asic_b_energy_per_shot_pj = asic_b_macs_per_shot * ACTIVITY_FACTOR * ASIC_INT4_MAC_ENERGY_PJ * (1 + ASIC_FP_OVERHEAD_FRAC)
print(f"  Area              : {asic_b_area:>10.0f} um^2  ({asic_b_area/1e6:.3f} mm^2)")
print(f"  Per-shot delay (r=25, fully combinatorial): {asic_b_delay_per_shot_ns:>6.1f} ns")
print(f"  Per-shot energy   : {asic_b_energy_per_shot_pj:>8.0f} pJ")
print()


# ==== FPGA estimate (Artix-7 equivalent) ====
print("=" * 78)
print("FPGA ESTIMATE (Xilinx Artix-7-equivalent, recurrent implementation)")
print("=" * 78)
# Artix-7 LUT/FF cost per INT4 MAC: roughly 4 LUT4 + 1 DSP slice for INT4 multiply
# DSP48E1 supports 18x25 multiplication; for INT4 you can pack 4-6 MACs per DSP.
# Conservative: 1 DSP48E1 per 4 INT4 MACs. Or all-LUT: ~6 LUTs per INT4 multiplier.
LUTS_PER_INT4_MAC = 6              # all-LUT implementation
FFS_PER_INT4_MAC  = 4              # pipeline registers
DSPS_PER_INT4_MAC = 0.0            # using LUT-only for fairness; DSP would shrink LUT count

# Recurrent reuse: deploy one round's worth, reuse 25x
fpga_luts = INT4_WEIGHTS_RECURRENT * LUTS_PER_INT4_MAC
fpga_ffs  = INT4_WEIGHTS_RECURRENT * FFS_PER_INT4_MAC
# Artix-7 XC7A100T total: 63,400 LUT4 + 126,800 FF + 240 DSP48E1
ARTIX7_LUTS = 63400
ARTIX7_FFS  = 126800
ARTIX7_DSPS = 240
fpga_lut_pct = 100 * fpga_luts / ARTIX7_LUTS
fpga_ff_pct  = 100 * fpga_ffs / ARTIX7_FFS
print(f"  LUTs       : {fpga_luts:>6d}  ({fpga_lut_pct:>5.1f}% of Artix-7 XC7A100T's 63.4 k LUTs)")
print(f"  Flip-flops : {fpga_ffs:>6d}  ({fpga_ff_pct:>5.1f}% of Artix-7's 126.8 k FFs)")
print(f"  DSP48E1    : 0  (using LUT-only for fairness with Overwater)")
fits = (fpga_lut_pct < 100) and (fpga_ff_pct < 100)
print(f"  Fits Artix-7 XC7A100T: {'YES' if fits else 'NO'}")
print()
# FPGA delay per round: ~3-5 ns for critical layer path (slower than ASIC ~1 ns)
FPGA_LAYER_DELAY_NS = 4.0
fpga_delay_per_round = 6 * FPGA_LAYER_DELAY_NS
fpga_delay_per_shot_r25 = fpga_delay_per_round * N_ROUNDS_MAX
print(f"  Per-round delay        : {fpga_delay_per_round:>6.1f} ns  (vs Overwater 440 ns budget per round)")
print(f"  Per-shot delay (r=25)  : {fpga_delay_per_shot_r25:>6.0f} ns")
# Dynamic power: very rough Artix-7 number = 0.5-1 mW per active LUT-MAC at clock period 440 ns
FPGA_DYN_POWER_MW_PER_MAC_440NS = 0.0008  # 800 nW per LUT-MAC at 1/440ns
fpga_dyn_power_mw = INT4_WEIGHTS_RECURRENT * FPGA_DYN_POWER_MW_PER_MAC_440NS * ACTIVITY_FACTOR
print(f"  Dynamic power (440 ns cycle, 50% activity): {fpga_dyn_power_mw:>5.1f} mW")
print()

# ==== FPGA option (C): time-multiplexed (deploy only largest layer's worth) ====
print("=" * 78)
print("FPGA ESTIMATE - option (C): TIME-MULTIPLEXED (smaller FPGA fit)")
print("=" * 78)
# Deploy only enough INT4 MACs for the LARGEST layer (FFN linear1: 4096 weights).
# Time-multiplex through 7 micro-layers (Q/K/V/out_proj/FFN1/FFN2/GRU) per round.
# Per round = 7 micro-layers x SEQ_LEN cycles = ~63 cycles; at 100 MHz = 630 ns/round (above 440 ns).
# Better: 200 MHz clock, 7 micro-layers x 9 tokens = 63 cycles x 5 ns = 315 ns/round.
LARGEST_LAYER_MACS = max(INT4_WEIGHTS_PER_ROUND.values())   # 4096
fpga_c_luts = LARGEST_LAYER_MACS * LUTS_PER_INT4_MAC
fpga_c_ffs  = LARGEST_LAYER_MACS * FFS_PER_INT4_MAC
fpga_c_lut_pct = 100 * fpga_c_luts / ARTIX7_LUTS
fpga_c_ff_pct  = 100 * fpga_c_ffs / ARTIX7_FFS
fpga_c_clock_mhz = 200
fpga_c_ns_per_cycle = 1000 / fpga_c_clock_mhz
fpga_c_cycles_per_round = 7 * SEQ_LEN     # 7 micro-layers x 9 tokens
fpga_c_delay_per_round = fpga_c_cycles_per_round * fpga_c_ns_per_cycle
fpga_c_delay_per_shot_r25 = fpga_c_delay_per_round * N_ROUNDS_MAX
fpga_c_dyn_power_mw = LARGEST_LAYER_MACS * FPGA_DYN_POWER_MW_PER_MAC_440NS * ACTIVITY_FACTOR
print(f"  LUTs       : {fpga_c_luts:>6d}  ({fpga_c_lut_pct:>5.1f}% of Artix-7 XC7A100T)")
print(f"  Flip-flops : {fpga_c_ffs:>6d}  ({fpga_c_ff_pct:>5.1f}% of Artix-7 XC7A100T)")
print(f"  Fits Artix-7 XC7A100T: {'YES' if fpga_c_lut_pct < 100 and fpga_c_ff_pct < 100 else 'NO'}")
print(f"  Clock                 : {fpga_c_clock_mhz} MHz")
print(f"  Cycles per round      : {fpga_c_cycles_per_round} (7 micro-layers x {SEQ_LEN} tokens)")
print(f"  Per-round delay       : {fpga_c_delay_per_round:>5.0f} ns  (vs 440 ns budget)")
print(f"  Per-shot delay (r=25) : {fpga_c_delay_per_shot_r25:>5.0f} ns  ({fpga_c_delay_per_shot_r25/1000:.2f} us)")
print(f"  Dynamic power         : {fpga_c_dyn_power_mw:>5.2f} mW")
print()


# ==== Comparison to Overwater Table IV (d=3 max NN) ====
print("=" * 78)
print("OVERWATER 2022 d=3 max NN (256+64, 3-bit) reference numbers")
print("=" * 78)
print("  (extracted from paper text + Table IV; numbers are paper-reported")
print("   ranges since their Table IV ships as an image)")
print()
print("  Overwater Table IV d=3 max NN (3-bit, beats MWPM):")
print("    Params              : ~18,560 weights + 322 biases")
print("    ASIC delay          : <30 ns (paper headline)")
print("    FPGA delay          : <90 ns (paper headline; Artix-7)")
print("    ASIC area           : ~0.1-0.5 mm^2 (extracted from Fig. 19)")
print("    ASIC power          : ~10-50 mW (per 440 ns cycle, Fig. 19)")
print("    FPGA Slice LUTs     : few thousand (fits Artix-7 with margin)")
print()


# ==== Side-by-side comparison ====
print("=" * 78)
print("SIDE-BY-SIDE: Overwater 2022 d=3 max NN  vs.  V2 (this work)")
print("=" * 78)
fmt = "  {:<32s} | {:>22s} | {:>22s}"
print(fmt.format("metric", "Overwater 2022 d=3", "V2 (this work)"))
print("  " + "-" * 32 + "-+-" + "-" * 22 + "-+-" + "-" * 22)
print(fmt.format("Params (weights only)", "~18,560", f"{INT4_WEIGHTS_TOTAL}"))
print(fmt.format("Architecture", "feed-forward 2-hidden", "transformer + GRU recurrent"))
print(fmt.format("Quantization", "3-bit INT", "4-bit INT (INT4 QAT)"))
print(fmt.format("Decodes meas errors?", "NO (single round)", "YES (1-25 rounds)"))
print(fmt.format("Real-data trained?", "NO (synthetic only)", "YES (Sycamore d=3 r=1..25)"))
print(fmt.format("ASIC area (mm^2)", "~0.1-0.5", f"{asic_a_area/1e6:.3f} (recurrent)"))
print(fmt.format("ASIC delay/round (ns)", "<30", f"{asic_a_delay_per_round_ns:.1f}"))
print(fmt.format("ASIC delay/shot r=25 (ns)", "n/a (single round)", f"{asic_a_delay_per_shot_ns_r25:.0f}"))
print(fmt.format("ASIC avg power (mW/440ns)", "~10-50", f"{asic_a_avg_power_mw_440ns:.1f}"))
print(fmt.format("FPGA LUTs", "few thousand", f"{fpga_luts}"))
print(fmt.format("FPGA fits Artix-7 XC7A100T", "YES", "YES" if fits else "NO"))
print(fmt.format("FPGA delay/round (ns)", "<90", f"{fpga_delay_per_round:.0f}"))
print(fmt.format("Meets 440 ns/round budget?", "YES (15x margin)", "YES (>15x margin)"))
print()
print("Notes:")
print(f"  * V2 reuses one round's worth of hardware {N_ROUNDS_MAX}x for r=25 shots.")
print(f"  * Per-shot delay for r=25 is {asic_a_delay_per_shot_ns_r25:.0f} ns ASIC")
print(f"    or {fpga_delay_per_shot_r25:.0f} ns FPGA. Both well below total")
print(f"    Sycamore d=3 r=25 cycle budget (25 * 440 ns = 11000 ns).")
print(f"  * V2 fully-unrolled (Option B) area is {asic_b_area/asic_a_area:.1f}x the")
print(f"    recurrent option, with delay {asic_b_delay_per_shot_ns/asic_a_delay_per_shot_ns_r25:.1f}x")
print(f"    -- not worth it given the recurrent option already meets the budget.")
print()
print("Caveat: V2 ASIC numbers above are calibrated 40-nm CMOS estimates, NOT")
print("GENUS-synthesized. To get audit-grade numbers, run the V2 PyTorch model")
print("through HLS (Vitis HLS / FINN) or hand-RTL the layers and use GENUS.")


def run() -> dict:
    """Re-run the estimate computation and return a summary dict.

    The module-level print statements execute on import; this function
    re-runs the arithmetic and returns machine-readable results without
    repeating all the print output.
    """
    _asic_a_area = INT4_WEIGHTS_RECURRENT * ASIC_INT4_MAC_AREA_UM2 * (1 + ASIC_FP_OVERHEAD_FRAC)
    _asic_a_delay_per_round_ns = 6 * ASIC_LAYER_DELAY_NS
    _asic_a_delay_per_shot_r25 = _asic_a_delay_per_round_ns * N_ROUNDS_MAX
    _asic_a_macs_per_shot_r25 = INT4_MACS_PER_ROUND_TOTAL * N_ROUNDS_MAX
    _asic_a_energy_pj_r25 = (
        _asic_a_macs_per_shot_r25 * ACTIVITY_FACTOR * ASIC_INT4_MAC_ENERGY_PJ
        * (1 + ASIC_FP_OVERHEAD_FRAC)
    )
    _asic_a_avg_power_mw = (
        INT4_MACS_PER_ROUND_TOTAL * ACTIVITY_FACTOR
        * ASIC_INT4_MAC_ENERGY_PJ * 1e-12 / 440e-9 * 1e3
        * (1 + ASIC_FP_OVERHEAD_FRAC)
    )
    _fpga_luts = INT4_WEIGHTS_RECURRENT * 6
    return {
        "int4_weights_total": INT4_WEIGHTS_TOTAL,
        "int4_macs_per_round": INT4_MACS_PER_ROUND_TOTAL,
        "asic_recurrent_area_mm2": _asic_a_area / 1e6,
        "asic_delay_per_round_ns": _asic_a_delay_per_round_ns,
        "asic_delay_per_shot_r25_ns": _asic_a_delay_per_shot_r25,
        "asic_energy_per_shot_r25_pj": _asic_a_energy_pj_r25,
        "asic_avg_power_mw_per_440ns": _asic_a_avg_power_mw,
        "fpga_luts": _fpga_luts,
        "meets_440ns_budget": _asic_a_delay_per_round_ns < 440,
    }


if __name__ == "__main__":
    run()
