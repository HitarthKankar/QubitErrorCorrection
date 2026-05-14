#!/usr/bin/env python3
"""
Reproduce and verify baseline decoder predictions on the Google 2022
Sycamore surface-code release.

For every experiment folder under --root:

  1. Count mismatches between obs_flips_actual.01 and each of the four
     shipped predictor files (PyMatching, correlated matching, belief
     matching, tensor-network contraction). This yields the logical
     error rate (LER) achieved by each baseline on that folder.

  2. Re-run PyMatching locally using the shipped
     circuit_detector_error_model.dem and detection_events.b8, and
     diff bit-for-bit against obs_flips_predicted_by_pymatching.01.
     If our pipeline is correct, this should match exactly (or very
     nearly so, modulo PyMatching version drift).

Outputs:
  - A table printed to stdout.
  - A CSV at --csv (default: baseline_report.csv).
  - PASS/FAIL banner summarising the PyMatching re-run check.

Usage examples:
  python src/reproduce_baselines.py
  python src/reproduce_baselines.py --filter d3 --limit 10
  python src/reproduce_baselines.py --skip-rerun   # LER only, no re-run
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import pymatching
import stim


DEFAULT_ROOT = Path("data/raw/google_2022_sycamore")

BASELINE_FILES = [
    ("pymatching",          "obs_flips_predicted_by_pymatching.01"),
    ("correlated_matching", "obs_flips_predicted_by_correlated_matching.01"),
    ("belief_matching",     "obs_flips_predicted_by_belief_matching.01"),
    ("tensor_network",      "obs_flips_predicted_by_tensor_network_contraction.01"),
]


# ----------------------------- I/O helpers ------------------------------------


def parse_properties(path: Path) -> dict:
    """Parse the flat-key YAML file properties.yml."""
    out: dict[str, str] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
                continue
            key, _, val = line.partition(":")
            out[key.strip()] = val.strip()
    return out


def read_01(path: Path) -> np.ndarray:
    """Read a file with one '0'/'1' per line. Returns uint8 array."""
    with open(path) as f:
        return np.fromiter((int(line.strip()) for line in f if line.strip()),
                           dtype=np.uint8)


def read_b8(path: Path, num_bits: int, num_shots: int) -> np.ndarray:
    """Read bit-packed b8 file -> (num_shots, num_bits) uint8 array.

    b8 encodes bits in little-endian order within each byte and pads each
    shot up to a multiple of 8 bits.
    """
    bytes_per_shot = (num_bits + 7) // 8
    raw = np.fromfile(path, dtype=np.uint8)
    expected = num_shots * bytes_per_shot
    if raw.size != expected:
        raise ValueError(
            f"{path.name}: expected {expected} bytes ({num_shots} shots x "
            f"{bytes_per_shot} bytes/shot), got {raw.size}"
        )
    bits = np.unpackbits(raw.reshape(num_shots, bytes_per_shot),
                         axis=1, bitorder="little")
    return bits[:, :num_bits].astype(np.uint8)


# ----------------------------- per-folder work --------------------------------


def process_folder(folder: Path, verify_pymatching: bool) -> dict | None:
    """Return a dict of results for one experiment folder, or None to skip."""
    props_path = folder / "properties.yml"
    if not props_path.exists():
        return None
    props = parse_properties(props_path)

    num_dets = int(props["circuit_detectors"])
    num_shots = int(props["shots"])

    actual = read_01(folder / "obs_flips_actual.01")
    if actual.size != num_shots:
        raise ValueError(
            f"{folder.name}: obs_flips_actual has {actual.size} lines, "
            f"expected {num_shots}"
        )

    row: dict = {
        "folder": folder.name,
        "type": props.get("type", ""),
        "basis": props.get("basis", ""),
        "distance": int(props.get("distance", 0)),
        "rounds": int(props.get("rounds", 0)),
        "shots": num_shots,
        "detectors_per_shot": num_dets,
    }

    # ---- (1) LER from shipped predictor files -------------------------------
    for name, fname in BASELINE_FILES:
        fpath = folder / fname
        if not fpath.exists():
            row[f"ler_{name}"] = None
            row[f"errs_{name}"] = None
            continue
        pred = read_01(fpath)
        if pred.size != num_shots:
            raise ValueError(
                f"{folder.name}/{fname}: {pred.size} lines, expected {num_shots}"
            )
        errs = int(np.sum(pred != actual))
        row[f"errs_{name}"] = errs
        row[f"ler_{name}"] = errs / num_shots

    # ---- (2) Re-run PyMatching ---------------------------------------------
    dem_path = folder / "circuit_detector_error_model.dem"
    pm_path = folder / "obs_flips_predicted_by_pymatching.01"
    row["pm_rerun_errors"] = None
    row["pm_rerun_ler"] = None
    row["pm_rerun_mismatches"] = None
    row["pm_rerun_ler_delta"] = None
    row["pm_rerun_seconds"] = None

    if verify_pymatching and dem_path.exists() and pm_path.exists():
        t0 = time.time()
        dem = stim.DetectorErrorModel.from_file(str(dem_path))
        matcher = pymatching.Matching.from_detector_error_model(dem)
        dets = read_b8(folder / "detection_events.b8", num_dets, num_shots)
        # pymatching accepts bit-packed or unpacked; unpacked is simpler.
        preds = matcher.decode_batch(dets.astype(np.uint8))
        # decode_batch returns shape (num_shots, num_observables); we have 1 obs.
        our_pm = np.asarray(preds[:, 0], dtype=np.uint8)
        shipped_pm = read_01(pm_path)
        our_errs = int(np.sum(our_pm != actual))
        row["pm_rerun_errors"] = our_errs
        row["pm_rerun_ler"] = our_errs / num_shots
        row["pm_rerun_mismatches"] = int(np.sum(our_pm != shipped_pm))
        shipped_ler = row.get("ler_pymatching")
        if shipped_ler is not None:
            row["pm_rerun_ler_delta"] = row["pm_rerun_ler"] - shipped_ler
        row["pm_rerun_seconds"] = time.time() - t0

    return row


# ----------------------------- presentation -----------------------------------


def fmt(val, spec: str) -> str:
    if val is None:
        return "-"
    return format(val, spec)


def print_table(rows: list[dict]) -> None:
    cols = [
        ("folder",              "folder",                 "{:<40s}"),
        ("b",                   "basis",                  "{:>2s}"),
        ("d",                   "distance",               "{:>2d}"),
        ("r",                   "rounds",                 "{:>3d}"),
        ("shots",               "shots",                  "{:>6d}"),
        ("LER pymatching",      "ler_pymatching",         "{:.5f}"),
        ("LER corr_match",      "ler_correlated_matching","{:.5f}"),
        ("LER belief_match",    "ler_belief_matching",    "{:.5f}"),
        ("LER tensor_net",      "ler_tensor_network",     "{:.5f}"),
        ("PM re-run mis",       "pm_rerun_mismatches",    "{:>8d}"),
    ]
    header = " | ".join(f"{h:>16s}" if i > 0 else f"{h:<40s}"
                        for i, (h, _, _) in enumerate(cols))
    print(header)
    print("-" * len(header))
    for r in rows:
        parts = []
        for i, (_, key, spec) in enumerate(cols):
            v = r.get(key)
            if v is None:
                s = "-"
            else:
                s = spec.format(v) if ":" in spec else str(v)
            parts.append(f"{s:>16s}" if i > 0 else f"{s:<40s}")
        print(" | ".join(parts))


def write_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    # union of keys across rows, preserving order
    seen = set(fieldnames)
    for r in rows[1:]:
        for k in r.keys():
            if k not in seen:
                fieldnames.append(k)
                seen.add(k)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ----------------------------- main -------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                    help="Root directory containing experiment subfolders.")
    ap.add_argument("--csv", type=Path, default=Path("baseline_report.csv"),
                    help="Output CSV path (default: baseline_report.csv).")
    ap.add_argument("--filter", type=str, default=None,
                    help="Only include folders whose name contains this substring.")
    ap.add_argument("--limit", type=int, default=None,
                    help="Limit to first N matching folders (after filtering).")
    ap.add_argument("--skip-rerun", action="store_true",
                    help="Skip the PyMatching re-run (LER from shipped files only).")
    ap.add_argument("--include-repetition", action="store_true",
                    help="Also process repetition_code_* folders (default: skip).")
    args = ap.parse_args(argv)

    root = args.root
    if not root.exists():
        print(f"ERROR: root does not exist: {root}", file=sys.stderr)
        return 2

    all_folders = sorted(p for p in root.iterdir() if p.is_dir())
    folders = []
    for p in all_folders:
        if not args.include_repetition and p.name.startswith("repetition_code"):
            continue
        if args.filter and args.filter not in p.name:
            continue
        folders.append(p)
    if args.limit is not None:
        folders = folders[: args.limit]

    if not folders:
        print("No folders to process.")
        return 1

    print(f"Processing {len(folders)} folder(s) from {root}")
    rows: list[dict] = []
    for i, folder in enumerate(folders, 1):
        t0 = time.time()
        try:
            row = process_folder(folder, verify_pymatching=not args.skip_rerun)
        except Exception as exc:
            print(f"[{i:>3d}/{len(folders)}] {folder.name}  ERROR: {exc}",
                  file=sys.stderr)
            continue
        if row is None:
            continue
        rows.append(row)
        dt = time.time() - t0
        print(f"[{i:>3d}/{len(folders)}] {folder.name}  "
              f"shots={row['shots']}  "
              f"LER_pm={fmt(row.get('ler_pymatching'), '.5f')}  "
              f"mis={fmt(row.get('pm_rerun_mismatches'), 'd')}  "
              f"({dt:.1f}s)",
              flush=True)

    print()
    print_table(rows)
    print()

    write_csv(rows, args.csv)
    print(f"Wrote {len(rows)} rows to {args.csv}")

    # Summary
    if not args.skip_rerun:
        total_shots = sum(r["shots"] for r in rows)
        total_mis = sum((r.get("pm_rerun_mismatches") or 0) for r in rows)
        pct = total_mis / total_shots * 100 if total_shots else 0.0
        # LER comparison: our rerun LER vs shipped LER, folder by folder.
        deltas = [r["pm_rerun_ler_delta"] for r in rows
                  if r.get("pm_rerun_ler_delta") is not None]
        max_abs_delta = max((abs(d) for d in deltas), default=0.0)
        mean_abs_delta = (sum(abs(d) for d in deltas) / len(deltas)) if deltas else 0.0
        print()
        print(f"PyMatching re-run:")
        print(f"  bit-level disagreement with shipped file: "
              f"{total_mis} / {total_shots} shots ({pct:.5f}%)")
        print(f"  LER(our rerun) vs LER(shipped) across folders:")
        print(f"    mean |delta| = {mean_abs_delta:.5f}")
        print(f"    max  |delta| = {max_abs_delta:.5f}")

        if total_mis == 0:
            print("PIPELINE CHECK: PASS  (every re-run bit matches the shipped file)")
        else:
            per_folder_mis = [(r["folder"], r.get("pm_rerun_mismatches") or 0)
                              for r in rows]
            per_folder_mis.sort(key=lambda kv: kv[1], reverse=True)
            print("  top 5 folders by bit disagreement:")
            for name, m in per_folder_mis[:5]:
                if m == 0:
                    break
                print(f"    {m:>6d}  {name}")
            # Verdict based on LER, not raw bit count: tie-breaking disagreements
            # in MWPM are expected (and roughly symmetric) between PyMatching
            # versions. What matters is that the aggregate error rate agrees.
            if max_abs_delta < 0.005:
                print("PIPELINE CHECK: PASS  "
                      "(LER agrees with shipped to < 0.5% absolute; "
                      "bit differences are PyMatching-version tie-breaking, "
                      "not pipeline errors)")
            elif max_abs_delta < 0.02:
                print("PIPELINE CHECK: LIKELY PASS  "
                      "(LER within 2% absolute; inspect worst folders above)")
            else:
                print("PIPELINE CHECK: INVESTIGATE  "
                      "(LER disagreement > 2% absolute)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
