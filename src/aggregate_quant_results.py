#!/usr/bin/env python3
"""Walk artifacts/, find every int{N}_quant_results.json, and emit a single
CSV summarising the (folder, run, precision) -> (LER, params, KB) Pareto.

Usage:
  python src/aggregate_quant_results.py --root artifacts --out artifacts/quant_summary.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="artifacts")
    ap.add_argument("--out", default="artifacts/quant_summary.csv")
    args = ap.parse_args()

    root = Path(args.root)
    files = sorted(root.glob("surface_code_bX_d3_r*_center_3_5/*/int*_quant_results.json"))
    if not files:
        print("No quant result JSONs found.", file=sys.stderr)
        return 1

    rows = []
    for f in files:
        with open(f) as fh:
            d = json.load(fh)
        # extract precision from filename
        m = re.match(r"int(\d+)_quant_results\.json", f.name)
        bits = int(m.group(1)) if m else 0
        # extract folder + run
        rel = f.relative_to(root)
        folder = rel.parts[0]
        run = rel.parts[1]
        # extract r and size
        rmatch = re.search(r"_r(\d+)_", folder)
        r = int(rmatch.group(1)) if rmatch else None
        # tag size from run name
        if "_tiny" in run:    size_tag = "TINY"
        elif "_small" in run: size_tag = "SMALL"
        elif "_med" in run:   size_tag = "MED"
        elif "_big" in run:   size_tag = "BIG"
        elif run == "rsd_full":  size_tag = "BIG"   # cold-start BIG (d_model=128)
        else:                 size_tag = "?"
        # cold-start vs pretrain
        if "pretrain" in run:
            mode = "pretrain"
        else:
            mode = "cold-start"
        rows.append({
            "folder": folder,
            "r": r,
            "size": size_tag,
            "mode": mode,
            "run": run,
            "bits": bits,
            "params": d.get("parameters"),
            "fp32_ler": d.get("fp32_test_ler"),
            "qN_ler": d.get("int8_test_ler"),
            "delta_abs": d.get("delta_abs"),
            "delta_rel_pct": d.get("delta_rel_pct"),
            "fp32_kb": d.get("fp32_weight_kb"),
            "qN_kb_est": d.get("int8_weight_kb_estimate"),
            "n_disagreement": d.get("n_disagreement"),
            "n_test": d.get("n_test_shots"),
            "verdict": d.get("verdict"),
        })

    # write CSV (sorted)
    rows.sort(key=lambda x: (x["r"] or 0, x["mode"], x["size"], x["bits"]))
    out = Path(args.out)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"Wrote {len(rows)} rows to {out}")

    # quick textual summary by (mode, r, size, bits)
    print()
    print(f"{'r':>3} {'mode':<10} {'size':<6} {'bits':>4} "
          f"{'params':>8} {'fp32_LER':>10} {'qN_LER':>10} "
          f"{'delta_abs':>10} {'delta_%':>8} {'kb_est':>7}")
    print('-' * 92)
    for row in rows:
        params = row.get("params") or 0
        fp = row.get("fp32_ler"); qn = row.get("qN_ler")
        da = row.get("delta_abs"); dp = row.get("delta_rel_pct")
        kb = row.get("qN_kb_est") or 0
        print(f"{row['r']!s:>3} {row['mode']:<10} {row['size']:<6} {row['bits']:>4} "
              f"{params:>8d} "
              f"{(fp if fp is not None else float('nan')):>10.5f} "
              f"{(qn if qn is not None else float('nan')):>10.5f} "
              f"{(da if da is not None else float('nan')):>+10.5f} "
              f"{(dp if dp is not None else float('nan')):>+7.2f}% "
              f"{kb:>6.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
