"""
Aggregate multi-seed results.json (and in-progress round_metrics.csv) into Mean +/- Std tables.
Usage:
  python benchmarks/summarize_results.py --root ./experiments/batch1_aligned
"""

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from checkpoint_selection import SELECTION_METRIC, check_selection


def fmt_ms(vals):
    if not vals:
        return "-"
    if len(vals) == 1:
        return f"{vals[0]:.2f}"
    return f"{np.mean(vals):.2f} +/- {np.std(vals, ddof=1):.2f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=str, required=True)
    p.add_argument("--use_aligned", action="store_true", default=False)
    args = p.parse_args()

    root = Path(args.root)
    groups = defaultdict(list)
    in_progress = []

    for run_dir in sorted([d for d in root.iterdir() if d.is_dir()]):
        rfile = run_dir / "results.json"
        cfile = run_dir / "round_metrics.csv"
        if rfile.exists():
            with open(rfile, "r", encoding="utf-8") as f:
                data = json.load(f)
            check_selection(data.get("args", {}), data.get("rounds"), data.get("best_round"), rfile)
            afile = run_dir / "eval_aligned.json"
            if args.use_aligned and afile.exists():
                with open(afile, "r", encoding="utf-8") as af:
                    adata = json.load(af)
                if (adata.get("select_by") != SELECTION_METRIC or adata.get("best_round") != data["best_round"]
                        or adata.get("benchmarks_orig") != data.get("benchmarks")):
                    raise ValueError(f"{afile} does not match the selected checkpoint and scores")
                data["benchmarks"] = adata["benchmarks_aligned"]
            group_key = re.sub(r"_s\d+$", "", run_dir.name)
            groups[group_key].append(data)
        elif cfile.exists():
            with open(cfile, "r", encoding="utf-8") as f:
                rows = [r for r in csv.DictReader(f) if r.get("val_loss") and r.get("val_acc")]
            if rows:
                last = rows[-1]
                in_progress.append(
                    f"  [INCOMPLETE] {run_dir.name}: round={last['round']} | "
                    f"val_loss={float(last['val_loss']):.4f} | val_acc={float(last['val_acc']):.2f}% | "
                    f"up={float(last['comm_mb']):.2f} MiB | down={float(last['downlink_mb']):.2f} MiB"
                )
            else:
                in_progress.append(f"  [STARTING] {run_dir.name}: waiting for round 1...")

    if groups:
        header = (
            "| Method | Seeds | Up (MiB) | Down (MiB) | BoolQ | WinoG | ARC-e | ARC-c | "
            "CSQA | OBQA | Avg | PFL Mean | Var(sigma^2) | CrossErr | BestR |"
        )
        sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        print(header)
        print(sep)
        for gname, runs in sorted(groups.items()):
            up = [r.get("avg_comm_mb_per_client", 0.0) for r in runs]
            down = [r.get("avg_downlink_mb_per_client", r.get("avg_comm_mb_per_client", 0.0)) for r in runs]
            cerr = [r.get("avg_cross_term_err", 0.0) for r in runs]
            br = [r.get("best_round", 0) for r in runs]
            bkeys = ["boolq", "winog", "arce", "arcc", "csqa", "obqa", "avg"]
            bcols = [fmt_ms([r["benchmarks"][k] for r in runs if k in r.get("benchmarks", {})]) for k in bkeys]
            pfl_m = fmt_ms([r["pfl"]["pfl_mean_acc"] for r in runs if "pfl_mean_acc" in r.get("pfl", {})])
            pfl_v = fmt_ms([r["pfl"]["pfl_variance_sigma2"] for r in runs if "pfl_variance_sigma2" in r.get("pfl", {})])
            print(
                f"| {gname} | {len(runs)} | {fmt_ms(up)} | {fmt_ms(down)} | "
                + " | ".join(bcols)
                + f" | {pfl_m} | {pfl_v} | {np.mean(cerr):.4f} | {np.mean(br):.1f} |"
            )
    else:
        print(f"No completed results.json yet under {root}")

    if in_progress:
        print("\nIn-progress runs:")
        for line in in_progress:
            print(line)


if __name__ == "__main__":
    main()
