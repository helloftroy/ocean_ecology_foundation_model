"""Residual-phosphate test (stage 2 N, decided 2026-12-03): does adding PISCES phosphate on top of a run's
E1 still improve the probes? If the nutrient decoder put nutrient information into E1, the gain should
be smaller for N than for baseline A. Never scored against PISCES itself (circular).

Needs an evaluation with `--extra-features <pisces npz> --concat <run>/e1+pisces/po4 ...` for each run
(robust rotate and spatial). Per cell (dataset x family x window x test year; split for the spatial
file): gain = value(<run>/e1+pisces/po4) - value(<run>/e1). Then the paired difference of gains between
runs (default: each run vs the first). 95 % intervals resample whole test years.

    python scripts/residual_phosphate.py data/runs/eval_resid --runs v3_A_s1 v3_A_s2 v3_N1 v3_N3 [--add pisces/po4]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a_vs_d3 import boot  # noqa: E402
from pressure_tests import KEYS, _value  # noqa: E402


def _stat(d: pd.Series, n_boot: int) -> str:
    d = d.dropna()
    if d.empty:
        return "-"
    yrs = d.index.get_level_values("test_period").astype(str).to_numpy()
    ci = boot(d.to_numpy(), yrs, n_boot)["years"]
    return f"{d.mean():+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]"


def report(r: pd.DataFrame, runs, add: str, n_boot: int, label: str) -> None:
    r = r.copy()
    r["group"] = np.where(r["dataset"].str.startswith("edna"), "edna", r["dataset"])
    keys = ["group"] + KEYS[1:]
    w = r.pivot_table(index=keys, columns="features", values="value", aggfunc="first")
    gains = {}
    for run in runs:
        a, b = f"{run}/e1", f"{run}/e1+{add}"
        if a in w and b in w:
            gains[run] = w[b] - w[a]
    if not gains:
        print(f"{label}: no '<run>/e1+{add}' feature sets (run evaluate with --concat)")
        return
    print(f"\n== {label}: gain from adding {add} to E1 (mean over cells, 95 % years)")
    for g, _ in w.groupby(level="group"):
        print(f"  {g}")
        for run, gn in gains.items():
            x = gn.xs(g, level="group")
            print(f"    {run:22s} {_stat(x, n_boot)}  (gain > 0 in {np.mean(x.dropna() > 0):.0%} of {x.notna().sum()} cells)")
        ref = runs[0]
        for run in list(gains)[1:]:
            if ref in gains:
                d = (gains[run] - gains[ref]).xs(g, level="group")
                print(f"    gain({run}) - gain({ref}): {_stat(d, n_boot)}  (smaller in {np.mean(d.dropna() < 0):.0%} of cells)")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eval_dir")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--add", default="pisces/po4")
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args(argv)
    d = Path(args.eval_dir)
    report(_value(pd.read_csv(d / "robust_rotate.csv", dtype={"test_period": str})), args.runs, args.add,
           args.n_boot, "year rotation")
    f = d / "robust_spatial.csv"
    if f.exists():
        sp = _value(pd.read_csv(f, dtype={"test_period": str}))
        for split in ("siteout", "blockout"):
            report(sp[sp["split"] == split], args.runs, args.add, args.n_boot, split)


if __name__ == "__main__":
    main()
