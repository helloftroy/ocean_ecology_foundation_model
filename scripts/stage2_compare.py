"""Stage 2 comparisons from one evaluation's robust CSVs: paired differences between feature sets per
split, dataset and window, with 95 % intervals that resample whole test years (as scripts/a_vs_d3.py).

A cell is dataset x family x window x test year (x split); its value is the family median test R^2
(sequencing covariates on where the dataset has them). For SFER, the families are the measured
variables (po4, no3, si, chl), reported one by one as well.

    python scripts/stage2_compare.py ../eval_results/stage2_n1 \
        --pair v3_N1/e1:v3_A_s1/e1 --pair v3_A_s1/e1+physics/all:v3_A_s1/e1 --pair v3_A_s1/e1:site_season

Each pair is "a:b"; the table reports a - b (positive = a better), the share of cells where a > b, and
the year-resampled interval. Splits: rotate (held-out years), randfold, siteout, blockout.
Writes <eval_dir>/stage2_compare.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def year_ci(d: np.ndarray, years: np.ndarray, n: int, seed: int = 20261208) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    uy = np.unique(years)
    by = [d[years == y] for y in uy]
    out = np.empty(n)
    for k in range(n):
        pick = rng.integers(0, len(uy), len(uy))
        out[k] = np.concatenate([by[i] for i in pick]).mean()
    return float(np.quantile(out, 0.025)), float(np.quantile(out, 0.975))


def load(eval_dir: Path) -> pd.DataFrame:
    rot = pd.read_csv(eval_dir / "robust_rotate.csv").assign(split="rotate")
    frames = [rot]
    if (eval_dir / "robust_spatial.csv").exists():
        frames.append(pd.read_csv(eval_dir / "robust_spatial.csv"))
    r = pd.concat(frames, ignore_index=True)
    # sequencing covariates on where a dataset has them (eDNA), else none
    has_seq = r.groupby("dataset")["covariates"].transform(lambda c: (c == "seq").any())
    return r[(~has_seq & (r["covariates"] == "none")) | (has_seq & (r["covariates"] == "seq"))]


def compare(r: pd.DataFrame, a: str, b: str, n_boot: int) -> list[dict]:
    rows = []
    r = r[r["features"].isin([a, b])]
    w = r.pivot_table(index=["split", "dataset", "family", "window", "test_period"], columns="features",
                      values="r2_median", aggfunc="first").dropna(subset=[a, b]).reset_index()
    w["d"] = w[a] - w[b]
    w["group"] = np.where(w["dataset"].str.startswith("edna"), "edna",
                          np.where(w["dataset"].str.startswith("fish"), "fish", w["dataset"]))
    keys = [("group", None)] + [("dataset", None)] + [("sfer_var", None)]
    for split, ws in w.groupby("split"):
        for window, ww in ws.groupby("window"):
            subsets = [(g, ww[ww["group"] == g]) for g in sorted(ww["group"].unique())]
            subsets += [(d, ww[ww["dataset"] == d]) for d in sorted(ww["dataset"].unique())
                        if d.startswith("edna") or d.startswith("fish")]
            subsets += [(f"sfer:{f}", ww[(ww["dataset"] == "sfer") & (ww["family"] == f)])
                        for f in sorted(ww.loc[ww["dataset"] == "sfer", "family"].unique())]
            for label, s in subsets:
                if s.empty:
                    continue
                d = s["d"].to_numpy()
                lo, hi = year_ci(d, s["test_period"].astype(str).to_numpy(), n_boot)
                rows.append({"a": a, "b": b, "split": split, "window": window, "set": label, "cells": len(s),
                             "years": s["test_period"].nunique(), "mean_a": float(s[a].mean()),
                             "mean_b": float(s[b].mean()), "a_minus_b": float(d.mean()),
                             "ci_lo": lo, "ci_hi": hi, "share_a_gt_b": float((d > 0).mean())})
    del keys
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eval_dir")
    ap.add_argument("--pair", action="append", required=True, help="a:b, reports a - b")
    ap.add_argument("--windows", nargs="+", default=["causal"])
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args(argv)
    ed = Path(args.eval_dir)
    r = load(ed)
    r = r[r["window"].isin(args.windows)]
    out = []
    for p in args.pair:
        a, b = p.rsplit(":", 1)
        out += compare(r, a, b, args.n_boot)
    df = pd.DataFrame(out)
    order = {"rotate": 0, "randfold": 1, "siteout": 2, "blockout": 3}
    df = df.sort_values(["a", "b", "window", "set", "split"], key=lambda c: c.map(order) if c.name == "split" else c)
    df.to_csv(ed / "stage2_compare.csv", index=False)
    pd.set_option("display.width", 200)
    for (a, b, window), g in df.groupby(["a", "b", "window"], sort=False):
        print(f"\n### {a}  minus  {b}   ({window})")
        t = g.assign(ci=g.apply(lambda x: f"[{x.ci_lo:+.3f}, {x.ci_hi:+.3f}]", axis=1))
        print(t[["set", "split", "cells", "mean_a", "mean_b", "a_minus_b", "ci", "share_a_gt_b"]]
              .to_string(index=False, float_format=lambda v: f"{v:+.3f}" if abs(v) < 10 else f"{v:.0f}"))


if __name__ == "__main__":
    main()
