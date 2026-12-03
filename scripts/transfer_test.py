"""MODIS-only transfer (2026-12-03), from evaluate --steps robust --robust transfer (robust_transfer.csv).

Does an embedding still work when only MODIS-Aqua is in the context (historical use), and does a probe
trained on all-sensor embeddings still apply? Per cell (split x dataset x family x window x test year):
  all_all      probe trained and applied on all-sensor embeddings
  all_modis    probe trained on all-sensor embeddings, applied to MODIS-only embeddings
  modis_modis  probe trained and applied on MODIS-only embeddings
  shift cost = modis_modis - all_modis   (the sensor shift: probe meets embeddings unlike its training)
  info cost  = all_all - modis_modis     (what the other sensors add)
  total      = all_all - all_modis
Then the model comparison under each setting (default A - D5): does A's lead survive MODIS-only input?
Means over cells; 95 % intervals resample whole test years (scripts/a_vs_d3.boot).

    python scripts/transfer_test.py data/runs/eval_stage1_7 [--a stage1_A/e1] [--b stage1_D5/e1]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a_vs_d3 import boot  # noqa: E402

KEYS = ["split", "group", "family", "window", "test_period"]


def _stat(d: pd.Series, n_boot: int) -> str:
    d = d.dropna()
    if d.empty:
        return "-"
    yrs = d.index.get_level_values("test_period").astype(str).to_numpy()
    ci = boot(d.to_numpy(), yrs, n_boot)["years"]
    return f"{d.mean():+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eval_dir")
    ap.add_argument("--a", default="stage1_A/e1")
    ap.add_argument("--b", default="stage1_D5/e1")
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args(argv)
    t = pd.read_csv(Path(args.eval_dir) / "robust_transfer.csv", dtype={"test_period": str})
    t["value"] = t["r2_median"].where(t["r2_median"].notna(), t["auc_mean"])
    if "covariates" in t and (t["covariates"] == "seq").any():
        t = t[(t["covariates"] == "seq") | ~t["dataset"].str.startswith("edna")]
    t["group"] = np.where(t["dataset"].str.startswith("edna"), "edna", t["dataset"])
    feats = sorted(t["features"].unique(), key=lambda f: (f == "raw", "+" in f, f))
    print(f"feature sets: {feats}")
    print("samples with both embeddings (per dataset, window):")
    print("  " + ", ".join(f"{d}/{w} {int(n)}" for (d, w), n in
                           (t.groupby(["dataset", "window", "test_period"])["n_test"].first()
                            .groupby(level=[0, 1]).sum()).items()))
    w = t.pivot_table(index=KEYS, columns=["features", "setting"], values="value", aggfunc="mean")
    for (split, group), g in w.groupby(level=["split", "group"]):
        print(f"\n== {split} / {group} ({len(g)} cells)")
        print(f"  {'features':28s} {'all_all':>8s} {'all_modis':>9s} {'modis_modis':>11s}   shift cost (modis_modis - all_modis)"
              f"   info cost (all_all - modis_modis)")
        for f in feats:
            if (f, "all_all") not in g:
                continue
            m = {s: g[(f, s)] for s in ("all_all", "all_modis", "modis_modis")}
            print(f"  {f:28s} {m['all_all'].mean():8.3f} {m['all_modis'].mean():9.3f} {m['modis_modis'].mean():11.3f}   "
                  f"{_stat(m['modis_modis'] - m['all_modis'], args.n_boot):34s}   "
                  f"{_stat(m['all_all'] - m['modis_modis'], args.n_boot)}")
        if (args.a, "all_all") in g and (args.b, "all_all") in g:
            print(f"  {args.a} - {args.b}:")
            for s in ("all_all", "all_modis", "modis_modis"):
                d = g[(args.a, s)] - g[(args.b, s)]
                print(f"    {s:12s} {_stat(d, args.n_boot)}  ({args.b} >= {args.a} in {np.mean(d.dropna() <= 0):.0%} of cells)")
        if group == "edna" and split == "siteout":
            print("  per family, all_modis (mean over years and windows):")
            fam = g.groupby(level="family").mean()
            cols = [c for c in fam.columns if c[1] == "all_modis" and c[0] != "raw"]
            print("    " + fam[cols].round(3).rename(columns=lambda c: c).to_string().replace("\n", "\n    "))


if __name__ == "__main__":
    main()
