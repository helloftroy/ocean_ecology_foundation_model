"""Pressure tests of the eDNA probes (2026-11-30), from evaluate --steps robust --robust rotate spatial.

(3) Where-and-when baseline. Embeddings vs probes on location and season only (no imagery):
      meta         lat, lon, sin/cos day of year (linear)
      meta_rff     random Fourier features of the same (smooth nonlinear where x when)
      site_season  one-hot station + month + station x seasonal cycle (memorises repeated stations)
    Per cell (dataset x family x window x test year, robust_rotate.csv): embedding - best baseline
    in that cell. Share of cells the embedding wins, mean difference, 95 % intervals resampling whole
    test years.
(4) Repeated-station leakage (robust_spatial.csv). Same test years and test sets as the rotation, each
    test sample predicted by a probe that saw neither its year nor its site fold:
      randfold (control, sites shared) / siteout (stations held out) / blockout (0.5 degree blocks).
    Site effect = randfold - siteout (and - blockout) per feature set, with year intervals. A large drop
    for the embeddings means the probes recognise sites; site_season's drop shows what pure site
    memorisation looks like. Also repeats (3) under siteout and blockout.

    python scripts/pressure_tests.py data/runs/eval_stage1_6 [--features stage1_A/e1 stage1_D5/e1 ...]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a_vs_d3 import boot  # noqa: E402

BASELINES = ["meta", "meta_rff", "site_season"]
KEYS = ["dataset", "family", "window", "test_period"]


def _value(r: pd.DataFrame) -> pd.DataFrame:
    r = r.copy()
    r["value"] = r["r2_median"].where(r["r2_median"].notna(), r["auc_mean"])
    if "covariates" in r and (r["covariates"] == "seq").any():
        r = r[(r["covariates"] == "seq") | ~r["dataset"].str.startswith("edna")]
    return r


def _stat(d: np.ndarray, years: np.ndarray, n_boot: int) -> str:
    ci = boot(d, years, n_boot)["years"]
    return f"{d.mean():+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]"


def baseline_test(r: pd.DataFrame, feats, n_boot: int, label: str, datasets) -> None:
    w = r[r["dataset"].str.startswith(datasets)].pivot_table(index=KEYS, columns="features", values="value",
                                                             aggfunc="first")
    base = [b for b in BASELINES if b in w]
    if not base:
        print(f"  ({label}: no baseline feature sets: rerun the robust step with this code version)")
        return
    w["best_baseline"] = w[base].max(axis=1)
    w["which"] = w[base].idxmax(axis=1)
    print(f"\n{label}: embedding - best where-and-when baseline per cell (mean over cells, 95 % years)")
    print(f"  best baseline is: {w['which'].value_counts().to_dict()}")
    print("  mean value per feature set (cells pooled):")
    print("   " + "  ".join(f"{c} {w[c].mean():.3f}" for c in base + [f for f in feats if f in w]))
    for scope, g in [("all", w)] + list(w.groupby(level=["dataset", "window"])):
        if scope != "all" and scope[1] != "causal":
            continue
        name = "all cells" if scope == "all" else f"{scope[0]} causal"
        yrs = g.index.get_level_values("test_period").astype(str).to_numpy()
        parts = []
        for f in feats:
            if f not in g:
                continue
            d = (g[f] - g["best_baseline"]).to_numpy()
            ok = np.isfinite(d)
            parts.append(f"{f}: wins {np.mean(d[ok] > 0):5.1%}, {_stat(d[ok], yrs[ok], n_boot)}")
        print(f"  {name:20s} ({len(g)} cells)\n    " + "\n    ".join(parts))


def leakage_test(sp: pd.DataFrame, feats, n_boot: int) -> None:
    w = sp.pivot_table(index=KEYS + ["features"], columns="split", values="value", aggfunc="first").reset_index()
    print("\n(4) Repeated-station leakage: mean value per split (cells pooled over windows and years), and the drop "
          "from randfold (95 % years)")
    tr = sp.drop_duplicates(["split", "dataset", "window", "test_period"])
    if "test_station_in_training" in tr:
        print("  share of test samples whose station is in the probe's training set: " +
              ", ".join(f"{k} {v:.2f}" for k, v in tr.groupby("split")["test_station_in_training"].mean().items()))
    for ds, g in w.groupby("dataset"):
        print(f"  {ds}")
        for f in BASELINES + list(feats):
            h = g[g["features"] == f]
            if h.empty:
                continue
            yrs = h["test_period"].astype(str).to_numpy()
            line = "  ".join(f"{s} {h[s].mean():.3f}" for s in ("randfold", "siteout", "blockout") if s in h)
            drops = []
            for s in ("siteout", "blockout"):
                if s in h and "randfold" in h:
                    d = (h["randfold"] - h[s]).to_numpy()
                    ok = np.isfinite(d)
                    base = np.nanmean(h["randfold"])
                    rel = f" ({np.nanmean(d) / base:.0%} of randfold)" if base > 0.05 else ""
                    drops.append(f"drop to {s} {_stat(d[ok], yrs[ok], n_boot)}{rel}")
            print(f"    {f:16s} {line}\n    {'':16s} " + "; ".join(drops))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eval_dir")
    ap.add_argument("--features", nargs="+", default=None, help="embeddings to test (default: every */e1)")
    ap.add_argument("--datasets", nargs="+", default=["edna"], help="dataset prefixes for (3)")
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args(argv)
    d = Path(args.eval_dir)
    r = _value(pd.read_csv(d / "robust_rotate.csv", dtype={"test_period": str}))
    feats = args.features or sorted(f for f in r["features"].unique() if f.endswith("/e1"))
    print(f"embeddings: {feats}")
    baseline_test(r, feats, args.n_boot, "(3) Test-year rotation", tuple(args.datasets))
    f = d / "robust_spatial.csv"
    if not f.exists():
        print(f"\nno {f.name}: run --robust spatial")
        return
    sp = _value(pd.read_csv(f, dtype={"test_period": str}))
    leakage_test(sp, feats, args.n_boot)
    for split in ("siteout", "blockout"):
        baseline_test(sp[sp["split"] == split], feats, args.n_boot, f"(3) under {split}", tuple(args.datasets))


if __name__ == "__main__":
    main()
