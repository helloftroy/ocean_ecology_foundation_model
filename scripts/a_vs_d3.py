"""A vs D3 on eDNA (decision 2.11): share of family x test-year cells where D3 >= A, and paired bootstrap
intervals on the mean A - D3 difference, from robust_rotate.csv (evaluate --steps robust --robust rotate).

A cell is one eDNA dataset (16S / 18S) x target family x window x held-out test year; its value is the
family median test R^2 (sequencing covariates on, PACE visible: the robust step's headline setting).
Two intervals on the mean A - D3 over cells:
  cells   resample cells (the plan as stated; treats cells as independent)
  years   resample whole test years (all cells of one year together): families of one year share
          cruises and conditions, so this is the honest interval; with 5 years it is coarse.
Rule (user, 2026-11-28): D3 wins roughly half or more of the cells -> tied on eDNA -> D3 (it wins
silicate, coarse communities, the amplitude test and stage-2 fit). A wins clearly (>= 70 % of cells,
interval excluding 0) -> A is the better eDNA model.

    python scripts/a_vs_d3.py path/to/robust_rotate.csv [--a stage1_A/e1] [--b stage1_D3/e1] [--n-boot 10000]
    python scripts/a_vs_d3.py path/to/robust_spatial.csv --split siteout --b stage1_D5/e1   (held-out sites)
    python scripts/a_vs_d3.py path/to/robust_spatial.csv --split siteout --datasets sfer ...   (SFER; the
          verdict lines use the eDNA rule's wording, read them as the share and interval only)
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd


def cells(r: pd.DataFrame, a: str, b: str, datasets=("edna",)) -> pd.DataFrame:
    r = r[r["dataset"].str.startswith(tuple(datasets)) & r["features"].isin([a, b])]
    if "covariates" in r and (r["covariates"] == "seq").any():
        r = r[r["covariates"] == "seq"]
    w = r.pivot_table(index=["dataset", "family", "window", "test_period"], columns="features",
                      values="r2_median", aggfunc="first").dropna(subset=[a, b]).reset_index()
    w["d"] = w[a] - w[b]
    return w


def boot(d: np.ndarray, years: np.ndarray, n: int, seed: int = 20261128) -> dict:
    rng = np.random.default_rng(seed)
    c = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    uy = np.unique(years)
    by = [d[years == y] for y in uy]
    yb = np.empty(n)
    for k in range(n):
        pick = rng.integers(0, len(uy), len(uy))
        yb[k] = np.concatenate([by[i] for i in pick]).mean()
    q = lambda x: (float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975)))  # noqa: E731
    return {"cells": q(c), "years": q(yb)}


def report(w: pd.DataFrame, label: str, a: str, b: str, n_boot: int) -> dict:
    d = w["d"].to_numpy()
    share = float((w[b] >= w[a]).mean())
    ci = boot(d, w["test_period"].astype(str).to_numpy(), n_boot)
    print(f"{label:28s} cells {len(w):4d}  {b} >= {a}: {share:6.1%}  mean a-b {d.mean():+.4f}  "
          f"95% cells [{ci['cells'][0]:+.4f}, {ci['cells'][1]:+.4f}]  years [{ci['years'][0]:+.4f}, {ci['years'][1]:+.4f}]")
    return {"label": label, "n": len(w), "share_b_ge_a": share, "mean_a_minus_b": float(d.mean()),
            "ci_cells": ci["cells"], "ci_years": ci["years"]}


def verdict(s: dict, a: str = "A", b: str = "D3") -> str:
    a_share = 1 - s["share_b_ge_a"]
    if s["share_b_ge_a"] >= 0.45:
        return f"tied on eDNA ({b} wins ~half or more) -> {b} by the rule"
    excl = s["ci_years"][0] > 0
    if a_share >= 0.70 and excl:
        return f"{a} wins clearly (>= 70 %, year interval excludes 0) -> {a} is the better eDNA model"
    return (f"between the two cases: {a} wins {a_share:.0%} of cells, year interval "
            f"{'excludes' if excl else 'includes'} 0 -> not covered by the rule; your call")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rotate_csv")
    ap.add_argument("--a", default="stage1_A/e1")
    ap.add_argument("--b", default="stage1_D3/e1")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--datasets", nargs="+", default=["edna"],
                    help="dataset prefixes (default edna; e.g. sfer for nutrients and Chl)")
    ap.add_argument("--split", default=None, help="for robust_spatial.csv: randfold | siteout | blockout")
    args = ap.parse_args(argv)
    r = pd.read_csv(args.rotate_csv, dtype={"test_period": str})
    if "split" in r:
        if args.split is None:
            raise SystemExit(f"{args.rotate_csv} has splits {sorted(r['split'].unique())}: pass --split")
        r = r[r["split"] == args.split]
        print(f"split: {args.split}")
    w = cells(r, args.a, args.b, args.datasets)
    if w.empty:
        raise SystemExit(f"no {'/'.join(args.datasets)} cells with both {args.a} and {args.b}")
    print(f"a = {args.a}, b = {args.b}")
    print(f"test years: {sorted(w['test_period'].unique())}; windows: {sorted(w['window'].unique())}")
    out = [report(w, "all windows, both markers", args.a, args.b, args.n_boot)]
    for win, g in w.groupby("window"):
        out.append(report(g, f"{win}, both markers", args.a, args.b, args.n_boot))
    for (ds, win), g in w.groupby(["dataset", "window"]):
        report(g, f"{ds} {win}", args.a, args.b, args.n_boot)
    print(f"\nPer family (mean a-b over years and windows; cells b >= a):")
    f = w.groupby(["dataset", "family"]).agg(mean_a_minus_b=("d", "mean"), b_ge_a=("d", lambda x: int((x <= 0).sum())),
                                             cells=("d", "size"))
    print(f.round(4).to_string())
    print("\nVerdict (rule of 2026-11-28; causal is the headline window, all windows pooled repeat the same years):")
    for s in [out[0]] + [o for o in out if o["label"].startswith("causal")]:
        print(f"  {s['label']}: {verdict(s, args.a, args.b)}")


if __name__ == "__main__":
    main()
