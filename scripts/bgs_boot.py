"""Bio-GO-SHIP: paired differences between two scored feature sets, with 95 % intervals that resample whole
cruises (the unit of the leave-one-cruise-out protocol). Reads the bundle's eval_<name>/predictions_<target>.npz
written by benchmark_eval.run (diagnose / paired runs) for both sets, on their common tiles.

Statistic per set and target: 1 - SS(residual) / SS(observed after the technical adjustment, centred), i.e.
the share of non-technical variance explained (close to the bundle's explained_of_nontechnical; the point
values from partition.csv are printed beside it). Difference a - b, cruise bootstrap (n_boot draws), and the
share of cruises where a has the smaller residual sum of squares.

    python scripts/bgs_boot.py --bundle data_biogoship/processed/regional/eval/benchmark_export \
        --pair "j5b_A_s1_e1+SST_causal~granite+SST_causal" --pair "j5b_A_s1_e1+SST_causal~granite_causal"
-> <out> (default data_biogoship/reports/bgs_boot.csv)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = ["clr_all", "C", "D", "A", "Dp", "B", "De"]


def load(bundle: Path, name: str, target: str):
    f = bundle / f"eval_{name}" / f"predictions_{target}.npz"
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=True)
    return pd.Index(z["tile_key"].astype(str)), z["predicted"].astype(float), z["observed"].astype(float), z["cruise"].astype(str)


def point(bundle: Path, name: str, target: str) -> float:
    f = bundle / f"eval_{name}" / "partition.csv"
    if not f.exists():
        return np.nan
    p = pd.read_csv(f).set_index("target")
    return float(p.loc[target, "explained_of_nontechnical"]) if target in p.index else np.nan


def compare(bundle: Path, a: str, b: str, n_boot: int, rng) -> list[dict]:
    rows = []
    for t in TARGETS:
        la, lb = load(bundle, a, t), load(bundle, b, t)
        if la is None or lb is None:
            continue
        common = la[0].intersection(lb[0])
        ia, ib = la[0].get_indexer(common), lb[0].get_indexer(common)
        pa, oa, cr = la[1][ia], la[2][ia], la[3][ia]
        pb, ob = lb[1][ib], lb[2][ib]
        if not np.allclose(oa, ob, atol=1e-4):
            print(f"  {t}: observed targets differ between {a} and {b} (different technical fit?); using a's")
        yc = oa - oa.mean(0)
        cruises = np.unique(cr)
        ss_y = np.array([(yc[cr == c] ** 2).sum() for c in cruises])
        ss_a = np.array([((oa[cr == c] - pa[cr == c]) ** 2).sum() for c in cruises])
        ss_b = np.array([((oa[cr == c] - pb[cr == c]) ** 2).sum() for c in cruises])
        ra, rb = 1 - ss_a.sum() / ss_y.sum(), 1 - ss_b.sum() / ss_y.sum()
        k = rng.integers(0, len(cruises), size=(n_boot, len(cruises)))
        sy, sa, sb = ss_y[k].sum(1), ss_a[k].sum(1), ss_b[k].sum(1)
        d = (sb - sa) / sy
        rows.append({"a": a, "b": b, "target": t, "tiles": len(common), "cruises": len(cruises),
                     "a_r2": ra, "b_r2": rb, "a_minus_b": ra - rb,
                     "ci_lo": float(np.quantile(d, 0.025)), "ci_hi": float(np.quantile(d, 0.975)),
                     "p_a_better": float((d > 0).mean()),
                     "cruises_a_better": int((ss_a < ss_b).sum()),
                     "a_partition": point(bundle, a, t), "b_partition": point(bundle, b, t)})
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", default="data_biogoship/processed/regional/eval/benchmark_export")
    ap.add_argument("--pair", action="append", required=True, help="'a~b': run folder names without eval_")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--out", default="data_biogoship/reports/bgs_boot.csv")
    args = ap.parse_args(argv)
    rng = np.random.default_rng(0)
    bundle = Path(args.bundle)
    rows = []
    for p in args.pair:
        a, b = p.split("~")
        r = compare(bundle, a, b, args.n_boot, rng)
        if not r:
            print(f"{p}: predictions missing for one of the sets")
        rows += r
    d = pd.DataFrame(rows)
    if d.empty:
        raise SystemExit("nothing compared")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(args.out, index=False)
    pd.set_option("display.width", 250)
    for (a, b), g in d.groupby(["a", "b"], sort=False):
        print(f"\n{a}  minus  {b}  (% of non-technical variance; 95 % interval resampling cruises)")
        g = g.assign(v=lambda x: [f"{r.a_r2*100:6.2f} vs {r.b_r2*100:6.2f}: {r.a_minus_b*100:+5.2f} "
                                  f"[{r.ci_lo*100:+5.2f}, {r.ci_hi*100:+5.2f}]  {r.cruises_a_better}/{r.cruises} cruises"
                                  for r in x.itertuples()])
        print(g[["target", "tiles", "v"]].to_string(index=False))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
