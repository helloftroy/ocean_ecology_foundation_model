"""Sample-size control for the A vs D3 strict-subset result (decision 2.11, 2026-11-29).

On the strict subset (393 eDNA events within 6.3 km and 3 d of an OLCI overpass) A's lead over D3
roughly doubles (causal +0.037 vs +0.022 on all 913). Two explanations: close matchups favour A, or
fewer training samples favour A (the strict probes train on ~311 instead of ~730). This draws random
subsets of the 913 events with the strict set's size in every year (so every test-year fold has the
same train and test sizes as the strict run) but no closeness filter, and reruns the rotation.
  lead stays near +0.022  -> close-matchup effect
  lead grows to ~+0.037   -> sample-size effect

Each subset is an extra-feature file with one noise column, NaN outside the subset: the evaluator
keeps only samples where every feature set is finite, exactly how the Granite-strict run was
restricted. Index 'strict' uses the strict mask itself and must reproduce eval_granite_strict.

    python scripts/subsample_control.py make data/eval_external/granite_strict.npz data/eval_external/subsample --n 20
    # D5 (after stage1_6): sbatch with RUNS='stage1_A stage1_D5',EMB=stage1_6,PREFIX=subsample_d5, then
    #   summarise ... --prefix subsample_d5 --b stage1_D5/e1 --strict <eval_granite_strict6 rotate> --full <eval_stage1_6 rotate>
    python scripts/subsample_control.py summarise data/runs --n 20 \
        --strict data/runs/eval_granite_strict/robust_rotate.csv --full data/runs/eval_stage1_5/robust_rotate.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a_vs_d3 import boot, cells  # noqa: E402

FEATURE = "rand/noise"
WINDOWS = ["causal", "retro", "retro1", "retro3"]   # the Granite-strict run's windows


def year_of(keys: np.ndarray) -> np.ndarray:
    return np.array([k.split("|")[2][:4] for k in keys])


def draw(keys: np.ndarray, strict_ok: np.ndarray, seed: int) -> np.ndarray:
    """Random mask over all keys with the strict mask's count in every year."""
    rng = np.random.default_rng(20261129 + seed)
    yr = year_of(keys)
    out = np.zeros(len(keys), bool)
    for y in np.unique(yr):
        idx = np.flatnonzero(yr == y)
        out[rng.choice(idx, int(strict_ok[idx].sum()), replace=False)] = True
    return out


def write(path: Path, keys, datasets, mask, seed: int) -> None:
    v = np.random.default_rng(seed).standard_normal((len(keys), 1))
    v[~mask] = np.nan
    np.savez(path, key=keys, datasets=datasets, **{FEATURE: v})


def make(args) -> None:
    z = np.load(args.strict_npz, allow_pickle=False)
    keys, datasets = z["key"], z["datasets"]
    feat = [k for k in z if k not in ("key", "datasets")][0]
    ok = np.isfinite(z[feat]).all(1)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "rand_strict.npz", keys, datasets, ok, 999)
    overlap = []
    for s in range(args.n):
        m = draw(keys, ok, s)
        write(out / f"rand_{s:02d}.npz", keys, datasets, m, s)
        overlap.append((m & ok).sum() / m.sum())
    print(f"{args.n} random subsets of {int(ok.sum())} of {len(keys)} events (per year: "
          f"{ {str(y): int(c) for y, c in zip(*np.unique(year_of(keys[ok]), return_counts=True))} }); share that is also strict "
          f"{np.mean(overlap):.2f} (expected {ok.mean():.2f}); + rand_strict.npz (check) -> {out}")


def _summ(w: pd.DataFrame, n_boot: int) -> dict:
    d = w["d"].to_numpy()
    ci = boot(d, w["test_period"].astype(str).to_numpy(), n_boot)["years"]
    return {"cells": len(w), "share": float((w["d"] <= 0).mean()), "mean": float(d.mean()), "lo": ci[0], "hi": ci[1]}


def _ref(path, a, b, n_boot) -> dict[str, dict]:
    if not path or not Path(path).exists():
        return {}
    w = cells(pd.read_csv(path, dtype={"test_period": str}), a, b)
    w = w[w["window"].isin(WINDOWS)]
    return {"causal": _summ(w[w["window"] == "causal"], n_boot), "all": _summ(w, n_boot)}


def _line(label, s) -> str:
    return (f"  {label:30s} cells {s['cells']:4d}  D3 >= A {s['share']:6.1%}  mean A-D3 {s['mean']:+.4f}  "
            f"years [{s['lo']:+.4f}, {s['hi']:+.4f}]")


def summarise(args) -> None:
    runs = Path(args.runs_dir)
    per, pooled = [], []
    for s in range(args.n):
        f = runs / f"eval_{args.prefix}_{s:02d}" / "robust_rotate.csv"
        if not f.exists():
            print(f"  missing {f}")
            continue
        w = cells(pd.read_csv(f, dtype={"test_period": str}), args.a, args.b)
        w["seed"] = s
        pooled.append(w)
        per.append({"seed": s, **{f"{k}_{sc}": v for sc, g in (("causal", w[w["window"] == "causal"]), ("all", w))
                                   for k, v in _summ(g, 200).items() if k in ("share", "mean")}})
    if not per:
        raise SystemExit("no subsample results")
    per = pd.DataFrame(per)
    allw = pd.concat(pooled)
    ref_s = _ref(args.strict, args.a, args.b, args.n_boot)
    ref_f = _ref(args.full, args.a, args.b, args.n_boot)
    chk = runs / f"eval_{args.prefix}_strict" / "robust_rotate.csv"
    ref_c = _ref(chk, args.a, args.b, args.n_boot)
    check = bool(ref_s)
    if not ref_s and ref_c:   # the strict re-run is the strict result (it reproduces it exactly)
        ref_s = ref_c
    print(f"{len(per)} random subsets (strict size per year, no closeness filter); A = {args.a}, D3 = {args.b}")
    print(per.round(4).to_string(index=False))
    for scope in ("causal", "all"):
        g = allw if scope == "all" else allw[allw["window"] == "causal"]
        # average each cell over seeds, then resample whole test years
        m = g.groupby(["dataset", "family", "window", "test_period"], as_index=False)["d"].mean()
        s = _summ(m, args.n_boot)
        s["share"] = float(per[f"share_{scope}"].mean())
        print(f"\n{scope}{' windows ' + '+'.join(WINDOWS) if scope == 'all' else ''}:")
        if ref_f:
            print(_line("full set (913)", ref_f[scope]))
        if ref_s and check:
            print(_line("strict subset (393)", ref_s[scope]))
        if ref_c:
            print(_line("strict re-run (check)", ref_c[scope]))
        print(_line("random subsets, mean of seeds", s))
        q = per[f"mean_{scope}"].quantile([0.025, 0.975]).to_numpy()
        print(f"  {'':30s} seed-to-seed spread of the mean A-D3: [{q[0]:+.4f}, {q[1]:+.4f}]")
        if ref_s and ref_f:
            gap = ref_s[scope]["mean"] - ref_f[scope]["mean"]
            frac = (s["mean"] - ref_f[scope]["mean"]) / gap if abs(gap) > 1e-9 else float("nan")
            above = float((per[f"mean_{scope}"] >= ref_s[scope]["mean"]).mean())
            print(f"  share of the strict-vs-full gap explained by size alone: {frac:.0%}; "
                  f"random subsets with a lead >= strict: {above:.0%}")
    if ref_c and check:
        dc = abs(ref_c["causal"]["mean"] - ref_s["causal"]["mean"])
        print(f"\ncheck: strict re-run vs the --strict run, causal mean differs by {dc:.2e} "
              f"({'OK' if dc < 1e-6 else 'MISMATCH: the control setup differs from the strict run'})")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("strict_npz")
    m.add_argument("out_dir")
    m.add_argument("--n", type=int, default=20)
    s = sub.add_parser("summarise")
    s.add_argument("runs_dir")
    s.add_argument("--n", type=int, default=20)
    s.add_argument("--strict")
    s.add_argument("--full")
    s.add_argument("--a", default="stage1_A/e1")
    s.add_argument("--b", default="stage1_D3/e1")
    s.add_argument("--n-boot", type=int, default=10000)
    s.add_argument("--prefix", default="subsample", help="tag prefix of the runs (PREFIX in the sbatch)")
    args = ap.parse_args(argv)
    make(args) if args.cmd == "make" else summarise(args)


if __name__ == "__main__":
    main()
