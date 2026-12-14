"""Satellite SST (MUR L4, 0.01 deg) at every Bio-GO-SHIP benchmark sample, for the diagnose step.

Granite's input has an SST channel, so the fair satellite-only comparison to "+ in-situ temperature" is
"+ satellite SST". For each sample (bundle samples.csv: lat, lon, collection_time_utc), from the global
daily MUR file of the sample's UTC day (else the latest of the 3 days before):
  sst_c        mean of analysed_sst over a box of +/- 6.3 km (Granite's 12.6 km tile), deg C
  sst_point_c  the nearest grid cell
  sst_sd_c     standard deviation of SST over the box (the SST field Granite sees, not just a point)
  sst_grad_c_per_km  mean gradient magnitude over the box, C per km (fronts)
  sst_day      the file's date
Samples outside the archive's dates get NaN. data/raw/mur_sst covers 2017-11-03 on (pilot years);
scripts/mur_days.py fetches the earlier sample days into data/raw/mur_sst_extra.

    python scripts/biogoship_sst.py --bundle data_biogoship/processed/regional/eval/benchmark_export \
        --mur-dir data/raw/mur_sst data/raw/mur_sst_extra --out data_biogoship/eval_external/biogoship_sst.csv
"""

from __future__ import annotations

import argparse
import re
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

HALF_KM = 6.3


def mur_files(root: Path) -> dict[date, Path]:
    out = {}
    for f in root.rglob("*.nc"):
        m = re.match(r"(\d{8})\d{6}-JPL-L4_GHRSST-SSTfnd-MUR", f.name)
        if m:
            d = m.group(1)
            out[date(int(d[:4]), int(d[4:6]), int(d[6:]))] = f
    return out


def box_mean(v, lats, lons, la, lo):
    """Mean over the cells within +/- HALF_KM of (la, lo), the nearest cell, the SD over the box and its mean
    gradient magnitude (C or K per km); longitude wraps at the date line. v(rows, cols) -> 2-D float array
    with NaN where masked (land, ice)."""
    dlat = HALF_KM / 110.574
    dlon = HALF_KM / (111.320 * max(np.cos(np.deg2rad(la)), 0.05))
    i0, i1 = np.searchsorted(lats, la - dlat), np.searchsorted(lats, la + dlat, side="right")
    i1 = max(i1, i0 + 1)
    j_c = int(np.argmin(np.abs(lons - lo)))
    i_c = int(np.argmin(np.abs(lats - la)))
    w = int(np.ceil(dlon / float(lons[1] - lons[0])))
    js = np.arange(j_c - w, j_c + w + 1) % len(lons)
    block = v(slice(i0, i1), js)
    point = v(slice(i_c, i_c + 1), np.array([j_c]))[0, 0]
    if not np.isfinite(block).any():
        return np.nan, float(point), np.nan, np.nan
    dy = float(abs(lats[1] - lats[0])) * 110.574
    dx = float(abs(lons[1] - lons[0])) * 111.320 * max(np.cos(np.deg2rad(la)), 0.05)
    grad = np.nan
    if block.shape[0] > 1 and block.shape[1] > 1:
        gy, gx = np.gradient(block, dy, dx)
        g = np.hypot(gx, gy)
        grad = float(np.nanmean(g)) if np.isfinite(g).any() else np.nan
    return float(np.nanmean(block)), float(point), float(np.nanstd(block)), grad


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--mur-dir", nargs="+", required=True, help="one or more directories of MUR files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--back", type=int, default=3, help="days to look back when the sample day has no file")
    args = ap.parse_args(argv)
    import xarray as xr

    s = pd.read_csv(Path(args.bundle) / "samples.csv")
    t = pd.to_datetime(s["collection_time_utc"], utc=True, errors="coerce")
    s = s[t.notna() & s["lat"].notna() & s["lon"].notna()].copy()
    s["time_utc"] = pd.to_datetime(s["collection_time_utc"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
    s["key"] = s["lat"].round(5).astype(str) + "|" + s["lon"].round(5).astype(str) + "|" + s["time_utc"]
    s["day"] = pd.to_datetime(s["time_utc"]).dt.date
    pts = s.drop_duplicates("key")[["key", "lat", "lon", "day"]].reset_index(drop=True)
    files = {}
    for md in args.mur_dir:
        files |= mur_files(Path(md))
    print(f"{len(pts):,} sample points; MUR archive {len(files):,} days "
          f"({min(files) if files else '-'} to {max(files) if files else '-'})", flush=True)
    use = {}
    for d in sorted(pts["day"].unique()):
        for b in range(args.back + 1):
            if d - timedelta(days=b) in files:
                use[d] = d - timedelta(days=b)
                break
    pts["sst_day"] = pts["day"].map(use)
    out = np.full((len(pts), 4), np.nan)
    for fday, g in pts[pts["sst_day"].notna()].groupby("sst_day"):
        with xr.open_dataset(files[fday], decode_times=False) as ds:     # CF scale/offset/fill applied
            da = ds["analysed_sst"].isel(time=0)
            lats, lons = ds["lat"].values.astype(float), ds["lon"].values.astype(float)

            def v(rows, js, da=da):
                if js[-1] >= js[0] and np.all(np.diff(js) == 1):
                    return da.isel(lat=rows, lon=slice(int(js[0]), int(js[-1]) + 1)).values.astype(float)
                return da.isel(lat=rows).values[:, js].astype(float)       # wraps the date line

            for i, r in g.iterrows():
                out[i] = box_mean(v, lats, lons, float(r["lat"]), float(r["lon"]))
    pts["sst_c"] = out[:, 0] - 273.15
    pts["sst_point_c"] = out[:, 1] - 273.15
    pts["sst_sd_c"] = out[:, 2]                                  # differences: K = C
    pts["sst_grad_c_per_km"] = out[:, 3]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pts[["key", "sst_c", "sst_point_c", "sst_sd_c", "sst_grad_c_per_km", "sst_day"]].to_csv(args.out, index=False)
    yr = pd.to_datetime(pts["day"]).dt.year
    print(pd.DataFrame({"points": yr.value_counts(), "with_sst": yr[pts["sst_c"].notna()].value_counts()})
          .fillna(0).astype(int).sort_index().to_string())
    print(f"with SST {int(pts['sst_c'].notna().sum()):,} of {len(pts):,}; SST {np.nanmin(pts['sst_c']):.1f} to "
          f"{np.nanmax(pts['sst_c']):.1f} C; box SD median {np.nanmedian(pts['sst_sd_c']):.3f} C, gradient median "
          f"{np.nanmedian(pts['sst_grad_c_per_km']):.4f} C/km -> {args.out}")


if __name__ == "__main__":
    main()
