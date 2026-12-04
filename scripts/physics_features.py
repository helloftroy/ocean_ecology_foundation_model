"""Physics at the evaluation samples, as extra probe features: the stage-2 P control (decided 2026-12-03).

P puts physics into pretraining; the control adds the same fields downstream instead. If
`<A>/e1+physics/all` matches `<P>/e1`, pretraining with physics added nothing a user could not add at the
end. Also the design's "direct physical variables" baseline (`physics/all` alone).

For every matched evaluation sample: its catalog_v1 tile and cell (own zone), the coarse cell (8 x 8 fine
cells), and from the v3 physics cube (<v3_root>/physics/<phase>/physics_daily.zarr), per variable, with the
cube's transform and training normalisation:
  now   the value on the sample's UTC day (else the latest of the 3 days before)
  30d   the mean over the 30 days ending on the sample day
  plus  the 30-day maximum of MLD (the most consistent physics signal in R24-R27)
A missing variable is set to 0 (its training mean); samples outside the cube get NaN (they leave `common`).

    OEFM_TILE_STORE=v3 python scripts/physics_features.py data/eval_external/physics_v3.npz

-> npz with key and 'physics/now' (V), 'physics/30d' (V), 'physics/all' (2 V + 1).
"""

from __future__ import annotations

import argparse
import sys
import warnings
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def features(cfg, pts, window: int = 30, back: int = 3) -> dict[str, np.ndarray]:
    import zarr

    from oefm import catalog as C
    from oefm.physics import physics_path, transform_values

    z = zarr.open_group(str(physics_path(cfg)), mode="r")
    tix = {t: i for i, t in enumerate(z.attrs["tile_ids"])}
    day0 = date.fromisoformat(z.attrs["day0"])
    k = int(z.attrs.get("coarse_cells", 4))
    b = 32 // k
    names = [v["name"] for v in z.attrs["variables"]]
    norm = z.attrs.get("norm") or {}
    vals = z["values"]                                                   # (day, tile, V, K, K)
    nv = len(names)
    imld = names.index("mld") if "mld" in names else None
    now = np.full((len(pts), nv), np.nan, "f4")
    m30 = np.full((len(pts), nv), np.nan, "f4")
    mx = np.full((len(pts), 1), np.nan, "f4")
    for n, r in enumerate(pts.itertuples(index=False)):
        tile, row, col = C.point_tile(float(r.lat), float(r.lon))
        if tile not in tix:
            continue
        t = datetime.fromisoformat(str(r.time_utc).replace("Z", "+00:00")).astimezone(timezone.utc).date()
        d = (t - day0).days
        if not 0 <= d < vals.shape[0]:
            continue
        a = max(0, d - window + 1)
        x = np.asarray(vals[a:d + 1, tix[tile], :, int(row) // b, int(col) // b], "f8")       # [days, V]
        for i, name in enumerate(names):
            nm = norm.get(name, {})
            x[:, i] = (transform_values(x[:, i], nm.get("transform")) - float(nm.get("mean", 0.0))) / float(nm.get("std", 1.0))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            m30[n] = np.nanmean(x, axis=0)
            if imld is not None:
                mx[n, 0] = np.nanmax(x[:, imld])
        recent = x[-(back + 1):]
        for i in range(nv):
            fin = np.where(np.isfinite(recent[:, i]))[0]
            if fin.size:
                now[n, i] = recent[fin[-1], i]
    inside = np.array([C.point_tile(float(r.lat), float(r.lon))[0] in tix for r in pts.itertuples(index=False)])
    out = {}
    for name, a in (("physics/now", now), ("physics/30d", m30)):
        out[name] = np.where(inside[:, None], np.nan_to_num(a, nan=0.0), np.nan).astype("f4")
    mx = np.where(inside[:, None], np.nan_to_num(mx, nan=0.0), np.nan).astype("f4")
    out["physics/all"] = np.concatenate([out["physics/now"], out["physics/30d"], mx], axis=1)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    args = ap.parse_args(argv)
    from oefm.config import load_config
    from oefm.model.evaluate import load_points

    cfg = load_config()
    pts = load_points(cfg)
    f = features(cfg, pts)
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez(dest, key=pts["key"].to_numpy().astype(str), **f)
    print(f"physics features: {int(np.isfinite(f['physics/all']).all(1).sum()):,} of {len(pts):,} samples -> {dest}")


if __name__ == "__main__":
    main()
