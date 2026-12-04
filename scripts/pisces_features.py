"""PISCES nutrients at the evaluation samples, as extra probe features (residual-phosphate test, stage 2).

For every matched evaluation sample: its catalog_v1 tile and cell (the point's own zone), the coarse
cell (8 x 8 fine cells) of the stage-2 nutrient grid, and the PISCES value of the sample's UTC day from
the v3 target cube (<v3_root>/targets/<phase>/pisces_daily.zarr; normalised log, as the nutrient head
was trained on). Samples outside the cube or with coarse coverage < 0.5 get NaN (they leave `common`).

    OEFM_TILE_STORE=v3 python scripts/pisces_features.py data/eval_external/pisces_v3.npz

-> npz with key and 'pisces/po4', 'pisces/no3', 'pisces/po4no3' (2 columns) for `evaluate --extra-features`;
pair them with an embedding by `--concat <run>/e1+pisces/po4`. The residual-phosphate test
(scripts/residual_phosphate.py) asks how much PO4 still adds on top of each run's E1.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def features(cfg, pts, min_coverage: float = 0.5) -> dict[str, np.ndarray]:
    import zarr

    from oefm import catalog as C
    from oefm.targets import targets_path

    z = zarr.open_group(str(targets_path(cfg)), mode="r")
    tix = {t: i for i, t in enumerate(z.attrs["tile_ids"])}
    day0 = date.fromisoformat(z.attrs["day0"])
    k = int(z.attrs.get("coarse_cells", 4))
    b = 32 // k
    vals = z["normalized_coarse"]
    cov = z["coverage_coarse"]
    out = np.full((len(pts), 2), np.nan, "f4")
    for n, r in enumerate(pts.itertuples(index=False)):
        tile, row, col = C.point_tile(float(r.lat), float(r.lon))
        if tile not in tix:
            continue
        t = datetime.fromisoformat(str(r.time_utc).replace("Z", "+00:00")).astimezone(timezone.utc).date()
        d = (t - day0).days
        if not 0 <= d < vals.shape[0]:
            continue
        R, Cc = int(row) // b, int(col) // b
        if float(cov[d, tix[tile], R, Cc]) < min_coverage:
            continue
        out[n] = np.asarray(vals[d, tix[tile], :2, R, Cc], "f4")
    return {"pisces/po4": out[:, :1], "pisces/no3": out[:, 1:], "pisces/po4no3": out}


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
    ok = np.isfinite(f["pisces/po4no3"]).all(1)
    print(f"PISCES features: {ok.sum():,} of {len(pts):,} samples with a value -> {dest}")


if __name__ == "__main__":
    main()
