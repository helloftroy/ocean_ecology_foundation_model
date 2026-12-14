"""Split the downstream physics features (scripts/physics_features.py) into driver groups, for the Florida
ablation "which physics carries the gain?" (RESULTS.md, Bio-GO-SHIP tracker, cause 10).

physics_v3.npz holds 'physics/now' (V), 'physics/30d' (V) and 'physics/all' (now, 30d, 30-day max MLD) for
the V variables of processing.physics.variables, in that order (the physics cube is built from the same list).
This writes, per group, the sample-day and 30-day columns of its variables (MLD groups also get the 30-day
max):
  phys/sst      SST, SST error                       temperature
  phys/mld      mixed-layer depth (+ 30-day max)     vertical mixing
  phys/wind     wind u, v, speed                     mixing, upwelling forcing
  phys/ssh      ADT, SLA, geostrophic u, v           eddies, fronts, upwelling
  phys/cur      total surface current u, v           advection, Ekman
  phys/precip   precipitation                        freshwater
  phys/mix      MLD + wind                           the mixing route to nutrients
  phys/dyn      MLD + wind + SSH + currents          every non-temperature physical driver
  phys/nosst    everything except SST                (= physics/all minus phys/sst)

    OEFM_TILE_STORE=v3 python scripts/physics_groups.py data/eval_external/physics_v3.npz \
        data/eval_external/physics_groups_v3.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

GROUPS = {
    "sst": ["sst", "sst_error"],
    "mld": ["mld"],
    "wind": ["wind_u", "wind_v", "wind_speed"],
    "ssh": ["adt", "sla", "geo_u", "geo_v"],
    "cur": ["current_u", "current_v"],
    "precip": ["precip"],
    "mix": ["mld", "wind_u", "wind_v", "wind_speed"],
    "dyn": ["mld", "wind_u", "wind_v", "wind_speed", "adt", "sla", "geo_u", "geo_v", "current_u", "current_v"],
}


def groups(f: dict, names: list[str]) -> dict[str, np.ndarray]:
    now, m30, allf = f["physics/now"], f["physics/30d"], f["physics/all"]
    if now.shape[1] != len(names):
        raise SystemExit(f"physics/now has {now.shape[1]} columns, config lists {len(names)} variables")
    mx = allf[:, 2 * len(names):]                       # 30-day max MLD (0 or 1 column)
    out = {}
    spec = dict(GROUPS)
    spec["nosst"] = [n for n in names if n not in GROUPS["sst"]]
    for g, vs in spec.items():
        ix = [names.index(v) for v in vs if v in names]
        if not ix:
            continue
        cols = [now[:, ix], m30[:, ix]] + ([mx] if "mld" in vs and mx.shape[1] else [])
        out[f"phys/{g}"] = np.concatenate(cols, axis=1).astype("f4")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("physics_npz")
    ap.add_argument("out")
    ap.add_argument("--names", nargs="*", default=None, help="variable order (default: the config's list)")
    args = ap.parse_args(argv)
    if args.names:
        names = args.names
    else:
        from oefm.config import load_config

        names = [v["name"] for v in load_config().raw["processing"]["physics"]["variables"]]
    f = dict(np.load(args.physics_npz, allow_pickle=False))
    g = groups(f, names)
    np.savez(args.out, key=f["key"], **g)
    for k, v in g.items():
        print(f"{k}: {v.shape[1]} columns, {int(np.isfinite(v).all(1).sum()):,} samples")
    print(f"variables: {', '.join(names)} -> {args.out}")


if __name__ == "__main__":
    main()
