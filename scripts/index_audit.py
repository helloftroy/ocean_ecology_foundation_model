"""Do J5 and j5b train on the same corridor observations? (CPU, minutes; reads the index only)

J5's training index merges two v3 phase indexes (training.v3_phases: pilot_florida_gulf + biogoship_global, deduplicated
on granule x tile); j5b uses biogoship_global only. The loader profile found J5's corridor domain with 5.11 M observations
in 6,533 tiles against j5b's 3.41 M in 6,572: 1.7 M more on about the same tiles. If those extra observations come from
the pilot (Florida / Gulf) processing and sit on a subset of corridor tiles, J5's corridor half is not j5b's corridor
data, and "any Florida data costs Bio-GO-SHIP" is confounded with a different corridor sample.

For the training set of each config (as training builds it, with its sampling weights) this reports, per domain:
observations and anchors; how many corridor observations are absent from the biogoship_global index (extra); the share
of the domain's SAMPLING WEIGHT on extra anchors; where the extra observations are (tiles, zones, a lat / lon box of
tile centres, years, products); and the most over-weighted tiles.

    OEFM_CONFIG=config/j5_florida_biogoship.yaml python scripts/index_audit.py --compare-config config/j5b_biogoship_only.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main(argv=None) -> None:
    import pandas as pd
    import yaml

    from oefm import catalog as C
    from oefm.config import load_config
    from oefm.loader import set_tile_store
    from oefm.model.data import TrainData
    from oefm.tiling3 import v3_root

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--compare-config", default="config/j5b_biogoship_only.yaml")
    ap.add_argument("--reference-phase", default="biogoship_global")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--out", default="data/runs/index_audit.csv")
    args = ap.parse_args(argv)

    tcfg = yaml.safe_load((REPO / "config" / "train_stage1.yaml").read_text())
    tcfg["arm"] = "A"
    tcfg["data"]["tile_store"] = "v3"
    pd.set_option("display.width", 220)

    def build(cfg):
        set_tile_store(cfg, "v3")
        t = dict(tcfg)
        t["data"] = dict(tcfg["data"])
        if (cfg.raw.get("training") or {}).get("domain_share"):
            t["data"]["domain_share"] = dict(cfg.raw["training"]["domain_share"])
        return TrainData(cfg, t, "train", seed=0)

    cfg = load_config()
    data = build(cfg)
    obs = data.seq.obs
    ref = pd.read_parquet(v3_root(cfg) / "index" / f"tile_observations_{args.reference_phase}.parquet",
                          columns=["granule_key", "tile_id"])
    refk = set(zip(ref["granule_key"], ref["tile_id"]))
    obs["in_ref"] = [k in refk for k in zip(obs["granule_key"], obs["tile_id"])]
    obs["year"] = pd.to_datetime(obs["t"], unit="s", utc=True).dt.year
    a = obs.loc[data.seq.anchors].copy()
    a["w"] = data.weights
    print(f"{cfg.path.name}: phases {(cfg.raw.get('training') or {}).get('v3_phases')}, {len(obs):,} training observations, "
          f"{len(a):,} anchors", flush=True)
    rows = []
    for d, g in obs.groupby("domain"):
        ga = a[a["domain"] == d]
        wd = ga["w"].sum()
        ex = g[~g["in_ref"]]
        exa = ga[~ga["in_ref"]]
        tiles_ex = ex["tile_id"].nunique()
        r = {"config": cfg.path.name, "domain": d, "observations": len(g), "tiles": g["tile_id"].nunique(),
             "extra_observations": len(ex), "extra_share": len(ex) / max(1, len(g)), "tiles_with_extra": tiles_ex,
             "anchors": len(ga), "sampling_share_of_domain_on_extra": float(exa["w"].sum() / max(wd, 1e-12)),
             "domain_sampling_share": float(wd)}
        rows.append(r)
        print(f"\n== domain {d}: {len(g):,} observations in {r['tiles']:,} tiles; NOT in {args.reference_phase}: "
              f"{len(ex):,} ({r['extra_share']:.1%}) on {tiles_ex:,} tiles; sampling weight on those anchors "
              f"{r['sampling_share_of_domain_on_extra']:.1%} of the domain", flush=True)
        if len(ex):
            ex = ex.copy()
            ll = {t: C.tile_lonlat(C.zone_map()[C.parse_tile_id(t)[0]], *C.parse_tile_id(t)[1:], n=1)
                  for t in ex["tile_id"].unique()}
            ex["lon"] = ex["tile_id"].map(lambda t: float(np.ravel(ll[t][0])[0]))
            ex["lat"] = ex["tile_id"].map(lambda t: float(np.ravel(ll[t][1])[0]))
            print(f"   extra observations: lon {ex['lon'].min():.1f} .. {ex['lon'].max():.1f}, lat {ex['lat'].min():.1f} .. "
                  f"{ex['lat'].max():.1f} (5-95 %: lon {ex['lon'].quantile(.05):.1f} .. {ex['lon'].quantile(.95):.1f}, "
                  f"lat {ex['lat'].quantile(.05):.1f} .. {ex['lat'].quantile(.95):.1f})")
            print("   by zone:", ex["zone"].value_counts().head(10).to_dict())
            print("   by year:", ex["year"].value_counts().sort_index().to_dict())
            print("   by product:", ex["product"].value_counts(normalize=True).round(3).to_dict())
            print("   reference-phase observations by year (same domain):",
                  g[g["in_ref"]]["year"].value_counts().sort_index().to_dict())
        tw = ga.groupby("tile_id")["w"].sum().sort_values(ascending=False) / max(wd, 1e-12)
        n_t = len(tw)
        print(f"   sampling weight over {n_t:,} tiles: top 1 % of tiles carry {tw.head(max(1, n_t // 100)).sum():.1%}, "
              f"top 10 % {tw.head(max(1, n_t // 10)).sum():.1%} (uniform would be 1 % / 10 %)")
        top = tw.head(args.top)
        cnt = g.groupby("tile_id").agg(obs=("tile_id", "size"), extra=("in_ref", lambda s: int((~s).sum())))
        print(pd.DataFrame({"weight_share": top.round(4), "observations": cnt.loc[top.index, "obs"],
                            "extra": cnt.loc[top.index, "extra"]}).to_string())
    if args.compare_config:
        cfg2 = load_config(args.compare_config)
        d2 = build(cfg2)
        o2 = d2.seq.obs
        a2 = o2.loc[d2.seq.anchors].copy()
        a2["w"] = d2.weights
        k1 = set(zip(obs.loc[obs["domain"] == "biogoship", "granule_key"], obs.loc[obs["domain"] == "biogoship", "tile_id"]))
        k2 = set(zip(o2["granule_key"], o2["tile_id"]))
        t1 = set(obs.loc[obs["domain"] == "biogoship", "tile_id"])
        t2 = set(o2["tile_id"])
        print(f"\n== {cfg.path.name} corridors vs {cfg2.path.name}: observations {len(k1):,} vs {len(k2):,}; shared {len(k1 & k2):,}; "
              f"only {cfg.path.name} {len(k1 - k2):,}; only {cfg2.path.name} {len(k2 - k1):,}; tiles {len(t1):,} vs {len(t2):,}, "
              f"shared {len(t1 & t2):,}")
        tw2 = a2.groupby("tile_id")["w"].sum().sort_values(ascending=False)
        n2 = len(tw2)
        print(f"   {cfg2.path.name} sampling weight: top 1 % of tiles {tw2.head(max(1, n2 // 100)).sum():.1%}, "
              f"top 10 % {tw2.head(max(1, n2 // 10)).sum():.1%}")
        rows.append({"config": cfg2.path.name, "domain": "biogoship", "observations": len(o2), "tiles": len(t2),
                     "shared_with_first": len(k1 & k2)})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
