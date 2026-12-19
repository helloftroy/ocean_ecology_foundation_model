"""Sensor mix of the training data: which products fill the training sequences, by domain and year.

Uses the training loader's own selection (TileSequences, split 'train', the run's mode / length / sensors,
random selection as in training) but reads only the index, no tiles. Two views:
  pool:      every train-labelled valid observation (what sequences can draw from), by domain x year x product
  sequences: N anchors per domain sampled uniformly (as the sampler does within a domain), the products of
             each sequence's selected observations, by domain x anchor year x product; plus per sequence
             the number of observations and of distinct sensor families
Domain weights in training (J5 0.5 / 0.5, J5n natural) are applied when reading the output.

    OEFM_CONFIG=config/j5_florida_biogoship.yaml python scripts/sensor_mix.py --out data/reports/sensor_mix_j5

Writes <out>_pool.csv, <out>_sequences.csv (long tables: domain, year, product, n, share) and
<out>_per_sequence.csv (summary of observations and families per sequence by domain x year).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def shares(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    g = df.groupby(keys + ["product"]).size().rename("n").reset_index()
    g["share"] = g["n"] / g.groupby(keys)["n"].transform("sum")
    return g


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--mode", default="retro", help="training sequence mode (train_stage1.yaml data.mode)")
    ap.add_argument("--length", type=int, default=16)
    ap.add_argument("--per-domain", type=int, default=50000, help="anchors sampled per domain")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    from oefm.config import load_config
    from oefm.loader import TileSequences, set_tile_store

    cfg = load_config()
    set_tile_store(cfg, "v3")
    sensors = list(cfg.raw["training"]["sensors"]["include"])
    ds = TileSequences(cfg, split="train", mode=args.mode, length=args.length, sensors=sensors,
                       selection="random", physics=False, seed=args.seed)
    obs = ds.obs
    if "domain" not in obs.columns:
        obs = obs.assign(domain="florida")
    obs = obs.assign(year=pd.to_datetime(obs["t"], unit="s", utc=True).dt.year)
    print(f"train observations {len(obs):,}, anchors {len(ds):,}, tiles {obs['tile_id'].nunique():,}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pool = shares(obs, ["domain", "year"])
    pool.to_csv(f"{out}_pool.csv", index=False)

    rng = np.random.default_rng(args.seed)
    dom = obs["domain"].to_numpy()
    tiles = obs["tile_id"].to_numpy()
    rows, per = [], []
    for d in sorted(set(dom)):
        cand = ds.anchors[dom[ds.anchors] == d]
        pick = rng.choice(cand, min(args.per_domain, cand.size), replace=False)
        for i in pick:
            sel = ds._select(ds._window(ds._by_tile[tiles[i]], ds._times[i]), i)
            prods = obs["product"].to_numpy()[sel]
            fams = obs["family"].to_numpy()[sel]
            y = int(obs.at[i, "year"])
            rows.extend((d, y, p) for p in prods)
            per.append((d, y, len(sel), len(set(fams)), int((fams == "MODIS").all())))
        print(f"{d}: {pick.size:,} sequences sampled of {cand.size:,} anchors", flush=True)
    seq = shares(pd.DataFrame(rows, columns=["domain", "year", "product"]), ["domain", "year"])
    seq.to_csv(f"{out}_sequences.csv", index=False)
    ps = pd.DataFrame(per, columns=["domain", "year", "n_obs", "n_families", "modis_only"])
    summ = ps.groupby(["domain", "year"]).agg(sequences=("n_obs", "size"), obs_median=("n_obs", "median"),
                                              families_mean=("n_families", "mean"), modis_only_share=("modis_only", "mean"))
    summ.to_csv(f"{out}_per_sequence.csv")
    pd.set_option("display.width", 250)
    for name, t in (("pool", pool), ("sequences", seq)):
        wide = t.pivot_table(index=["domain", "year"], columns="product", values="share").mul(100).round(1).fillna(0)
        wide["n"] = t.groupby(["domain", "year"])["n"].sum()
        print(f"\n{name}: % of observations by product\n{wide.to_string()}", flush=True)
    print(f"\nper sequence\n{summ.round(3).to_string()}", flush=True)
    for d in sorted(set(seq["domain"])):
        tot = seq[seq.domain == d].groupby("product")["n"].sum()
        print(f"{d} all years: " + ", ".join(f"{p} {100 * v / tot.sum():.1f} %" for p, v in tot.sort_values(ascending=False).items()))


if __name__ == "__main__":
    main()
