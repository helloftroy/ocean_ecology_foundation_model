"""Where do Bio-GO-SHIP inputs sit under each run's input normalisation? (diagnostic, numpy only)

The encoder sees y = (asinh(x / s(lambda)) - m(lambda)) / sd(lambda), with s, m, sd fitted on the run's
training observations (oefm/normstats.py): Florida for v3 runs, Florida + corridors for J5. If clear
open-ocean spectra land far out in the tails under Florida statistics, the encoder has little resolution
there. This applies each statistics file to the raw Rrs (MODIS bands, 3 x 3 cell mean) stored with the
embeddings and prints per-band quantiles of y and the share of |y| > 3, for the Bio-GO-SHIP samples and,
as the reference, the Florida evaluation samples.

    python scripts/input_zscores.py \
        --emb bgs=data_biogoship/runs/eval_j5/embeddings_causal_visible.npz \
              florida=data/runs/eval_stage2_j5/embeddings_causal_visible.npz \
        --stats v3=data/processed/global/tiles/v3/train_stats/pilot_florida_gulf \
                j5=data/processed/global/tiles/v3/train_stats/j5_florida_biogoship \
        --out data_biogoship/runs/eval_j5/input_zscores.csv

--stats takes the directories holding normstats.json (each run's `data.stats_dir`, see its config.json).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MODIS_REF_WL = np.array([412.0, 443.0, 469.0, 488.0, 531.0, 547.0, 555.0, 645.0, 667.0, 678.0])


def main(argv=None) -> None:
    from oefm.spectral import Normalizer

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--emb", nargs="+", required=True, help="name=embeddings_<window>_<pace>.npz")
    ap.add_argument("--stats", nargs="+", required=True, help="name=directory with normstats.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    rows = []
    for e in args.emb:
        en, ef = e.split("=", 1)
        raw = np.load(ef, allow_pickle=False)["raw"].astype("f8")       # samples x 10 MODIS bands
        raw = raw[np.isfinite(raw).sum(1) >= 5]
        for s in args.stats:
            sn, sd = s.split("=", 1)
            norm = Normalizer.load(Path(sd) / "normstats.json")
            y, valid = norm.transform("rrs", MODIS_REF_WL, raw.T)        # bands first
            for b, wl in enumerate(MODIS_REF_WL):
                v = y[b][valid[b] & np.isfinite(raw[:, b])]
                if not len(v):
                    continue
                q = np.percentile(v, [1, 5, 25, 50, 75, 95, 99])
                rows.append(dict(samples=en, stats=sn, band=int(wl), n=len(v), **{f"q{p}": x for p, x in
                                 zip([1, 5, 25, 50, 75, 95, 99], q)}, share_abs_gt3=float((np.abs(v) > 3).mean()),
                                 mean=float(v.mean()), sd=float(v.std())))
    d = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(args.out, index=False)
    pd.set_option("display.width", 200)
    print(d.round(2).to_string(index=False))
    print("\nMedian z (q50) by band:")
    print(d.pivot_table(index="band", columns=["samples", "stats"], values="q50").round(2).to_string())
    print("\nShare |z| > 3 by band:")
    print(d.pivot_table(index="band", columns=["samples", "stats"], values="share_abs_gt3").round(3).to_string())
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
