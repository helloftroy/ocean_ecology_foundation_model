"""How hard is the SST reconstruction task, really? (CPU, trained weights, no training; 2027-01-01)

R (j5br_A_s1) reconstructs SST almost perfectly in training (phys_rec 0.009-0.050, z units). Before turning a knob
(more whole-sequence dropout, larger hidden blocks, history targets) this measures, on the same masked sequences
for every run, the MSE of the linear SST head on coarse-pooled E1 in two conditions:
  present: SST input given with a fixed share of the coarse cells hidden (--hide), targets = the hidden cells;
           baseline 'neighbours' = the mean anchor-day SST of the visible cells (what interpolation gives free);
  dropped: no SST input at all (the whole tile and window hidden), targets = every cell: temperature from optics;
           baseline 'tile mean' is not available here, so the reference is the variance (predicting the mean).
per split (train tiles vs geographically held-out test_geo tiles: memorised tiles or a colour-temperature link?)
and per domain (Florida / corridors). Targets: anchor-day SST, and the history summaries (mean30, mean90, trend30)
for runs trained with them (RH). FVU = MSE / variance of the targets in that cell of the table.

    OEFM_CONFIG=config/j5p_florida_biogoship.yaml OEFM_PHYSICS_PATH=... python scripts/phys_recon_diag.py \\
        --runs j5br_A_s1 j5btg_A_s1 --splits train test_geo --batches 25 --batch 8
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

SUMMARIES = ["anchor", "mean30", "mean90", "trend30"]


def main(argv=None) -> None:
    import pandas as pd
    import torch
    import yaml

    from oefm.config import load_config
    from oefm.loader import set_tile_store
    from oefm.model.data import TrainData, collate, to_device
    from oefm.model.evaluate import load_run, run_stats_dir
    from oefm.spectral import Normalizer

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "test_geo"])
    ap.add_argument("--batches", type=int, default=25)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--hide", type=float, default=0.5, help="share of coarse cells hidden in 'present'")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default="data/runs/phys_recon_diag.csv")
    args = ap.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)

    cfg = load_config()
    tcfg = yaml.safe_load((REPO / "config" / "train_stage1.yaml").read_text())
    tcfg["arm"] = "A"
    tcfg["data"]["tile_store"] = "v3"
    set_tile_store(cfg, "v3")
    tcfg["data"]["domain_share"] = dict(cfg.raw["training"].get("domain_share") or {})
    tcfg.setdefault("stage2", {}).update({"physics": True, "phys_recon": True, "phys_recon_vars": [0],
                                          "phys_recon_summaries": SUMMARIES})
    models = {}
    for run in args.runs:
        try:
            models[run] = load_run(cfg, run, "final", torch.device("cpu"))
        except FileNotFoundError as e:
            print(f"{run}: {e}", flush=True)
    rows = []
    for split in args.splits:
        try:
            data = TrainData(cfg, tcfg, split, seed=args.seed)
        except RuntimeError as e:
            print(f"split {split}: {e}", flush=True)
            continue
        dom = data.seq.obs.loc[data.seq.anchors, "domain"].to_numpy() if "domain" in data.seq.obs else None
        rng = np.random.default_rng(args.seed)
        ks = rng.choice(len(data), size=args.batches * args.batch, replace=True, p=data.weights / data.weights.sum())
        print(f"split {split}: {len(data):,} anchors; {len(ks)} sequences"
              + (f" {dict(zip(*np.unique(dom[ks], return_counts=True)))}" if dom is not None else ""), flush=True)
        for cond in ("present", "dropped"):
            data.physics_dropout = 1.0 if cond == "dropped" else 0.0
            data.phys_mask = (args.hide, args.hide)
            data.rng = np.random.default_rng(args.seed)
            data.seq.rng = np.random.default_rng(args.seed)
            batches = []
            for b in range(args.batches):
                items = [data[int(k)] for k in ks[b * args.batch:(b + 1) * args.batch]]
                items = [it for it in items if it["obs"] and "phys_tgt" in it]
                if items:
                    batches.append((items, collate(items)))
            for run, (model, info) in models.items():
                s2 = model.train_config.get("stage2") or {}
                if not getattr(model, "use_phys_recon", False):
                    print(f"{run}: no SST head (not a phys_recon run)", flush=True)
                    continue
                if cond == "present" and s2.get("physics_input") is False:
                    continue                                        # target-only runs never see the input
                rs = list(s2.get("phys_recon_summaries", ["anchor"]))
                data.norm = Normalizer.load(run_stats_dir(cfg, model.train_config) / "normstats.json")
                acc = defaultdict(lambda: np.zeros(5))             # sum sq err, n, sum y, sum y^2, sum sq err baseline
                for items, batch in batches:
                    bt = to_device({**batch, "device": torch.device("cpu"), "dtype": torch.float32}, torch.device("cpu"))
                    with torch.no_grad():
                        z, gmask, _ = model.encode_context(bt)
                        tv, tm = bt["phys_tgt"]["values"].float(), bt["phys_tgt"]["mask"]
                        kk = tv.shape[-1]
                        e, ok = model.coarse_e1(z, gmask, int(round(kk ** 0.5)))
                        pred = model.phys_head(e).transpose(1, 2).float()                       # [B, len(rs), KK]
                    for i, it in enumerate(items):
                        d = it.get("domain", "-")
                        nb = None
                        if cond == "present" and "physics" in it:
                            ph = it["physics"]
                            vis = ph["mask"][0, :, -1]
                            nb = float(ph["values"][0, vis, -1].astype("f4").mean()) if vis.any() else None
                        for j, s in enumerate(rs):
                            r = SUMMARIES.index(s)
                            m = (tm[i, r] & ok[i]).numpy()
                            if not m.any():
                                continue
                            y = tv[i, r].numpy()[m]
                            p = pred[i, j].numpy()[m]
                            a = acc[(s, d)]
                            a[0] += ((p - y) ** 2).sum()
                            a[1] += m.sum()
                            a[2] += y.sum()
                            a[3] += (y * y).sum()
                            if nb is not None and s == "anchor":
                                a[4] += ((nb - y) ** 2).sum()
                for (s, d), a in sorted(acc.items()):
                    var = a[3] / a[1] - (a[2] / a[1]) ** 2
                    rows.append({"run": run, "split": split, "condition": cond, "target": s, "domain": d,
                                 "cells": int(a[1]), "mse": a[0] / a[1], "var": var, "fvu": a[0] / a[1] / max(var, 1e-12),
                                 "mse_neighbours": a[4] / a[1] if cond == "present" and s == "anchor" else np.nan})
                print(f"  {split} {cond} {run}: done", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    pd.set_option("display.width", 220)
    print(df.round(4).to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
