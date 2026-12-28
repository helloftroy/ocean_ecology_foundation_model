"""How much of the reconstruction loss comes from each training domain? (CPU, trained weights, no training)

Hypothesis (2026-12-28): any Florida data costs Bio-GO-SHIP because the loss is balanced per sensor family,
not per domain. Coastal Florida inputs spread 3-6x wider in normalised units than the open-ocean corridors
(D4: SD 1.2-1.9 vs 0.3-0.5 at 488-678 nm), so their squared errors, and their gradient, can dominate even at
a 14.5 % share (j5n). This draws the same masked training sequences (J5's data: Florida + corridors, its
masking, physics visible when a run uses it) for every run, normalised with each run's own statistics, and
reports per (family, domain): MSE of the hidden values, their variance (the error of predicting the mean),
the fraction of variance unexplained (MSE / variance), and the domain's share of the summed squared error
at the run's training share and at 50 / 50.

    OEFM_CONFIG=config/j5t_florida_biogoship_sst.yaml python scripts/loss_by_domain.py \\
        --runs j5_A_s1 j5n_A_s1 j5b_A_s1 j5t_A_s1 j5bt_A_s1 j5t_pd6_A_s1 j5_A_s1_60k --batches 20 --batch 8
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main(argv=None) -> None:
    import pandas as pd
    import torch
    import yaml

    from oefm.config import load_config
    from oefm.loader import set_tile_store
    from oefm.model.data import TrainData, collate, to_device
    from oefm.model.evaluate import load_run, run_stats_dir
    from oefm.model.net import fourier
    from oefm.spectral import Normalizer

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default="data/runs/loss_by_domain.csv")
    args = ap.parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)

    cfg = load_config()
    tcfg = yaml.safe_load((REPO / "config" / "train_stage1.yaml").read_text())
    tcfg["arm"] = "A"
    tcfg["data"]["tile_store"] = "v3"
    set_tile_store(cfg, "v3")
    tcfg["data"]["domain_share"] = dict(cfg.raw["training"].get("domain_share") or {})
    tcfg.setdefault("stage2", {})["physics"] = True
    tcfg["stage2"]["physics_dropout"] = 0.0
    data = TrainData(cfg, tcfg, "train", seed=args.seed)
    dom = data.seq.obs.loc[data.seq.anchors, "domain"].to_numpy()
    rng = np.random.default_rng(args.seed)
    ks = rng.choice(len(data), size=args.batches * args.batch, replace=True, p=data.weights / data.weights.sum())
    print(f"config {cfg.path.name}: {len(data):,} anchors; drawn {len(ks)} sequences, "
          f"{dict(zip(*np.unique(dom[ks], return_counts=True)))}", flush=True)
    dev = torch.device("cpu")
    rows = []
    for run in args.runs:
        try:
            model, info = load_run(cfg, run, "final", dev)
        except FileNotFoundError as e:
            print(f"{run}: {e}", flush=True)
            continue
        rt = model.train_config
        data.norm = Normalizer.load(run_stats_dir(cfg, rt) / "normstats.json")
        data.rng = np.random.default_rng(args.seed)          # same masks for every run
        data.seq.rng = np.random.default_rng(args.seed)      # and the same observations ('random' selection);
        # (2026-12-28 run 120964 reset only data.rng, so runs saw different observation subsets: compare runs by
        # their Florida / corridor split, not run against run)
        se = defaultdict(float)
        n = defaultdict(int)
        s1, s2 = defaultdict(float), defaultdict(float)
        for b in range(args.batches):
            items = [data[int(k)] for k in ks[b * args.batch:(b + 1) * args.batch]]
            batch = collate(items)
            if not batch["groups"]:
                continue
            if not getattr(model, "use_physics", False):
                batch.pop("phys", None)
            batch = to_device(batch, dev)
            with torch.no_grad():
                z, gmask, dts = model.encode_context(batch)
                h, _ = model.decode_values(batch, z, gmask, dts)
                for g in batch["groups"]:
                    sel = g["tgt_cells"].any(1)
                    if not sel.any():
                        continue
                    q = model.band_query(fourier(g["wl"], model.n_fourier, 2.0, 2000.0))
                    tok = h[g["seq"][sel], g["slot"][sel]]
                    cells, vals, bm = g["tgt_cells"][sel], g["values"][sel].float(), g["band_mask"][sel]
                    if g["olci"]:
                        sub = model.sub16(tok).reshape(*tok.shape[:2], 16, model.dp)
                        pred = torch.einsum("nlpd,cd->nlcp", sub, q)
                        c = vals.shape[1]
                        tv = vals.reshape(-1, c, 32, 4, 32, 4).permute(0, 2, 4, 1, 3, 5).reshape(-1, 1024, c, 16)
                        tm = bm.reshape(-1, c, 32, 4, 32, 4).permute(0, 2, 4, 1, 3, 5).reshape(-1, 1024, c, 16)
                    else:
                        pred = torch.einsum("nld,cd->nlc", tok, q)
                        tv = vals.reshape(vals.shape[0], vals.shape[1], 1024).transpose(1, 2)
                        tm = bm.reshape(bm.shape[0], bm.shape[1], 1024).transpose(1, 2)
                    m = tm & cells.reshape(cells.shape + (1,) * (tm.ndim - 2))
                    err = (pred.float() - torch.nan_to_num(tv)) ** 2
                    seqs = g["seq"][sel].tolist()
                    for i, si in enumerate(seqs):
                        key = (g["family"], batch["domains"][si] or "-")
                        mi = m[i]
                        if not mi.any():
                            continue
                        se[key] += float(err[i][mi].sum())
                        v = torch.nan_to_num(tv[i])[mi].double()
                        n[key] += int(mi.sum())
                        s1[key] += float(v.sum())
                        s2[key] += float((v * v).sum())
            print(f"  {run}: batch {b + 1}/{args.batches}", flush=True, end="\r")
        for key in sorted(n):
            mean = s1[key] / n[key]
            var = s2[key] / n[key] - mean * mean
            rows.append({"run": run, "step": info["step"], "family": key[0], "domain": key[1], "values": n[key],
                         "mse": se[key] / n[key], "var": var, "fvu": se[key] / n[key] / max(var, 1e-12),
                         "sum_sq_err": se[key]})
        print(f"{run}: done ({info['weights']})" + " " * 20, flush=True)
    d = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(out, index=False)
    pd.set_option("display.width", 220)
    print(d.round(4).to_string(index=False))
    # share of the summed squared error from Florida, per family (the gradient weight under 'modality' balance),
    # at the drawn mix (training shares) and rescaled to 50 / 50 sequences and to j5n's 14.5 % Florida
    nseq = dict(zip(*np.unique(dom[ks], return_counts=True)))
    print("\nFlorida share of the summed squared error per family (drawn mix; rescaled to 50/50 and 14.5 % sequences):")
    for (run, fam), g in d.groupby(["run", "family"]):
        e = dict(zip(g["domain"], g["sum_sq_err"]))
        if "florida" not in e or "biogoship" not in e:
            continue
        per_f, per_b = e["florida"] / nseq.get("florida", 1), e["biogoship"] / nseq.get("biogoship", 1)
        print(f"  {run:>14} {fam:>6}: {e['florida'] / (e['florida'] + e['biogoship']):.2f} | 50/50 "
              f"{per_f / (per_f + per_b):.2f} | 14.5 % {0.145 * per_f / (0.145 * per_f + 0.855 * per_b):.2f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
