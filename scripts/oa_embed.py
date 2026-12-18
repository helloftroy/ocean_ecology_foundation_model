"""OA pilot (GOMECC surface carbonate chemistry): frozen embeddings at the 525 GOMECC-3 / -4 samples, with
per-sample QC, for the OA-pilot session (request: ../OA_pilot_oefm_request.md, points: OA_pilot_oefm_points.csv).

Same embedding path as the evaluation (oefm.model.evaluate.embed, E1 over the sample's 3 x 3 cells, also
over 5 x 5 and 11 x 11 with --pool-radii), on the Florida pilot config, so only points inside the pilot
regions' tiles and inside the satellite windows get an embedding; the rest are NaN with a reason. PACE does
not exist in 2017 / 2021, so only the 'visible' setting is embedded.

    python scripts/oa_embed.py --points data/eval_external/OA_pilot_oefm_points.csv --runs v3_A_s1 j5_A_s1 \
        --out data/runs/oa_pilot --pool-radii 1 2 5

Writes to --out: embeddings_<window>_visible.npz and qc_<window>_visible.npz (raw), and for the OA pilot
  oa_<run>_<level>_<window>.csv   sample_id + the embedding columns (NaN rows: no embedding)
  oa_qc_<window>.csv              per sample: dataset, cruise, pilot_region, in_training_region, has_tile,
                                  history_days, n_obs, n_<sensor>, recent_days, span_days, physics_present,
                                  status, raw_rrs_<wl> (mean reflectance of the context's observations)
  oa_manifest.json                runs (arm, step, weights), config, windows, job id
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def history_days(cfg, t_utc: pd.Series, causal_days: float) -> np.ndarray:
    """Days of causal history the satellite windows give each sample: min(causal_days, t - window start) for
    the window holding the sample day; 0 outside every window."""
    wins = cfg.satellite_windows()
    out = np.zeros(len(t_utc))
    for i, t in enumerate(pd.to_datetime(t_utc, utc=True)):
        d = t.date()
        for w in wins:
            if w.start <= d <= w.end:
                start = datetime(w.start.year, w.start.month, w.start.day, tzinfo=t.tzinfo)
                out[i] = min(causal_days, (t - start).total_seconds() / 86400.0)
                break
    return out


def export(cfg, pts: pd.DataFrame, out: Path, windows, has_tile: np.ndarray, causal_days: float) -> None:
    from oefm.model.evaluate import MODIS_REF_WL

    hist = history_days(cfg, pts["time_utc"], causal_days)
    for w in windows:
        e = dict(np.load(out / f"embeddings_{w}_visible.npz", allow_pickle=False))
        q = dict(np.load(out / f"qc_{w}_visible.npz", allow_pickle=False))
        assert list(e["key"]) == list(pts["sample_id"]) == list(q["key"])
        qc = pts[["sample_id", "dataset", "cruise", "sample_type", "pilot_region", "in_granite_test"]].copy()
        qc["in_training_region"] = qc["pilot_region"].fillna("").astype(str).str.len().gt(0).astype(int)
        qc["has_tile"] = has_tile.astype(int)
        qc["history_days"] = np.round(hist, 2)
        qc["n_obs"] = e["n_obs"]
        for k in sorted(x for x in q if x.startswith("n_")):
            qc[k] = q[k]
        qc["recent_days"] = np.round(q["recent_days"], 2)
        qc["span_days"] = np.round(e["span_days"], 2)
        qc["physics_present"] = (q["phys_days"] > 0).astype(int)   # these runs are optical only: 0
        emb_ok = None
        for k in e:
            if "__" in k:
                ok = np.isfinite(e[k]).all(1)
                emb_ok = ok if emb_ok is None else emb_ok & ok
        status = np.where(emb_ok, "ok", "")
        status = np.where(~emb_ok & ~has_tile, "outside imagery (region)", status)
        status = np.where(~emb_ok & has_tile & (hist <= 0), "outside imagery (time)", status)
        status = np.where((status == "") & (e["n_obs"] == 0), "cloud / no clear observation", status)
        status = np.where(status == "", "no embedding (other)", status)
        qc["status"] = status
        for j, wl in enumerate(MODIS_REF_WL):
            qc[f"raw_rrs_{int(round(float(wl)))}"] = e["raw"][:, j]
        qc.to_csv(out / f"oa_qc_{w}.csv", index=False)
        print(f"{w}: status {qc['status'].value_counts().to_dict()}", flush=True)
        print(f"{w}: embedded by dataset / region:\n"
              f"{qc[qc.status == 'ok'].groupby(['dataset', 'pilot_region'], dropna=False).size().to_string()}", flush=True)
        for k in e:
            if "__" not in k:
                continue
            run, level = k.split("__", 1)
            v = e[k]
            df = pd.DataFrame(v, columns=[f"{level}_{i:03d}" for i in range(v.shape[1])])
            df.insert(0, "sample_id", pts["sample_id"].to_numpy())
            df.to_csv(out / f"oa_{run}_{level}_{w}.csv", index=False, float_format="%.6g")
        print(f"{w}: wrote {sum('__' in k for k in e)} embedding files", flush=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", required=True)
    ap.add_argument("--runs", nargs="+", default=["v3_A_s1", "j5_A_s1"])
    ap.add_argument("--weights", default="final")
    ap.add_argument("--out", default="data/runs/oa_pilot")
    ap.add_argument("--windows", nargs="+", default=["causal", "retro"])
    ap.add_argument("--pool-radii", nargs="+", type=int, default=[1, 2, 5])
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--export-only", action="store_true", help="redo the CSVs from the npz files")
    ap.add_argument("--tile-store", default="v3", help="--export-only: the runs' tile store (for has_tile)")
    args = ap.parse_args(argv)

    from oefm.catalog import point_tile
    from oefm.config import load_config
    from oefm.loader import set_tile_store

    cfg = load_config()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pts = pd.read_csv(args.points, dtype={"sample_id": str})
    assert pts["sample_id"].is_unique
    emb_pts = pts.rename(columns={"sample_id": "key"})[["key", "lat", "lon", "time_utc"]]
    causal_days = float(cfg.raw["training"]["sequence"]["causal_days"])

    if not args.export_only:
        import torch

        from oefm.model import evaluate as ev

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        models, tcfg = [], None
        for r in args.runs:
            m, info = ev.load_run(cfg, r, args.weights, device)
            models.append((m, info))
            tcfg = tcfg or m.train_config
            print(f"loaded {info['run']}: arm {info['arm']}, step {info['step']:,}, {info['weights']}", flush=True)
        stores = {(m.train_config.get("data") or {}).get("tile_store") or "v2" for m, _ in models}
        if len(stores) > 1:
            raise SystemExit(f"runs trained on different tile stores {sorted(stores)}: embed them separately")
        set_tile_store(cfg, stores.pop())
        ev.follow_run_stats(cfg, models)
        ev.POOL_RADII = list(args.pool_radii)
        ev.embed(cfg, models, out, tcfg, args.windows, ["visible"], args.batch, args.workers, 0, points=emb_pts)
        (out / "oa_manifest.json").write_text(json.dumps({
            "runs": [i for _, i in models], "config": os.environ.get("OEFM_CONFIG", "config/pilot.yaml"),
            "windows": args.windows, "pace": "visible", "pool_radii": args.pool_radii,
            "job": os.environ.get("SLURM_JOB_ID"), "made": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "points": Path(args.points).name}, indent=1, default=str))
    from oefm.loader import tile_store, v3_region_tiles

    if args.export_only:
        set_tile_store(cfg, args.tile_store)
    if tile_store(cfg) == "v3":
        region = set(v3_region_tiles(cfg))
        has_tile = np.array([point_tile(float(a), float(b))[0] in region for a, b in zip(pts["lat"], pts["lon"])])
    else:
        has_tile = np.ones(len(pts), bool)
    export(cfg, pts, out, args.windows, has_tile, causal_days)


if __name__ == "__main__":
    main()
