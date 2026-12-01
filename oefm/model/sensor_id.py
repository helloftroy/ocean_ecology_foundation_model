"""Sensor-identity leakage (pressure test, 2026-12-01): does E1 carry which sensor produced it?

If a probe can tell the sensor from E1 easily, the embeddings carry sensor artefacts: that would
undermine the cross-sensor goal and hurt historical (MODIS-only) use.

Matched design, so the ocean is (nearly) the same: tile-days where two products both observed the tile
within `max_dt_hours` (each product's best observation that day, valid share >= `min_valid`). Each
observation is embedded ALONE (a one-observation context) and E1 is read at cells valid in both. For
every product pair (e.g. MODIS-Aqua vs VIIRS-SNPP; also same-family pairs such as VIIRS-SNPP vs
NOAA-20, the near-identical-instrument reference), a ridge classifier (alpha by grouped CV) is scored
out of fold with 5 folds grouped by tile:
  auc          held-out AUC of product q vs p over cells (0.5 = cannot tell)
  paired_2afc  share of matched cells where the classifier ranks the q observation above the p one
               (same cell, same day: the cleanest test; 0.5 = chance)
  dist_ratio   median |E1_p - E1_q| at the same cell and day / median |E1_p - E1_p'| between
               different scenes of the same product: how big the sensor change is next to ocean
               variation (0 = identical, 1 = as different as another scene)
Control `raw`: the same cells' Rrs interpolated to the MODIS bands (asinh), i.e. what the input
looks like on common bands: band differences and calibration offsets are expected there.
Caveats: OLCI passes ~3 h earlier than the afternoon sensors, so its pairs also differ in sun and view
geometry and by 3 h of real change (median dt reported); SFREFL products are left out (surface view).
-> sensor_identity.csv, sensor_identity_pairs.csv (the matched pairs)

    python -m oefm.model.evaluate --runs stage1_A stage1_D5 --tag sensor --steps sensor
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import torch

from ..loader import TileSequences
from ..normstats import FAMILY
from .data import MODIS_REF_WL, collate, to_device
from .evaluate import _as_context, _obs_maker, _raw_at, ridge_probe


def matched_pairs(obs, max_dt_hours: float = 4.0, min_valid: float = 0.3, n_per_pair: int = 400,
                  seed: int = 20261201):
    """Rows (indices into TileSequences.obs) of same-tile, same-UTC-day observations by two products."""
    import pandas as pd

    df = obs[~obs["product"].str.endswith("sfrefl") & (obs["valid_fraction"] >= min_valid)].copy()
    df["i"] = df.index
    df["day"] = np.floor(df["t"] / 86400.0).astype(int)
    best = df.sort_values("valid_fraction", ascending=False).drop_duplicates(["tile_id", "day", "product"])
    m = best[["tile_id", "day", "product", "t", "i"]].merge(best[["tile_id", "day", "product", "t", "i"]],
                                                            on=["tile_id", "day"], suffixes=("_p", "_q"))
    m = m[m["product_p"] < m["product_q"]]
    m["dt_hours"] = (m["t_q"] - m["t_p"]).abs() / 3600.0
    m = m[m["dt_hours"] <= max_dt_hours]
    rng = np.random.default_rng(seed)
    out = [g.iloc[rng.permutation(len(g))[:n_per_pair]] for _, g in m.groupby(["product_p", "product_q"])]
    return pd.concat(out, ignore_index=True) if out else m.iloc[:0]


@torch.no_grad()
def _e1_alone(models, xs: list[dict], cells: list[np.ndarray], device, batch: int = 32) -> dict[str, list]:
    """E1 of each observation embedded on its own, at the given cells."""
    out = {info["run"]: [] for _, info in models}
    amp = dict(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    for a in range(0, len(xs), batch):
        bt = to_device(collate([{"obs": [x], "mode": "eval"} for x in xs[a:a + batch]]), device)
        for m, info in models:
            with torch.autocast(**amp):
                z, gmask, _ = m.encode_context(bt)
                e, valid = m.embed_e1(bt, z, gmask)
            e = e.float()
            for k, c in enumerate(cells[a:a + batch]):
                ek = e[k, torch.as_tensor(c, device=e.device)]
                ek[~valid[k, torch.as_tensor(c, device=e.device)]] = float("nan")
                out[info["run"]].append(ek.cpu().numpy())
    return out


def _oof_scores(X, y, groups, pair_id, k: int = 5) -> dict:
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    ok = np.isfinite(X).all(1)
    X, y, groups, pair_id = X[ok], y[ok], groups[ok], pair_id[ok]
    if len(set(groups)) < 2 or len(set(y)) < 2:
        return {"auc": np.nan, "paired_2afc": np.nan, "n_cells": int(ok.sum())}
    pred = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=min(k, len(set(groups)))).split(X, groups=groups):
        pred[te] = ridge_probe(X[tr], y[tr, None].astype(float), groups[tr], X[te])[0][:, 0]
    # paired: same pair and cell -> one p row and one q row
    import pandas as pd

    d = pd.DataFrame({"pc": pair_id, "y": y, "p": pred}).pivot_table(index="pc", columns="y", values="p")
    d = d.dropna()
    two = float(np.mean(np.where(d[1] == d[0], 0.5, d[1] > d[0]))) if len(d) else np.nan
    return {"auc": float(roc_auc_score(y, pred)), "paired_2afc": two, "n_cells": int(len(y))}


def _dist_ratio(Ep: np.ndarray, Eq: np.ndarray, rng) -> float:
    ok = np.isfinite(Ep).all(1) & np.isfinite(Eq).all(1)
    Ep, Eq = Ep[ok], Eq[ok]
    if len(Ep) < 4:
        return np.nan
    same = np.linalg.norm(Ep - Eq, axis=1)
    other = np.linalg.norm(Ep - Ep[rng.permutation(len(Ep))], axis=1)
    return float(np.median(same) / max(np.median(other), 1e-12))


def sensor_identity(cfg, models, out_dir: Path, max_dt_hours: float = 4.0, n_per_pair: int = 400,
                    cells_per: int = 8, min_pairs: int = 30, log=print, seed: int = 20261201) -> None:
    import pandas as pd

    device = next(models[0][0].parameters()).device
    sensors = models[0][0].train_config.get("data", {}).get("sensors")   # the products the encoder takes
    seq = TileSequences(cfg, split="all", mode="retro", length=1, anchors="all", sensors=sensors,
                        include_300m=True, physics=False)
    te = _obs_maker(cfg)
    pairs = matched_pairs(seq.obs, max_dt_hours, n_per_pair=n_per_pair, seed=seed)
    if pairs.empty:
        log("sensor: no matched same-day observations by two products")
        return
    rng = np.random.default_rng(seed)
    recs, xs, cells, meta = [], [], [], []
    for n, r in enumerate(pairs.itertuples(index=False)):
        try:
            op = seq._read_obs(int(r.i_p), float(r.t_p))
            oq = seq._read_obs(int(r.i_q), float(r.t_q))
        except Exception as exc:  # noqa: BLE001
            log(f"  sensor: could not read pair {n}: {type(exc).__name__}: {exc}")
            continue
        xp, xq = te._obs(op, float(r.t_p), None), te._obs(oq, float(r.t_q), None)
        shared = np.where(xp["cell_valid"] & xq["cell_valid"])[0]
        if shared.size == 0:
            continue
        c = rng.choice(shared, min(cells_per, shared.size), replace=False)
        raws = []
        for x in (xp, xq):
            raws.append(np.stack([_raw_at(x["_raw12"], x["wl"], np.array([ci])) for ci in c]))
            x.pop("_raw12", None)
            xs.append(_as_context(x))
            cells.append(c)
        meta.append({"pair": n, "tile_id": r.tile_id, "product_p": r.product_p, "product_q": r.product_q,
                     "dt_hours": float(r.dt_hours), "n_cells": int(c.size), "raw_p": raws[0], "raw_q": raws[1]})
        recs.append({k: v for k, v in meta[-1].items() if not k.startswith("raw")})
    if not meta:
        log("sensor: no matched pair with shared valid cells")
        return
    e1 = _e1_alone(models, xs, cells, device)
    pd.DataFrame(recs).to_csv(out_dir / "sensor_identity_pairs.csv", index=False)
    rows = []
    by = pd.DataFrame(recs).groupby(["product_p", "product_q"]).groups
    for (pp, pq), idx in by.items():
        idx = list(idx)
        if len(idx) < min_pairs:
            continue
        feats = {"raw": (np.concatenate([np.arcsinh(meta[i]["raw_p"] / 5e-4) for i in idx]),
                         np.concatenate([np.arcsinh(meta[i]["raw_q"] / 5e-4) for i in idx]))}
        for run, es in e1.items():
            feats[f"{run}/e1"] = (np.concatenate([es[2 * i] for i in idx]), np.concatenate([es[2 * i + 1] for i in idx]))
        tiles = np.concatenate([[meta[i]["tile_id"]] * meta[i]["n_cells"] for i in idx])
        pid = np.concatenate([[f"{i}_{j}" for j in range(meta[i]["n_cells"])] for i in idx])
        for name, (Xp, Xq) in feats.items():
            if name == "raw":   # bands outside one sensor's range: fill with that band's mean
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    mu = np.nanmean(np.r_[Xp, Xq], axis=0)
                keepb = np.isfinite(mu)
                Xp = np.where(np.isfinite(Xp), Xp, mu)[:, keepb]
                Xq = np.where(np.isfinite(Xq), Xq, mu)[:, keepb]
            X = np.r_[Xp, Xq]
            y = np.r_[np.zeros(len(Xp), int), np.ones(len(Xq), int)]
            sc = _oof_scores(X, y, np.r_[tiles, tiles], np.r_[pid, pid])
            rows.append({"product_p": pp, "product_q": pq, "family_p": FAMILY.get(pp, pp), "family_q": FAMILY.get(pq, pq),
                         "features": name, "n_pairs": len(idx), "n_tiles": len(set(tiles)),
                         "median_dt_hours": float(np.median([meta[i]["dt_hours"] for i in idx])),
                         "dist_ratio": _dist_ratio(Xp, Xq, rng), **sc})
    if not rows:
        log(f"sensor: no product pair with >= {min_pairs} matched pairs ({len(meta)} pairs in all)")
        return
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "sensor_identity.csv", index=False)
    log(f"Sensor identity from E1 (matched same-tile same-day pairs, each observation embedded alone; "
        f"out-of-fold, grouped by tile). paired_2afc / auc: 0.5 = cannot tell the sensor; dist_ratio: sensor "
        f"change / scene-to-scene change. raw = Rrs on MODIS bands (input control). {len(meta)} pairs.")
    res["cell"] = (res["paired_2afc"].round(3).astype(str) + " / " + res["auc"].round(3).astype(str)
                   + " / " + res["dist_ratio"].round(2).astype(str))
    t = res.pivot_table(index=["product_p", "product_q", "n_pairs", "median_dt_hours"], columns="features",
                        values="cell", aggfunc="first")
    log("paired_2afc / auc / dist_ratio")
    log(t.to_string())
