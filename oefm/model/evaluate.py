"""Stage 1 evaluation (step 2.10): frozen embeddings, linear probes, PACE spectral retention.

    python -m oefm.model.evaluate --runs stage1_A stage1_B stage1_C [--steps embed probes pace robust amplitude]

Everything is frozen: no backbone fine-tuning (design document, "Downstream protocol"). Outputs go
to data/runs/eval_<tag>/.

embed   Embeddings at every evaluation sample (eval/matched/*.csv.gz; 16S and 18S share samples, so
        each place and time is encoded once). Sequences come from all imagery around the sample
        (split 'all': the label hold-out concerns labels, not imagery), length as in training,
        windows (WINDOWS): causal (30 d up to the sample) and retro (+/- 15 d) for every set;
        retro1 / retro3 (+/- 1 / 3 d: tight matchups, eDNA and SFER only); seasonal (fish only:
        the mean of three causal 30 d windows ending at the sample, 30 and 60 d before it, so the
        encoder stays within the time offsets it was trained on). At most `length` observations
        nearest the sample are used in any window, so the span actually covered is recorded
        (span_days: largest |dt| of a valid observation in the 3 x 3 cells). Two PACE settings:
        visible and dropped (PACE on/off); a third, 'modis' (--pace modis), embeds with MODIS-Aqua as the
        only sensor in the context (historical use; robust --robust transfer). Per run: E1 (valid-weighted mean of temporal-stage tokens),
        E2 (predictor query at dt = 0 with MODIS-Aqua bands; arms B and C), E3 (E1 + spread, 2D),
        each averaged over the valid cells of the 3 x 3 cells around the sample (the coverage rule of
        2.4b). Baselines from the same sequences: 'meta' (lat, lon, day of year) and 'raw' (raw Rrs
        of every observation interpolated to the MODIS bands, averaged, asinh-scaled).
        -> embeddings_<window>_<pace>.npz

probes  Ridge probes, identical for every feature set: standardised features, ridge penalty chosen
        per target by grouped 5-fold cross-validation on the training labels (groups: cruise for
        eDNA and SFER, site for CRCP, month for MaxN), refitted on all training labels, scored on the
        held-out labels (eDNA, CRCP, MaxN: 2024; SFER: 2025). R^2 and Spearman for continuous targets,
        AUC for presence (linear-probability ridge). Every feature set of one dataset and window is
        scored on the same samples (those where all of them exist). The PACE on/off comparison is
        repeated on the test samples with >= 1 usable PACE observation.
        eDNA: sequencing platform and depth (SEQ_COVARIATES: share of replicates on Element AVITI,
        log10 mean input reads per replicate) enter every probe as UNPENALISED nuisance covariates
        (partialled out, then ridge on the residuals), and 'seq' (covariates only) is an extra
        baseline. Platform is confounded with year (2020-22 Illumina, 2023-24 Element; every test
        sample is Element; Element runs ~20x deeper), so without them the probes partly learn the
        platform shift. The two were chosen by grouped CV on TRAINING labels with the meta features
        (all four seq_* numbers over-fitted). --seq-covariates both (default) reports every probe
        with ('seq') and without ('none') them: column 'covariates'.
        -> probes.csv (per target), probes_summary.csv (mean per target family)

pace    PACE spectral retention: anchors = PACE observations (retro window), the anchor visible in
        the context ('visible': can the embedding give back the spectrum it saw?) or every PACE
        observation removed ('hidden': what the heritage sensors and time imply). One ridge decoder
        per run and setting, E1 -> the normalised PACE spectrum (all bands), fitted on training-split
        cells, scored on April-October 2026 (test_temporal) and the geographic test blocks
        (test_geo). Per wavelength RMSE (normalised units) and R^2. Baselines: training mean
        spectrum, and the heritage-band ridge of arm C (pace_ridge.npz) applied to the same PACE
        observation. -> pace_retention.csv (per wavelength), pace_retention_summary.csv

focused PACE-era phytoplankton groups (with the NASA MOANA baseline) and fish added value over
        habitat (Poisson ridge): oefm/model/focused.py. Not in the default steps.

sensor  Sensor-identity leakage: can a probe tell from E1 which sensor made an observation? Matched
        same-tile same-day pairs, each observation embedded alone: oefm/model/sensor_id.py.
robust, amplitude   Test-year rotation, bootstrap intervals, PACE-era visible vs dropped, retention
        of input reflectance quantities, repeated-station leakage, MODIS-only transfer; amplitude test on trained weights: oefm/model/robust.py.
        Not in the default steps.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from ..config import load_config
from ..loader import TileSequences, tile_store, v3_region_tiles
from ..normstats import stats_dir
from ..spectral import Normalizer
from ..targets import eval_dir
from .data import MODIS_REF_WL, TrainData, collate, to_device
from .net import JEPA_ARMS, Model, effective_rank, embed_e3

META_COLS = ["sample_id", "dataset", "lat", "lon", "time_utc", "label_split"]
NUTRIENTS = ("po4", "no3", "si", "chl")


# ----------------------------------------------------------------------------- models
def runs_root(cfg) -> Path:
    """Training runs: <data_root>/runs, or config `runs_root` (relative to the repo root), so the
    BioGO-SHIP data root can embed with the Florida-trained runs."""
    from ..config import REPO_ROOT

    r = cfg.raw.get("runs_root")
    if not r:
        return cfg.data_root / "runs"
    return Path(r) if Path(r).is_absolute() else REPO_ROOT / r


def load_run(cfg, run: str, weights: str, device) -> tuple[Model, dict]:
    d = runs_root(cfg) / run
    cands = {"final": d / "weights_final.pt", "checkpoint": d / "checkpoint.pt"}
    p = cands[weights] if weights in cands else Path(weights)
    if weights == "final" and not p.exists():
        p = cands["checkpoint"]
    st = torch.load(p, map_location="cpu", weights_only=False)
    m = Model(st["config"])
    m.load_state_dict(st["model"])
    m.eval().to(device)
    m.train_config = st["config"]
    return m, {"run": run, "arm": st["config"]["arm"], "step": int(st.get("step", -1)), "weights": str(p)}


def run_stats_dir(cfg, tcfg: dict | None) -> Path:
    """The normalisation statistics a run was trained with (recorded as data.stats_dir since J5),
    else this config's (runs trained before the statistics were recorded)."""
    from ..config import REPO_ROOT

    rec = ((tcfg or {}).get("data") or {}).get("stats_dir")
    if not rec:
        return stats_dir(cfg)
    p = Path(rec)
    return p if p.is_absolute() else REPO_ROOT / p


def use_run_physics(cfg, models, log=print) -> Path | None:
    """For runs with physics input: point the loader at the physics cube the run was trained with
    (recorded as stage2.physics_path since J5T; else this config's) via OEFM_PHYSICS_PATH, and stop if it
    does not exist (the loader would otherwise embed without physics, silently)."""
    import os

    from ..config import REPO_ROOT
    from ..physics import physics_path

    phys = [m for m, _ in models if getattr(m, "use_physics", False)]
    if not phys:
        return None
    recs = {((getattr(m, "train_config", None) or {}).get("stage2") or {}).get("physics_path") for m in phys}
    recs.discard(None)
    if len(recs) > 1:
        raise SystemExit(f"physics runs trained on different cubes {sorted(recs)}: embed them in separate jobs")
    if recs:
        p = Path(recs.pop())
        p = p if p.is_absolute() else REPO_ROOT / p
        os.environ["OEFM_PHYSICS_PATH"] = str(p)
    p = physics_path(cfg)
    if not p.exists():
        raise SystemExit(f"physics run(s) but no physics cube at {p}")
    log(f"physics input from {p}")
    return p


def follow_run_stats(cfg, models) -> bool:
    """When every run was normalised with the same statistics, make them this config's (so the PACE,
    amplitude and sensor steps use them too) and return True; False when the runs differ (embed then
    reads the points once per set of statistics; the other model steps are skipped)."""
    sds = {run_stats_dir(cfg, getattr(m, "train_config", None)) for m, _ in models}
    if len(sds) != 1:
        return False
    cfg.raw.setdefault("processing", {})["stats_dir"] = str(sds.pop())
    return True


def _obs_maker(cfg, with_ridge: bool = False, stats: Path | None = None):
    """TrainData's per-observation preparation (normalisation, masks, quality, amplitude) without
    building a training index. stats: the statistics directory (default this config's)."""
    sd = stats or stats_dir(cfg)
    te = TrainData.__new__(TrainData)
    te.cfg = cfg
    te.norm = Normalizer.load(sd / "normstats.json")
    rp = sd / "pace_ridge.npz"
    te.ridge = dict(np.load(rp)) if (with_ridge and rp.exists()) else None
    return te


def _as_context(x: dict) -> dict:
    x["ctx_cells"] = x["cell_valid"].copy()
    x["tgt_cells"] = np.zeros(1024, bool)
    x["band_mask_ctx"] = x["band_mask"]
    return x


def _nb_cells(cell: tuple[int, int], n: int = 32, radius: int = 1) -> np.ndarray:
    """The (2 radius + 1)^2 cells around a cell, clipped at the tile edge (radius 1: the 3 x 3 cells)."""
    r, c = cell
    return np.array([i * n + j for i in range(max(0, r - radius), min(n, r + radius + 1))
                     for j in range(max(0, c - radius), min(n, c + radius + 1))])


def _raw_at(raw12: np.ndarray, wl: np.ndarray, nb: np.ndarray) -> np.ndarray:
    """Raw Rrs of one observation at the 3 x 3 cells, interpolated to the MODIS bands (NaN outside
    the observation's band range)."""
    flat = raw12.reshape(len(wl), -1)[:, nb]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        spec = np.nanmean(flat, axis=1)
    ok = np.isfinite(spec)
    out = np.full(len(MODIS_REF_WL), np.nan)
    if ok.sum() >= 2:
        w, v = wl[ok], spec[ok]
        inside = (MODIS_REF_WL >= w.min() - 15) & (MODIS_REF_WL <= w.max() + 15)
        out[inside] = np.interp(MODIS_REF_WL[inside], w, v)
    return out


# ----------------------------------------------------------------------------- embed
# Evaluation windows: loader mode, window length (None: config training.sequence), offsets of the
# window end before the sample (days; features are averaged over the offsets) and the datasets
# embedded (None: all).
WINDOWS = {
    "causal": {"mode": "causal", "days": None, "offsets": (0,), "datasets": None},
    "retro": {"mode": "retro", "days": None, "offsets": (0,), "datasets": None},
    "retro1": {"mode": "retro", "days": 1, "offsets": (0,), "datasets": ("edna_16S", "edna_18S", "sfer")},
    "retro3": {"mode": "retro", "days": 3, "offsets": (0,), "datasets": ("edna_16S", "edna_18S", "sfer")},
    "seasonal": {"mode": "causal", "days": None, "offsets": (0, 30, 60), "datasets": ("fish_crcp", "fish_maxn")},
}


def window_spec(window: str) -> dict:
    if window not in WINDOWS:
        raise SystemExit(f"unknown window {window!r}; choose from {sorted(WINDOWS)}")
    return WINDOWS[window]


class PointSet(torch.utils.data.Dataset):
    def __init__(self, cfg, points, window: str, pace: str, length: int, sensors, offset_days: float = 0,
                 physics: bool = False, stats: Path | None = None) -> None:
        spec = window_spec(window)
        self.pts = points.reset_index(drop=True)
        self.offset = float(offset_days) * 86400.0
        self.physics = physics
        tiles = None
        if tile_store(cfg) == "v3":   # only the region tiles holding a point (a global index has ~1e8 rows);
            from ..catalog import point_tile  # same sequences as reading every region tile

            held = {point_tile(float(la), float(lo))[0] for la, lo in zip(self.pts["lat"], self.pts["lon"])}
            tiles = sorted(held & set(v3_region_tiles(cfg)))
        self.seq = TileSequences(cfg, split="all", mode=spec["mode"], length=length, anchors="pace", sensors=sensors,
                                 pace="drop" if pace == "drop" else "visible", selection="recent",
                                 include_300m=True, physics=physics, window_days=spec["days"], tiles=tiles)
        self.te = _obs_maker(cfg, stats=stats)
        self.radii = [r for r in POOL_RADII if r != 1]   # copied: DataLoader workers may not share globals

    def __len__(self) -> int:
        return len(self.pts)

    def __getitem__(self, k: int) -> dict:
        r = self.pts.iloc[k]
        t = datetime.fromisoformat(str(r["time_utc"]).replace("Z", "+00:00")).timestamp() - self.offset
        s = self.seq.sequence_for_point(float(r["lat"]), float(r["lon"]), t)
        item = {"k": k, "obs": [], "mode": "eval", "raw": np.full(len(MODIS_REF_WL), np.nan), "nb": None, "nbs": {},
                "n_obs": 0, "n_pace": 0, "span": np.nan, "products": {}, "phys_days": -1, "recent": np.nan}
        if s is None:
            return item
        nb = _nb_cells(s["cell"])
        raws, obs, dts = [], [], []
        for o in s["obs"]:
            x = self.te._obs(o, s["anchor_time"], None)
            if not x["cell_valid"].any():
                continue
            if x["cell_valid"][nb].any():
                dts.append(abs(float(o["time"]) - float(s["anchor_time"])) / 86400.0)
                item["products"][o["product"]] = item["products"].get(o["product"], 0) + 1
            if x["view"] == "rrs" and x["cell_valid"][nb].any():
                raws.append(_raw_at(x["_raw12"], x["wl"], nb))
            x.pop("_raw12", None)
            obs.append(_as_context(x))
        if raws:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                item["raw"] = np.nanmean(np.stack(raws), axis=0)
        if obs:   # --pool-radii: E1 also averaged over larger neighbourhoods (e1r<radius>)
            item["nbs"] = {r: _nb_cells(s["cell"], radius=r) for r in self.radii}
        item.update(obs=obs, nb=nb if obs else None, span=max(dts) if dts else np.nan,
                    recent=min(dts) if dts else np.nan, n_obs=sum(bool(o["cell_valid"][nb].any()) for o in obs),
                    n_pace=sum(bool(o["is_pace"] and o["cell_valid"][nb].any()) for o in obs))
        if self.physics:
            from .data import physics_item

            item["physics"] = physics_item(s.get("physics"))
            # days (of the lookback) with any physics value; 0 = tile outside the cube or no data
            item["phys_days"] = int(item["physics"]["mask"].any(axis=(0, 1)).sum()) if item["physics"] else 0
        return item


def _collate_points(items: list[dict]) -> tuple[dict | None, list[dict]]:
    keep = [it for it in items if it["obs"]]
    meta = [{k: it[k] for k in ("k", "raw", "nb", "nbs", "n_obs", "n_pace", "span", "products", "phys_days", "recent")}
            for it in items]
    return (collate(keep) if keep else None), meta


@torch.no_grad()
def _point_embeddings(model: Model, batch: dict, nbs: list[np.ndarray], wider: list[dict] | None = None) -> dict[str, np.ndarray]:
    """E1, E2 (B/C/D), E3 averaged over the valid cells among each sample's 3 x 3 cells; with `wider`
    ({radius: cells} per sample, --pool-radii), also E1 over those neighbourhoods as e1r<radius>."""
    z, gmask, _ = model.encode_context(batch)
    e1, m = model.embed_e1(batch, z, gmask)
    out = {"e1": e1, "e3": embed_e3(e1, z, gmask)}
    if model.arm in JEPA_ARMS:
        out["e2"] = model.embed_e2(batch).float()
    res = {}
    for name, e in out.items():
        rows = []
        for b, nb in enumerate(nbs):
            idx = torch.as_tensor(nb, device=e.device)
            # E2 exists in every cell; E1/E3 only where a context observation is valid
            w = torch.ones(len(nb), device=e.device) if name == "e2" else m[b, idx].float()
            rows.append((e[b, idx].float() * w[:, None]).sum(0) / w.sum() if w.sum() > 0
                        else torch.full((e.shape[-1],), float("nan"), device=e.device))
        res[name] = torch.stack(rows).cpu().numpy().astype(np.float32)
    for r in sorted({r for w in (wider or []) for r in w}):
        e, rows = out["e1"], []
        for b, w_nb in enumerate(wider):
            idx = torch.as_tensor(w_nb[r], device=e.device)
            w = m[b, idx].float()
            rows.append((e[b, idx].float() * w[:, None]).sum(0) / w.sum() if w.sum() > 0
                        else torch.full((e.shape[-1],), float("nan"), device=e.device))
        res[f"e1r{r}"] = torch.stack(rows).cpu().numpy().astype(np.float32)
    return res


def matched_files(cfg, log=print) -> list[Path]:
    """The matched evaluation sets: eval/matched/<dataset>.csv.gz whose `dataset` column equals the file
    name. Anything else there (e.g. a moana_matchups.csv.gz left by an older evalsets run, whose
    dataset column says edna_16S) is skipped with a log line, so it cannot join a real set's results."""
    import pandas as pd

    out = []
    for f in sorted((eval_dir(cfg) / "matched").glob("*.csv.gz")):
        try:
            ds = str(pd.read_csv(f, usecols=["dataset"], nrows=1)["dataset"].iloc[0])
        except (ValueError, KeyError, IndexError):
            ds = None
        if f.name != f"{ds}.csv.gz":
            log(f"  eval/matched/{f.name}: not a matched evaluation set (dataset {ds}); skipped")
            continue
        out.append(f)
    return out


def load_points(cfg, limit: int = 0, datasets=None):
    import pandas as pd

    frames = []
    for f in matched_files(cfg):
        t = pd.read_csv(f, dtype={"sample_id": str}, usecols=lambda c: c in META_COLS)
        if datasets is not None:
            t = t[t["dataset"].isin(datasets)]
        frames.append(t)
    if not frames:
        raise SystemExit(f"No matched evaluation sets in {eval_dir(cfg) / 'matched'} (run targets.sbatch, step 2.7)")
    pts = pd.concat(frames, ignore_index=True)
    pts["key"] = pts["lat"].round(5).astype(str) + "|" + pts["lon"].round(5).astype(str) + "|" + pts["time_utc"].astype(str)
    uniq = pts.drop_duplicates("key")[["key", "lat", "lon", "time_utc"]].reset_index(drop=True)
    if limit:
        uniq = uniq.iloc[:limit]
    return uniq


def embed(cfg, models: list[tuple[Model, dict]], out_dir: Path, tcfg: dict, windows, paces, batch: int = 16,
          workers: int = 8, limit: int = 0, log=print, points=None) -> None:
    """points: a frame with key, lat, lon, time_utc (default: the matched evaluation sets)."""
    device = next(models[0][0].parameters()).device
    amp = dict(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    for window in windows:
        spec = window_spec(window)
        pts = load_points(cfg, limit, spec["datasets"]) if points is None else (points.iloc[:limit] if limit else points)
        for pace in paces:
            t0 = time.time()
            n = len(pts)
            parts: list[tuple[dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
            # stage 2 P / PN: physics in the context unless --pace nophys (the same runs without physics)
            phys = pace != "nophys" and any(getattr(m, "use_physics", False) for m, _ in models)
            if phys:
                use_run_physics(cfg, models, log)
            # runs normalised with different statistics (J5 vs the Florida runs) read the points once per
            # statistics; the sample counts and raw reflectance come from the first group
            groups: dict[Path, list] = {}
            for model, info in models:
                groups.setdefault(run_stats_dir(cfg, getattr(model, "train_config", None)), []).append((model, info))
            for off in spec["offsets"]:
                sensors = list(MODIS_ONLY) if pace == "modis" else tcfg["data"].get("sensors")
                feats: dict[str, np.ndarray] = {}
                raw = np.full((n, len(MODIS_REF_WL)), np.nan, np.float32)
                n_obs = np.zeros(n, np.int16)
                n_pace = np.zeros(n, np.int16)
                span = np.full(n, np.nan, np.float32)
                products: dict[str, int] = {}
                phys_days = np.full(n, -1, np.int16)
                recent = np.full(n, np.nan, np.float32)
                by_sensor: dict[str, np.ndarray] = {}
                for gi, (sd, gmodels) in enumerate(groups.items()):
                    ds = PointSet(cfg, pts, window, pace, int(tcfg["data"]["length"]), sensors, off, physics=phys,
                                  stats=sd)
                    dl = torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=workers, collate_fn=_collate_points)
                    for bt, meta in dl:
                        if gi == 0:
                            for mm in meta:
                                raw[mm["k"]], n_obs[mm["k"]], n_pace[mm["k"]] = mm["raw"], mm["n_obs"], mm["n_pace"]
                                span[mm["k"]] = mm["span"]
                                phys_days[mm["k"]] = mm["phys_days"]
                                recent[mm["k"]] = mm["recent"]
                                for pr, c in mm["products"].items():
                                    products[pr] = products.get(pr, 0) + c
                                    by_sensor.setdefault(pr, np.zeros(n, np.int16))[mm["k"]] = c
                        if bt is None:
                            continue
                        # collate keeps items with observations, in order; those are exactly the ones with nb set
                        has = [mm for mm in meta if mm["nb"] is not None]
                        bt = to_device(bt, device)
                        for model, info in gmodels:
                            with torch.autocast(**amp):
                                res = _point_embeddings(model, bt, [h["nb"] for h in has], [h["nbs"] for h in has])
                            for name, arr in res.items():
                                key = f"{info['run']}__{name}"
                                if key not in feats:
                                    feats[key] = np.full((n, arr.shape[1]), np.nan, np.float32)
                                feats[key][[h["k"] for h in has]] = arr
                parts.append((feats, raw, n_obs, n_pace, span))
            if len(groups) > 1:
                log(f"embed {window}/{pace}: {len(groups)} sets of normalisation statistics: "
                    + "; ".join(f"{sd} ({', '.join(i['run'] for _, i in g)})" for sd, g in groups.items()))
            feats, raw, n_obs, n_pace, span = _combine_offsets(parts, spec["offsets"])
            # per-sample QC (last offset): days to the most recent observation used, observations by sensor,
            # physics days in the lookback (-1 = no physics input)
            np.savez_compressed(out_dir / f"qc_{window}_{pace}.npz", key=pts["key"].to_numpy().astype(str),
                                recent_days=recent, phys_days=phys_days,
                                **{f"n_{pr}": v for pr, v in by_sensor.items()})
            dest = out_dir / f"embeddings_{window}_{pace}.npz"
            np.savez_compressed(dest, key=pts["key"].to_numpy().astype(str), raw=raw, n_obs=n_obs, n_pace=n_pace,
                                span_days=span, **feats)
            fin = np.isfinite(span)
            msg = [f"embed {window}/{pace}: {n:,} samples, {(n_obs > 0).sum():,} with a valid observation "
                   f"in the 3x3 cells ({(n_pace > 0).sum():,} with PACE), {time.time() - t0:.0f} s; "
                   f"span of the observations used (days from the window end): median "
                   f"{np.median(span[fin]) if fin.any() else np.nan:.1f}, 90th percentile "
                   f"{np.percentile(span[fin], 90) if fin.any() else np.nan:.1f}"]
            if products:   # observations in the samples' 3 x 3 cells, by sensor (last offset)
                tot = sum(products.values())
                msg.append("  observations by sensor: " + ", ".join(
                    f"{pr} {c:,} ({100 * c / tot:.1f} %)" for pr, c in sorted(products.items(), key=lambda kv: -kv[1])))
            if phys:
                pdy = phys_days[phys_days >= 0]
                msg.append(f"  physics input: {int((pdy > 0).sum()):,} of {n:,} samples have some physics in the "
                           f"lookback ({int((pdy == 0).sum()):,} none: tile outside the cube or no data); days with "
                           f"data median {np.median(pdy[pdy > 0]) if (pdy > 0).any() else 0:.0f}")
            for k, v in feats.items():
                ok = np.isfinite(v).all(1)
                if ok.sum() > 10:
                    msg.append(f"  {k}: dim {v.shape[1]}, effective rank {effective_rank(torch.from_numpy(v[ok])):.1f}")
            log("\n".join(msg))


def _combine_offsets(parts, offsets):
    """One window = one offset: as is. Several offsets (seasonal): features and raw averaged over the
    offsets where they exist, observation counts summed, span = the largest distance from the
    sample (offset + span)."""
    if len(parts) == 1:
        return parts[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        keys = sorted({k for p in parts for k in p[0]})
        feats = {}
        for k in keys:
            ref = next(p[0][k] for p in parts if k in p[0])
            stack = np.stack([p[0].get(k, np.full_like(ref, np.nan)) for p in parts])
            feats[k] = np.nanmean(stack, axis=0).astype(np.float32)
        raw = np.nanmean(np.stack([p[1] for p in parts]), axis=0).astype(np.float32)
        n_obs = np.sum([p[2] for p in parts], axis=0).astype(np.int16)
        n_pace = np.sum([p[3] for p in parts], axis=0).astype(np.int16)
        span = np.nanmax(np.stack([p[4] + off for p, off in zip(parts, offsets)]), axis=0).astype(np.float32)
    return feats, raw, n_obs, n_pace, span


# ----------------------------------------------------------------------------- probes
def group_of(dataset: str, sample_id: str, time_utc: str, lat: float = float("nan"), lon: float = float("nan")) -> str:
    """Cross-validation and bootstrap groups: cruise (eDNA, SFER), 0.1 degree block (CRCP), month
    (MaxN and fallback). CRCP primary sample units are drawn at random each survey (3,018 samples,
    2,406 units), so a unit is not a site; 0.1 degree blocks (~11 km) give 62 groups of median 30."""
    if dataset.startswith(("edna", "sfer")):
        m = re.search(r"(WS\d{5}|[A-Z]{1,3}\d{4,5})", sample_id)
        if m:
            return m.group(1)
    if dataset == "fish_crcp":
        if np.isfinite(lat) and np.isfinite(lon):
            return f"{int(np.floor(lat / 0.1))}_{int(np.floor(lon / 0.1))}"
        return sample_id.split("_")[0]
    return str(time_utc)[:7]


def target_columns(df) -> list[str]:
    skip = set(META_COLS) | {"tile_id", "usable_any", "year", "window", "full_window_in_pace_era", "key"}
    return [c for c in df.columns if c not in skip and not c.startswith(("causal_", "sameday_", "seq_", "hab_"))
            and np.issubdtype(df[c].dtype, np.number)]


SEQ_COVARIATES = ["seq_element_frac", "seq_log10_input_reads"]


def seq_covariates(df) -> np.ndarray | None:
    """Sequencing platform share and depth (eDNA targets), or None for datasets without them."""
    if not all(c in df.columns for c in SEQ_COVARIATES):
        return None
    return df[SEQ_COVARIATES].to_numpy(float)


def transform_target(name: str, y: np.ndarray) -> np.ndarray:
    if name in NUTRIENTS:
        return np.log10(np.clip(y, 0, None) + 0.01)
    if name.startswith("maxn_"):
        return np.log1p(np.clip(y, 0, None))
    return y.astype(float)


def target_family(name: str) -> str:
    if name in NUTRIENTS:
        return name
    m = re.match(r"(nmf_k\d+|pc|present|log1p|maxn|genus|taxon|phyto|g)_", name)
    return m.group(1) if m else name.rsplit("_", 1)[0]


def _standardise(xtr, xte):
    mu, sd = xtr.mean(0), xtr.std(0)
    sd[sd < 1e-8] = 1.0
    return (xtr - mu) / sd, (xte - mu) / sd


def _ridge_fit(X, Y, alpha, C=None):
    """Closed-form multi-output ridge with intercept on standardised X (dual form when n < d).
    C: unpenalised covariates (Frisch-Waugh: partial C and the intercept out of X and Y, ridge on
    the residuals, then least squares of Y - X W on [1, C]). Returns (W, G) with prediction
    X W + [1, C] G; G is the intercept alone when C is None. X may have zero columns."""
    n, d = X.shape
    D = np.ones((n, 1)) if C is None else np.c_[np.ones(n), C]
    Bx = np.linalg.lstsq(D, X, rcond=None)[0] if d else np.zeros((D.shape[1], 0))
    Xc = X - D @ Bx
    Yc = Y - D @ np.linalg.lstsq(D, Y, rcond=None)[0]
    if d == 0:
        W = np.zeros((0, Y.shape[1]))
    elif n < d:
        A = np.linalg.solve(Xc @ Xc.T + alpha * np.eye(n), Yc)
        W = Xc.T @ A
    else:
        W = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(d), Xc.T @ Yc)
    G = np.linalg.lstsq(D, Y - X @ W, rcond=None)[0]
    return W, G


def _ridge_predict(X, C, W, G):
    D = np.ones((len(X), 1)) if C is None else np.c_[np.ones(len(X)), C]
    return X @ W + D @ G


ALPHAS = np.logspace(-2, 5, 15)


def ridge_probe(Xtr, Ytr, groups, Xte, n_folds: int = 5, Ctr=None, Cte=None):
    """Per-target alpha by grouped CV (R^2 on held-out folds); returns test predictions, alphas, CV R^2.
    Ctr/Cte: unpenalised nuisance covariates (sequencing platform and depth)."""
    from sklearn.model_selection import GroupKFold

    Xtr, Xte = _standardise(Xtr, Xte)
    if Ctr is not None:
        Ctr, Cte = _standardise(Ctr, Cte)
    ng = len(set(groups))
    folds = list(GroupKFold(n_splits=min(n_folds, ng)).split(Xtr, groups=groups)) if ng >= 2 else []
    score = np.zeros((len(ALPHAS), Ytr.shape[1]))
    for tr, va in folds:
        Xa, Xv = _standardise(Xtr[tr], Xtr[va])
        Ca, Cv = _standardise(Ctr[tr], Ctr[va]) if Ctr is not None else (None, None)
        for i, a in enumerate(ALPHAS):
            W, G = _ridge_fit(Xa, Ytr[tr], a, Ca)
            P = _ridge_predict(Xv, Cv, W, G)
            ss = ((Ytr[va] - Ytr[va].mean(0)) ** 2).sum(0)
            score[i] += 1 - ((Ytr[va] - P) ** 2).sum(0) / np.where(ss > 0, ss, np.nan)
    best = np.nanargmax(np.where(np.isfinite(score), score, -np.inf), axis=0) if folds else np.full(Ytr.shape[1], 7)
    pred = np.zeros((Xte.shape[0], Ytr.shape[1]))
    for i in np.unique(best):
        cols = np.where(best == i)[0]
        W, G = _ridge_fit(Xtr, Ytr[:, cols], ALPHAS[i], Ctr)
        pred[:, cols] = _ridge_predict(Xte, Cte, W, G)
    cv = score[best, np.arange(Ytr.shape[1])] / max(1, len(folds))
    return pred, ALPHAS[best], cv


def _metrics(y, p, binary: bool) -> dict:
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    out = {}
    ok = np.isfinite(y)
    y, p = y[ok], p[ok]
    out["n_test_target"] = int(ok.sum())
    if binary:
        out["test_auc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan
    else:
        ss = ((y - y.mean()) ** 2).sum()
        out["test_r2"] = float(1 - ((y - p) ** 2).sum() / ss) if ss > 0 else np.nan
        out["test_spearman"] = float(spearmanr(y, p)[0]) if np.std(y) > 0 and np.std(p) > 0 else np.nan
    return out


# External feature sets for the probes (e.g. Granite embeddings), set by --extra-features: npz files
# with "key" (lat|lon|time_utc, as below), optional "datasets" (the evaluation sets they are for; samples
# of different sets can share a key) and one or more 2-D arrays named "<model>/<variant>". A sample
# without a finite row is left out of `common`, so every feature set is scored on the same samples.
EXTRA_FEATURES: list[Path] = []
POOL_RADII: list[int] = [1]      # --pool-radii: E1 neighbourhoods (1 = the 3 x 3 cells; 2 = 5 x 5; 5 = 11 x 11)
EMB_DIR: Path | None = None       # --embeddings-from TAG: read embeddings_*.npz of another evaluation
# --concat "stage1_A/e1+stage1_D5/e1": feature sets made by joining existing ones column-wise (each column
# is standardised by the probe, one ridge penalty for the whole vector). Named as given.
CONCAT: list[str] = []
# --with-paces nophys: the embeddings of another context setting (embeddings_<window>_<pace>.npz) added as
# feature sets '<run>/<level>@<pace>' next to the usual ones, so every probe step compares them directly
WITH_PACES: list[str] = []
MODIS_ONLY = ("modisa_oc",)       # --pace modis: the context holds MODIS-Aqua observations only


BASELINES = ("meta", "meta_rff", "site_season")   # where-and-when only: no imagery
STATION_RES = 0.05                                 # degrees: the eDNA / SFER stations are distinct at 0.01-0.05


def station_of(lat: np.ndarray, lon: np.ndarray, res: float = STATION_RES) -> np.ndarray:
    return np.array([f"{int(np.floor(a / res))}_{int(np.floor(o / res))}" for a, o in zip(lat, lon)])


def where_when_baselines(lat: np.ndarray, lon: np.ndarray, doy: np.ndarray, n_per_scale: int = 128,
                         seed: int = 20261130) -> tuple[np.ndarray, np.ndarray]:
    """Location-and-season baselines (no imagery), stronger than the linear `meta`:
    meta_rff     random Fourier features of (lat, lon, sin doy, cos doy) at length scales 0.05, 0.2,
                 0.5 and 2 degrees (seasonal scale ~ the same share of the annual circle): a smooth
                 nonlinear map of where x when, which ridge can fit to any station-season pattern
    site_season  one-hot station (0.05 degree cell), one-hot month, and station x (sin, cos doy): a
                 per-station mean and seasonal cycle, i.e. memorising repeated stations
    Built from coordinates and dates only (no labels), so test rows are no leak."""
    rng = np.random.default_rng(seed)
    z = np.c_[lat, lon, np.sin(doy) * 2.0, np.cos(doy) * 2.0]   # 1 rad of season ~ 2 degrees
    parts = []
    for ell in (0.05, 0.2, 0.5, 2.0):
        W = rng.normal(0, 1 / ell, (z.shape[1], n_per_scale))
        b = rng.uniform(0, 2 * np.pi, n_per_scale)
        parts.append(np.sqrt(2 / n_per_scale) * np.cos(z @ W + b))
    rff = np.concatenate(parts, 1)
    st = station_of(lat, lon)
    us = sorted(set(st))
    S = (st[:, None] == np.array(us)[None, :]).astype(float)
    month = np.minimum((doy / (2 * np.pi) * 12).astype(int), 11)
    M = (month[:, None] == np.arange(12)[None, :]).astype(float)
    site_season = np.concatenate([S, M, S * np.sin(doy)[:, None], S * np.cos(doy)[:, None]], 1)
    return rff, site_season


def probe_inputs(cfg, out_dir: Path, window: str, paces, seq_covariates_mode: str = "both", log=print):
    """Per evaluation set (one window): features aligned to the labelled samples, targets and masks,
    shared by the probes and the robustness step. Yields dicts with: ds, df, fsets {(features,
    pace): X}, C (sequencing covariates or None), settings (covariate settings to report), tcols,
    Y (transformed targets, all samples), common (samples where every feature set exists),
    groups (cross-validation groups), n_pace {pace: PACE observations in the 3 x 3 cells}."""
    import pandas as pd

    emb = {}
    for pace in paces:
        f = (EMB_DIR or out_dir) / f"embeddings_{window}_{pace}.npz"
        if f.exists():
            emb[pace] = dict(np.load(f, allow_pickle=False))
    extra = [dict(np.load(p, allow_pickle=False)) for p in EXTRA_FEATURES]
    with_emb = {}
    for wp in WITH_PACES:
        f = (EMB_DIR or out_dir) / f"embeddings_{window}_{wp}.npz"
        if f.exists():
            with_emb[wp] = dict(np.load(f, allow_pickle=False))
        else:
            log(f"probes: --with-paces {wp}: no {f.name}")
    if not emb:
        log(f"probes: no embeddings for window {window}; run --steps embed first")
        return
    key_index = {k: i for i, k in enumerate(next(iter(emb.values()))["key"])}
    for f in matched_files(cfg, log):
        df = pd.read_csv(f, dtype={"sample_id": str})
        ds = df["dataset"].iloc[0]
        df["key"] = df["lat"].round(5).astype(str) + "|" + df["lon"].round(5).astype(str) + "|" + df["time_utc"].astype(str)
        df = df[df["key"].isin(key_index)].reset_index(drop=True)
        if df.empty:  # dataset not embedded in this window (WINDOWS[...]["datasets"])
            continue
        ix = df["key"].map(key_index).to_numpy()
        t = pd.to_datetime(df["time_utc"], utc=True)
        doy = 2 * np.pi * t.dt.day_of_year.to_numpy() / 365.25
        meta = np.c_[df["lat"], df["lon"], np.sin(doy), np.cos(doy)]
        rff, site_season = where_when_baselines(df["lat"].to_numpy(float), df["lon"].to_numpy(float), doy)
        fsets: dict[tuple[str, str], np.ndarray] = {}
        for pace, e in emb.items():
            fsets[("meta", pace)] = meta
            fsets[("meta_rff", pace)] = rff
            fsets[("site_season", pace)] = site_season
            fsets[("raw", pace)] = np.arcsinh(e["raw"][ix] / 5e-4)
            for k, v in e.items():
                if "__" in k:
                    fsets[(k.replace("__", "/"), pace)] = v[ix]
            for wp, ew in with_emb.items():          # --with-paces: e.g. stage2_P/e1@nophys next to stage2_P/e1
                wpos = {k: i for i, k in enumerate(ew["key"])}
                rows = df["key"].map(wpos)
                for k, v in ew.items():
                    if "__" in k:
                        X = np.full((len(df), v.shape[1]), np.nan, "f8")
                        ok = rows.notna().to_numpy()
                        X[ok] = v[rows[ok].astype(int).to_numpy()]
                        fsets[(k.replace("__", "/") + f"@{wp}", pace)] = X
        for ex in extra:
            if "datasets" in ex and ds not in set(ex["datasets"].tolist()):
                continue
            pos = {k: i for i, k in enumerate(ex["key"])}
            rows = df["key"].map(pos)
            if rows.notna().sum() == 0:      # this external set does not cover the dataset
                continue
            for name, v in ex.items():
                if name in ("key", "datasets"):
                    continue
                X = np.full((len(df), v.shape[1]), np.nan, dtype="f8")
                ok = rows.notna().to_numpy()
                X[ok] = v[rows[ok].astype(int).to_numpy()]
                for pace in emb:
                    fsets[(name, pace)] = X
            log(f"probes {ds}/{window}: extra features {', '.join(k for k in ex if k not in ('key', 'datasets'))}: "
                f"{int(np.isfinite(X).all(1).sum())} of {len(df)} samples")
        for pace in emb:                             # --concat, after the extra features (e.g. A/e1+pisces/po4)
            for spec in CONCAT:
                parts = spec.split("+")
                if all((q, pace) in fsets for q in parts):
                    fsets[(spec, pace)] = np.concatenate([fsets[(q, pace)] for q in parts], axis=1)
                else:
                    log(f"probes {ds}/{window}/{pace}: --concat {spec}: missing "
                        f"{[q for q in parts if (q, pace) not in fsets]}; skipped")
        # raw: a band missing for a sample (sensor range) -> fill with the training mean of that band
        common = np.ones(len(df), bool)
        for (name, pace), X in fsets.items():
            if name == "raw":
                common &= np.isfinite(X).any(1)
            elif name != "meta":
                common &= np.isfinite(X).all(1)
        # sequencing covariates (eDNA): settings to report, and the 'seq' baseline (covariates only)
        C = seq_covariates(df)
        settings = ["none"]
        if C is not None:
            settings = {"on": ["seq"], "off": ["none"], "both": ["seq", "none"]}[seq_covariates_mode]
            if "seq" in settings:
                common &= np.isfinite(C).all(1)
                for pace in emb:
                    fsets[("seq", pace)] = np.zeros((len(df), 0))
        tcols = target_columns(df)
        Y = np.column_stack([transform_target(c, df[c].to_numpy(float)) for c in tcols]) if tcols \
            else np.zeros((len(df), 0))
        groups = np.array([group_of(ds, s, tt, la, lo) for s, tt, la, lo in
                           zip(df["sample_id"], df["time_utc"], df["lat"].astype(float), df["lon"].astype(float))])
        n_pace = {pace: e["n_pace"][ix] for pace, e in emb.items()}
        yield {"ds": ds, "df": df, "fsets": fsets, "C": C, "settings": settings, "tcols": tcols, "Y": Y,
               "common": common, "groups": groups, "n_pace": n_pace}


def usable_targets(Y: np.ndarray, tr: np.ndarray) -> np.ndarray:
    """A target may be missing for some samples (SFER Chl: 13%): each target uses the samples where
    it is measured; it must have >= 20 training values with spread."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return (np.isfinite(Y[tr]).sum(0) >= 20) & (np.nanstd(np.where(np.isfinite(Y[tr]), Y[tr], np.nan), axis=0) > 0)


def sd_ratio(Y: np.ndarray, tr: np.ndarray, te: np.ndarray) -> np.ndarray:
    """Test spread relative to training spread: R^2 is not meaningful when the test labels are
    nearly constant (18S NMF k15/k20 component 10 is almost absent in 2024: ratio 0.07-0.10)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanstd(Y[te], axis=0) / np.nanstd(Y[tr], axis=0)


def fit_predict(name: str, X: np.ndarray, Y: np.ndarray, tr: np.ndarray, groups: np.ndarray, C=None, Xp=None):
    """Ridge probes fitted on the training samples `tr`, predictions for every sample. Targets sharing
    one pattern of measured training samples are fitted together. Xp: features to predict from (default
    X; e.g. MODIS-only embeddings of the same samples, standardised with X's training statistics).
    Returns (pred, alphas, cv R^2, training samples per target)."""
    X = X.astype(float)
    Xp = X if Xp is None else Xp.astype(float)
    if name == "raw":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mu = np.nanmean(X[tr], axis=0)
        mu = np.where(np.isfinite(mu), mu, 0.0)
        X = np.where(np.isfinite(X), X, mu)
        Xp = np.where(np.isfinite(Xp), Xp, mu)
    patterns: dict[bytes, list[int]] = {}
    for j in range(Y.shape[1]):
        patterns.setdefault(np.isfinite(Y[tr, j]).tobytes(), []).append(j)
    pred = np.full(Y.shape, np.nan)
    alphas, cv = np.full(Y.shape[1], np.nan), np.full(Y.shape[1], np.nan)
    n_tr = np.zeros(Y.shape[1], int)
    for cols in patterns.values():
        yt = Y[tr][:, cols]
        fin = np.isfinite(yt).all(1)
        pr, al, cvs = ridge_probe(X[tr][fin], yt[fin], groups[tr][fin], Xp,
                                  Ctr=None if C is None else C[tr][fin], Cte=C)
        pred[:, cols], alphas[cols], cv[cols], n_tr[cols] = pr, al, cvs, fin.sum()
    return pred, alphas, cv, n_tr


def probes(cfg, out_dir: Path, windows, paces, log=print, seq_covariates_mode: str = "both") -> None:
    import pandas as pd

    rows = []
    for window in windows:
        for inp in probe_inputs(cfg, out_dir, window, paces, seq_covariates_mode, log):
            ds, df, fsets, C, settings, groups = (inp[k] for k in ("ds", "df", "fsets", "C", "settings", "groups"))
            tr = (df["label_split"] == "train").to_numpy() & inp["common"]
            te = (df["label_split"] == "test").to_numpy() & inp["common"]
            if tr.sum() < 20 or te.sum() < 5:
                log(f"probes {ds}/{window}: too few samples with features (train {tr.sum()}, test {te.sum()}); skipped")
                continue
            ok_t = usable_targets(inp["Y"], tr)
            tcols = [c for c, o in zip(inp["tcols"], ok_t) if o]
            Y = inp["Y"][:, ok_t]
            sdr = sd_ratio(Y, tr, te)
            pace_ok = (df.get("causal_PACE", pd.Series(0, index=df.index)).fillna(0).to_numpy() >= 1) & te
            for (name, pace), X in fsets.items():
                for cov in settings:
                    if name == "seq" and cov != "seq":
                        continue
                    pred, alphas, cv, n_tr = fit_predict(name, X, Y, tr, groups, C if cov == "seq" else None)
                    for j, c in enumerate(tcols):
                        binary = c.startswith("present_")
                        rec = {"dataset": ds, "window": window, "pace": pace, "features": name, "covariates": cov,
                               "target": c,
                               "family": target_family(c), "n_train": int(n_tr[j]), "n_test": int(te.sum()),
                               "test_sd_ratio": float(sdr[j]),
                               "alpha": float(alphas[j]), "cv_r2": float(cv[j]),
                               **_metrics(Y[te, j], pred[te, j], binary)}
                        if pace_ok.sum() >= 10:
                            sub = _metrics(Y[pace_ok, j], pred[pace_ok, j], binary)
                            rec.update({f"{k}_pace_usable": v for k, v in sub.items()})
                            rec["n_test_pace_usable"] = int(pace_ok.sum())
                        rows.append(rec)
            log(f"probes {ds}/{window}: {len(tcols)} targets, {len(fsets)} feature sets, train {tr.sum()}, "
                f"test {te.sum()} ({pace_ok.sum()} with PACE)")
    if not rows:
        return
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "probes.csv", index=False)
    # summary per target family: targets whose test spread is < 0.25 x the training spread are left
    # out (R^2 undefined in practice; still in probes.csv); median R^2 is the headline (robust to
    # single components), means are kept
    val = [c for c in res.columns if c.startswith("test_") and c != "test_sd_ratio"]
    keys = ["dataset", "family", "window", "pace", "features", "covariates"]
    use = res[~(res["test_sd_ratio"] < 0.25)]
    summ = use.groupby(keys, as_index=False)[val].mean()
    med = use.groupby(keys)[["test_r2"]].median().rename(columns={"test_r2": "test_r2_median"}) \
        if "test_r2" in use else None
    if med is not None:
        summ = summ.merge(med.reset_index(), on=keys, how="left")
    summ = summ.merge(use.groupby(keys).size().rename("n_targets").reset_index(), on=keys, how="left")
    summ.to_csv(out_dir / "probes_summary.csv", index=False)
    excl = res.loc[res["test_sd_ratio"] < 0.25, ["dataset", "target", "test_sd_ratio"]].drop_duplicates(["dataset", "target"])
    if len(excl):
        log("Left out of the summary (test spread < 0.25 x training spread): "
            + ", ".join(f"{d}/{t} ({r:.2f})" for d, t, r in excl.itertuples(index=False)))
    with_r2 = summ.dropna(subset=["test_r2_median"]) if "test_r2_median" in summ else summ.iloc[:0]
    if len(with_r2):
        # compact table: PACE visible, sequencing covariates where they exist
        tab = with_r2[with_r2["pace"] == "visible"] if (with_r2["pace"] == "visible").any() else with_r2
        has_seq = tab.groupby("dataset")["covariates"].transform(lambda x: (x == "seq").any())
        tab = tab[(tab["covariates"] == "seq") | ~has_seq]
        piv = tab.pivot_table(index=["dataset", "family", "window"], columns="features", values="test_r2_median")
        log("Median test R^2 per target family (PACE visible; eDNA with sequencing covariates). "
            "All settings: probes_summary.csv")
        log(piv.round(3).to_string())
        if "test_auc" in summ and summ["test_auc"].notna().any():
            a = summ[summ["test_auc"].notna() & (summ["pace"] == "visible")]
            log("Mean test AUC (presence targets, PACE visible):")
            log(a.pivot_table(index=["dataset", "family", "window"], columns="features", values="test_auc").round(3).to_string())
    log(f"probes -> {out_dir / 'probes.csv'}, {out_dir / 'probes_summary.csv'}")


# ----------------------------------------------------------------------------- PACE retention
def _pace_cells(cfg, split: str, n_anchors: int, cells_per: int, length: int, sensors, seed: int, log=print):
    """Sequences anchored on PACE observations; per anchor up to `cells_per` cells where the anchor
    spectrum is complete. Yields (obs_visible, obs_hidden, cells, Y [cells, P], heritage [cells, P] | None, wl)."""
    seq = TileSequences(cfg, split=split, mode="retro", length=length, anchors="pace", sensors=sensors,
                        selection="recent", include_300m=True, physics=False, seed=seed)
    te = _obs_maker(cfg, with_ridge=True)
    rng = np.random.default_rng(seed)
    if len(seq) == 0:
        log(f"pace {split}: no PACE anchors")
        return
    take = rng.choice(len(seq), min(n_anchors, len(seq)), replace=False)
    for k in take:
        s = seq[int(k)]
        anchor = next((o for o in s["obs"] if o.get("is_anchor")), None)
        if anchor is None:
            continue
        obs, a_x = [], None
        for o in s["obs"]:
            x = te._obs(o, s["anchor_time"], None)
            if o is anchor:
                a_x = x
                her = te._residual(o, x["wl"], x["values"].astype("f4"), x["band_mask"]) if te.ridge is not None else {}
            x.pop("_raw12", None)
            if x["cell_valid"].any():
                obs.append(_as_context(x))
        if a_x is None:
            continue
        P = len(a_x["wl"])
        full = a_x["band_mask"].reshape(P, -1).all(0)
        cells = np.where(full)[0]
        if cells.size == 0:
            continue
        cells = rng.choice(cells, min(cells_per, cells.size), replace=False)
        Y = a_x["values"].astype("f4").reshape(P, -1)[:, cells].T
        H = None
        if her:
            resid = her["pace_resid"].astype("f4")[:, cells].T
            ok = her["pace_resid_mask"][:, cells].T.all(1)
            H = np.where(ok[:, None], Y - resid, np.nan)
        hidden = [o for o in obs if not o["is_pace"]]
        yield obs, hidden, cells, Y, H, a_x["wl"]


@torch.no_grad()
def _cell_e1(models, obs: list[dict], cells: np.ndarray, device) -> dict[str, np.ndarray]:
    out = {}
    if not obs:
        return {info["run"]: np.full((len(cells), m.d), np.nan, np.float32) for m, info in models}
    bt = to_device(collate([{"obs": obs, "mode": "eval"}]), device)
    amp = dict(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")
    for m, info in models:
        with torch.autocast(**amp):
            z, gmask, _ = m.encode_context(bt)
            e, valid = m.embed_e1(bt, z, gmask)
        e = e[0, torch.as_tensor(cells, device=e.device)].float()
        v = valid[0, torch.as_tensor(cells, device=e.device)]
        e[~v] = float("nan")
        out[info["run"]] = e.cpu().numpy()
    return out


def pace_retention(cfg, models, out_dir: Path, tcfg: dict, n_train: int = 2000, n_test: int = 800, cells_per: int = 32,
                   log=print) -> None:
    import pandas as pd

    device = next(models[0][0].parameters()).device
    length, sensors = int(tcfg["data"]["length"]), tcfg["data"].get("sensors")
    data = {}
    wl_ref = None
    for split, n in (("train", n_train), ("test_temporal", n_test), ("test_geo", n_test)):
        t0 = time.time()
        acc = {"Y": [], "H": [], "anchor": [], **{(r["run"], v): [] for _, r in models for v in ("visible", "hidden")}}
        for a, (obs, hidden, cells, Y, H, wl) in enumerate(_pace_cells(cfg, split, n, cells_per, length, sensors,
                                                                       seed=20261118 + len(split), log=log)):
            if wl_ref is None:
                wl_ref = wl
            if len(wl) != len(wl_ref) or not np.allclose(wl, wl_ref):
                continue
            ev, eh = _cell_e1(models, obs, cells, device), _cell_e1(models, hidden, cells, device)
            acc["Y"].append(Y)
            acc["H"].append(H if H is not None else np.full_like(Y, np.nan))
            acc["anchor"].append(np.full(len(cells), a))
            for _, r in models:
                acc[(r["run"], "visible")].append(ev[r["run"]])
                acc[(r["run"], "hidden")].append(eh[r["run"]])
        if not acc["Y"]:
            continue
        data[split] = {k: np.concatenate(v) for k, v in acc.items()}
        log(f"pace {split}: {len(acc['Y'])} anchors, {len(data[split]['Y']):,} cells, {time.time() - t0:.0f} s")
    if "train" not in data or len(data) < 2:
        log("pace: need training and at least one test split with PACE; skipped")
        return
    tr = data["train"]
    rows = []

    def score(name, setting, split, Yt, P):
        ok = np.isfinite(P).all(1) & np.isfinite(Yt).all(1)
        if ok.sum() < 10:
            return
        err = Yt[ok] - P[ok]
        ss = ((Yt[ok] - Yt[ok].mean(0)) ** 2).sum(0)
        for j, w in enumerate(wl_ref):
            rows.append({"model": name, "setting": setting, "split": split, "wavelength": float(w), "n_cells": int(ok.sum()),
                         "rmse": float(np.sqrt((err[:, j] ** 2).mean())),
                         "r2": float(1 - (err[:, j] ** 2).sum() / ss[j]) if ss[j] > 0 else np.nan})

    mean_spec = tr["Y"].mean(0)
    for split, d in data.items():
        if split == "train":
            continue
        score("train_mean", "-", split, d["Y"], np.broadcast_to(mean_spec, d["Y"].shape))
        score("heritage_ridge", "-", split, d["Y"], d["H"])
    # decoder: identical ridge for every run and setting; alpha chosen on 20% of training anchors
    rng = np.random.default_rng(0)
    anchors = np.unique(tr["anchor"])
    val_a = rng.choice(anchors, max(1, len(anchors) // 5), replace=False)
    is_val = np.isin(tr["anchor"], val_a)
    for _, info in models:
        for setting in ("visible", "hidden"):
            X = tr[(info["run"], setting)]
            ok = np.isfinite(X).all(1)
            if ok.sum() < 50:
                continue
            Xa, Ya = X[ok & ~is_val], tr["Y"][ok & ~is_val]
            Xv, Yv = X[ok & is_val], tr["Y"][ok & is_val]
            mu, sd = Xa.mean(0), Xa.std(0)
            sd[sd < 1e-8] = 1
            best, best_e = ALPHAS[7], np.inf
            for a in ALPHAS:
                W, b = _ridge_fit((Xa - mu) / sd, Ya, a)
                e = (((Xv - mu) / sd @ W + b - Yv) ** 2).mean()
                if e < best_e:
                    best, best_e = a, e
            Xall, Yall = X[ok], tr["Y"][ok]
            mu, sd = Xall.mean(0), Xall.std(0)
            sd[sd < 1e-8] = 1
            W, b = _ridge_fit((Xall - mu) / sd, Yall, best)
            for split, d in data.items():
                if split == "train":
                    continue
                Xt = d[(info["run"], setting)]
                score(info["run"], setting, split, d["Y"], (Xt - mu) / sd @ W + b)
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "pace_retention.csv", index=False)

    def band(w):
        return "UV <400" if w < 400 else "blue 400-500" if w < 500 else "green 500-600" if w < 600 else "red >=600"

    res["band"] = res["wavelength"].map(band)
    summ = res.groupby(["split", "model", "setting", "band"], as_index=False)[["rmse", "r2"]].mean()
    allb = res.groupby(["split", "model", "setting"], as_index=False)[["rmse", "r2"]].mean().assign(band="all")
    summ = pd.concat([allb, summ], ignore_index=True)
    summ.to_csv(out_dir / "pace_retention_summary.csv", index=False)
    log("PACE spectral retention (mean over wavelengths; RMSE in normalised units, lower is better):")
    log(allb.pivot_table(index=["model", "setting"], columns="split", values=["rmse", "r2"]).round(3).to_string())
    log(f"pace -> {out_dir / 'pace_retention.csv'}, {out_dir / 'pace_retention_summary.csv'}")


# ----------------------------------------------------------------------------- main
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=["stage1_A", "stage1_B", "stage1_C"])
    ap.add_argument("--weights", default="final", help="final (falls back to checkpoint) | checkpoint | path")
    ap.add_argument("--tag", default="stage1")
    ap.add_argument("--steps", nargs="+", default=["embed", "probes", "pace"],
                    choices=["embed", "probes", "pace", "robust", "amplitude", "focused", "sensor"])
    ap.add_argument("--robust", nargs="+", default=["rotate", "bootstrap", "pace_era", "retention"],
                    choices=["rotate", "bootstrap", "pace_era", "retention", "spatial", "transfer"], help="parts of --steps robust")
    ap.add_argument("--focused", nargs="+", default=["phyto", "fish"], choices=["phyto", "fish"],
                    help="parts of --steps focused (oefm/model/focused.py)")
    ap.add_argument("--ref", default="stage1_A/e1", help="reference feature set for robustness differences")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--windows", nargs="+", default=["causal", "retro"], choices=sorted(WINDOWS))
    ap.add_argument("--pace", nargs="+", default=["visible", "drop"], choices=["visible", "drop", "modis", "nophys"],
                    help="context settings to embed: PACE visible / dropped; modis = MODIS-Aqua only; "
                         "nophys = stage-2 physics left out")
    ap.add_argument("--with-paces", nargs="*", default=[],
                    help="also probe these embedded settings as '<run>/<level>@<pace>' (e.g. nophys)")
    ap.add_argument("--concat", nargs="*", default=[],
                    help="extra feature sets joining existing ones, e.g. stage1_A/e1+stage1_D5/e1")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="first N evaluation samples only (quick check)")
    ap.add_argument("--pace-anchors", type=int, nargs=2, default=[2000, 800], metavar=("TRAIN", "TEST"))
    ap.add_argument("--seq-covariates", default="both", choices=["on", "off", "both"],
                    help="eDNA probes: sequencing platform/depth as unpenalised covariates: with (on), without "
                         "(off) or both (default)")
    ap.add_argument("--extra-features", nargs="*", default=[],
                    help="npz files of external features (key + '<model>/<variant>' arrays) added to the probes")
    ap.add_argument("--sensor-pairs", type=int, default=400, help="--steps sensor: matched pairs per product pair")
    ap.add_argument("--sensor-max-dt", type=float, default=4.0, help="--steps sensor: max hours between the two observations")
    ap.add_argument("--embeddings-from", default=None,
                    help="tag whose embeddings_*.npz the probes read (default: this tag)")
    args = ap.parse_args(argv)

    cfg = load_config()
    out_dir = cfg.data_root / "runs" / f"eval_{args.tag}"
    global EMB_DIR
    EXTRA_FEATURES[:] = [Path(p) for p in args.extra_features]
    CONCAT[:] = args.concat
    WITH_PACES[:] = args.with_paces
    EMB_DIR = cfg.data_root / "runs" / f"eval_{args.embeddings_from}" if args.embeddings_from else None
    # under `python -m oefm.model.evaluate` this file runs as __main__, while robust.py / focused.py
    # import oefm.model.evaluate: a second module object. Set the options there too, or the robustness
    # step sees no --embeddings-from / --extra-features (jobs 116743/116744: "no embeddings for window").
    import importlib

    _mod = importlib.import_module("oefm.model.evaluate")
    if _mod is not sys.modules[__name__]:
        _mod.EXTRA_FEATURES[:] = EXTRA_FEATURES
        _mod.CONCAT[:] = CONCAT
        _mod.WITH_PACES[:] = WITH_PACES
        _mod.EMB_DIR = EMB_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, tcfg = [], None
    if {"embed", "pace", "amplitude", "sensor"} & set(args.steps):
        for r in args.runs:
            m, info = load_run(cfg, r, args.weights, device)
            models.append((m, info))
            tcfg = tcfg or m.train_config
            print(f"loaded {info['run']}: arm {info['arm']}, step {info['step']:,}, {info['weights']}", flush=True)
        # the tile store (v2 / v3) and its normalisation statistics follow the runs; all must agree
        stores = {(i_m.train_config.get("data") or {}).get("tile_store") or "v2" for i_m, _ in models}
        if len(stores) > 1:
            raise SystemExit(f"runs trained on different tile stores {sorted(stores)}: evaluate them separately")
        from ..loader import set_tile_store

        set_tile_store(cfg, stores.pop())
        same_stats = follow_run_stats(cfg, models)
        if not same_stats:
            skip = sorted({"pace", "amplitude", "sensor"} & set(args.steps))
            if skip:
                print(f"runs normalised with different statistics: steps {skip} skipped (run them per run)", flush=True)
                args.steps = [s for s in args.steps if s not in skip]
        (out_dir / "models.json").write_text(json.dumps([i for _, i in models], indent=1))
    if "embed" in args.steps:
        embed(cfg, models, out_dir, tcfg, args.windows, args.pace, args.batch, args.workers, args.limit)
    if "probes" in args.steps:
        probes(cfg, out_dir, args.windows, args.pace, seq_covariates_mode=args.seq_covariates)
    if "pace" in args.steps:
        pace_retention(cfg, models, out_dir, tcfg, *args.pace_anchors)
    if "robust" in args.steps or "amplitude" in args.steps:
        from . import robust as rb

        if "robust" in args.steps:
            rb.robustness(cfg, out_dir, args.windows, args.robust, ref=args.ref, n_boot=args.n_boot)
        if "amplitude" in args.steps:
            rb.amplitude(cfg, models, out_dir)
    if "focused" in args.steps:
        from .focused import focused

        focused(cfg, out_dir, args.windows, args.focused, n_boot=args.n_boot)
    if "sensor" in args.steps:
        from .sensor_id import sensor_identity

        sensor_identity(cfg, models, out_dir, max_dt_hours=args.sensor_max_dt, n_per_pair=args.sensor_pairs)


if __name__ == "__main__":
    main()
