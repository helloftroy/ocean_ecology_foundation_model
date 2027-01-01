"""Training data for the model: loader samples -> transformed tensors, masking, batching.

Per sequence (design document "Masking sampler"), one mode is drawn:
    whole view 40%   all observations of one sensor or product (PACE half the time when present)
    time step  30%   25-50% of the observations
    spatial    20%   4-6 rectangles per observation covering ~40% of its cells
    future     10%   every observation with dt > 0 (retrospective windows)
Whole-view masking draws the hidden view uniformly over the view groups present (MODIS Rrs,
VIIRS Rrs (all three platforms), OLCI Rrs, PACE Rrs, PACE rhos), not over observations.
At least one optical observation keeps visible cells. Each observation gets two cell masks:
ctx_cells (visible to the context encoder) and tgt_cells (to predict). Spectral dropout keeps a
random 20-100% of PACE bands in the context copy only.

Batches group observations by product (one band set per group) so the tokenizer runs once per
group. Values are transformed with the frozen training statistics (oefm/normstats.py).

Stage 2 (config `stage2`, arm A): `physics` adds each sequence's daily physics (90 days x V variables
x 4 x 4 coarse cells, transformed and z-scored with the cube's training statistics) and bathymetry as
an INPUT, dropped for a whole sequence with probability `physics_dropout` (modality dropout, so the
encoder also works without physics); `nutrients` adds the PISCES PO4 / NO3 targets per coarse cell
(normalised log, coarse coverage >= 0.5) for the auxiliary nutrient head. Nutrients are never inputs.

`phys_recon` (2026-12-28, Granite-style SST): physics variables `phys_recon_vars` (default [0] = sst) also
become a masked, reconstructed channel. Per sequence the target is each coarse cell's anchor-day value
(z-scored like the input). When the physics input is present, a random share U(phys_mask_lo, phys_mask_hi)
of the coarse cells is hidden (every variable, every day of those cells, so nothing leaks) and only those
cells are targets; when the input is dropped for the whole sequence (physics_dropout), or never given
(`physics_input: false`, the SST-as-target-only arm), every cell is a target. The model predicts the
targets from E1 pooled per coarse cell (linear head, net.Model.phys_recon_loss).

`phys_recon_summaries` (2027-01-01, default [anchor]): further targets per hidden cell from the 90-day
history of the same variables (mean7 / mean30 / mean90, trend30 = last week minus the week a month earlier),
so E1 must carry the thermal history, not only today's value (oefm.model.data.phys_summaries).

`balance: modality_domain` (loss config): each sequence carries its training domain (Florida / corridors)
so the reconstruction loss is averaged per (sensor family, domain) before the weighted mean.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..config import Config
from ..inspect import QUALITY_FLAGS
from ..loader import TileSequences
from ..normstats import FAMILY, stats_dir
from ..spectral import GRID_NM, Normalizer, nominal_fwhm, srf_matrix

MODES = (("view", 0.4), ("time", 0.3), ("spatial", 0.2), ("future", 0.1))


def quality_channels(flags: np.ndarray, meanings: list[str], masks: list[int]) -> np.ndarray:
    lut = dict(zip(meanings, masks))
    return np.stack([((flags & np.uint32(lut.get(f, 0))) != 0) if lut.get(f) else np.zeros(flags.shape, bool)
                     for f in QUALITY_FLAGS]).astype(np.uint8)


MODIS_REF_WL = np.array([412.0, 443.0, 469.0, 488.0, 531.0, 547.0, 555.0, 645.0, 667.0, 678.0])


def reference_target(o: dict, raw: np.ndarray, src_wl: np.ndarray, norm: Normalizer) -> dict | None:
    """E2 training target (design document): a hidden PACE or OLCI observation SRF-convolved onto
    MODIS-Aqua's ocean bands, encoded alone at its own dt; a target-only pseudo-observation with the
    MODIS band signature, so the predictor learns the reference query used for E2."""
    from ..spectral import convolve

    flat = np.where(np.isfinite(raw), raw, np.nan).reshape(len(src_wl), -1).T              # [1024, C]
    h = convolve(src_wl, flat, MODIS_REF_WL, nominal_fwhm("MODIS", MODIS_REF_WL))            # [1024, 10]
    y, bm = norm.transform("rrs", MODIS_REF_WL, h.T.reshape(len(MODIS_REF_WL), 32, 32))
    cells = bm.any(0).ravel() & o["tgt_cells"]
    if not cells.any():
        return None
    return {"product": "modisa_oc", "family": "MODIS", "view": "rrs", "olci": False, "wl": MODIS_REF_WL,
            "fwhm": nominal_fwhm("MODIS", MODIS_REF_WL), "values": y.astype(np.float16), "band_mask": bm,
            "band_mask_ctx": bm, "quality": o["quality"], "cell_valid": bm.any(0).ravel(),
            "raw_mean": np.nanmean(np.where(bm, h.T.reshape(len(MODIS_REF_WL), 32, 32), np.nan), axis=0).ravel()
            if bm.any() else np.zeros(1024), "dt_days": o["dt_days"], "is_pace": False,
            "ctx_cells": np.zeros(1024, bool), "tgt_cells": cells, "synthetic": True}


NUTRIENTS = (0, 1)        # PO4, NO3 of the PISCES targets (po4, no3, si): the stage-2 nutrient head
DEPTH_SCALE = 100.0       # bathymetry token input: asinh(depth / 100 m)


def physics_item(ph: dict | None) -> dict | None:
    """Loader physics (values [D, V, K, K], static [S, K, K], norm) -> model input:
    values [V, K*K, D] float16 (z-scored, 0 where missing), mask [V, K*K, D], static [S, K*K]."""
    if ph is None:
        return None
    from ..physics import transform_values

    vals = np.asarray(ph["values"], "f8")                       # [D, V, K, K]
    norm = ph.get("norm") or {}
    out = np.empty_like(vals)
    for i, name in enumerate(ph["variables"]):
        nm = norm.get(name, {})
        x = transform_values(vals[:, i], nm.get("transform"))
        out[:, i] = (x - float(nm.get("mean", 0.0))) / float(nm.get("std", 1.0))
    d, v, k, _ = out.shape
    out = out.transpose(1, 2, 3, 0).reshape(v, k * k, d)
    mask = np.isfinite(out)
    st = np.asarray(ph.get("static", np.full((1, k, k), np.nan)), "f8").reshape(-1, k * k)
    return {"values": np.where(mask, out, 0.0).astype(np.float16), "mask": mask,
            "static": np.nan_to_num(np.arcsinh(st / DEPTH_SCALE)).astype(np.float32), "static_mask": np.isfinite(st)}


PHYS_SUMMARIES = ("anchor", "mean7", "mean30", "mean90", "trend30")


def phys_summaries(vals: np.ndarray, mask: np.ndarray, names) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruction targets from the daily physics of the target variables (vals / mask [Vr, KK, D], z-scored,
    last day = anchor day) -> [Vr * S, KK] values and mask, summary-major (all variables of the first summary
    first). anchor = the anchor-day value; meanN = mean over the last N days (>= N / 2 valid days); trend30 = mean
    of the last 7 days minus the mean of days -37 .. -31 (>= 4 valid days in each): the month's warming / cooling."""
    def wmean(lo, hi, need):
        v, m = vals[..., lo:hi], mask[..., lo:hi]
        n = m.sum(-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            mu = np.where(m, v, 0.0).sum(-1) / np.maximum(n, 1)
        return mu, n >= need

    d = vals.shape[-1]
    out_v, out_m = [], []
    for s in names:
        if s == "anchor":
            v, m = vals[..., -1], mask[..., -1]
        elif s.startswith("mean") and s[4:].isdigit():
            k = min(int(s[4:]), d)
            v, m = wmean(d - k, d, max(1, k // 2))
        elif s == "trend30":
            a, ma = wmean(d - 7, d, 4)
            b, mb = wmean(max(0, d - 37), max(0, d - 30), 4)
            v, m = a - b, ma & mb & (d >= 37)
        else:
            raise ValueError(f"stage2.phys_recon_summaries: unknown '{s}' (known: {PHYS_SUMMARIES})")
        out_v.append(np.where(m, v, 0.0))
        out_m.append(m)
    return np.concatenate(out_v).astype(np.float32), np.concatenate(out_m)


def nutrient_item(tg: dict | None, min_coverage: float = 0.5) -> dict | None:
    """Loader targets -> nutrient head targets: values [2, K*K] (normalised log PO4, NO3), mask."""
    if tg is None or "coarse_normalized" not in (tg.get("pisces") or {}):
        return None
    p = tg["pisces"]
    v = np.asarray(p["coarse_normalized"], "f4")[list(NUTRIENTS)].reshape(len(NUTRIENTS), -1)
    m = np.isfinite(v) & (np.asarray(p["coarse_coverage"]).reshape(1, -1) >= min_coverage)
    return {"values": np.where(m, v, 0.0).astype(np.float32), "mask": m}


def sample_mask(obs: list[dict], rng: np.random.Generator, modes=MODES) -> str:
    """Set o['ctx_cells'], o['tgt_cells'] ([1024] bool) on each observation; returns the mode."""
    n = len(obs)
    for o in obs:
        o["ctx_cells"] = o["cell_valid"].copy()
        o["tgt_cells"] = np.zeros(1024, bool)
    names, probs = zip(*modes)
    mode = rng.choice(names, p=np.asarray(probs) / sum(probs))
    groups = sorted({o["family"] for o in obs})
    if mode == "view" and len(groups) < 2:
        mode = "time"
    if mode == "future" and not any(o["dt_days"] > 0 for o in obs):
        mode = "time"
    if mode == "time" and n < 2:
        mode = "spatial"
    hide = np.zeros(n, bool)
    if mode == "view":
        pick = groups[rng.integers(len(groups))]
        hide = np.array([o["family"] == pick for o in obs])
    elif mode == "time":
        k = max(1, int(round(rng.uniform(0.25, 0.5) * n)))
        hide[rng.choice(n, min(k, n - 1), replace=False)] = True
    elif mode == "future":
        hide = np.array([o["dt_days"] > 0 for o in obs])
    if mode != "spatial" and hide.all():
        hide[rng.integers(n)] = False
    for o, h in zip(obs, hide):
        if h:
            o["tgt_cells"] = o["cell_valid"].copy()
            o["ctx_cells"] = np.zeros(1024, bool)
    if mode == "spatial":
        for o in obs:
            r = np.zeros((32, 32), bool)
            for _ in range(int(rng.integers(4, 7))):
                area = 0.4 * 1024 / 5
                h = int(np.clip(round(math.sqrt(area) * rng.uniform(0.6, 1.6)), 2, 24))
                w = int(np.clip(round(area / h), 2, 24))
                y, x = int(rng.integers(0, 33 - h)), int(rng.integers(0, 33 - w))
                r[y:y + h, x:x + w] = True
            rr = r.ravel()
            o["tgt_cells"] = o["cell_valid"] & rr
            o["ctx_cells"] = o["cell_valid"] & ~rr
    if not any(o["ctx_cells"].any() for o in obs):  # keep >= 1 optical observation visible
        o = obs[int(rng.integers(n))]
        o["ctx_cells"], o["tgt_cells"] = o["cell_valid"].copy(), np.zeros(1024, bool)
    return str(mode)


class TrainData(torch.utils.data.Dataset):
    """Wraps TileSequences: one item = one masked training sequence (numpy)."""

    def __init__(self, cfg: Config, tcfg: dict, split: str = "train", seed: int = 0) -> None:
        d = tcfg["data"]
        self.cfg, self.tcfg = cfg, tcfg
        s2 = tcfg.get("stage2") or {}
        self.physics, self.nutrients = bool(s2.get("physics")), bool(s2.get("nutrients"))
        self.physics_dropout = float(s2.get("physics_dropout", 0.3))
        self.phys_recon = bool(s2.get("phys_recon"))
        self.phys_input = bool(s2.get("physics_input", True))
        self.phys_recon_vars = [int(v) for v in s2.get("phys_recon_vars", [0])]
        self.phys_mask = (float(s2.get("phys_mask_lo", 0.25)), float(s2.get("phys_mask_hi", 1.0)))
        self.phys_summaries = list(s2.get("phys_recon_summaries", ["anchor"]))
        if self.phys_recon and not self.physics:
            raise ValueError("stage2.phys_recon needs stage2.physics=true (the cube supplies the targets); "
                             "use stage2.physics_input=false for SST as a target only")
        self.seq = TileSequences(cfg, split=split, mode=d["mode"], length=d["length"], sensors=d.get("sensors"),
                                 selection="random" if split == "train" else "recent", include_300m=True,
                                 physics=self.physics, targets=self.nutrients, seed=seed)
        if len(self.seq) == 0:
            raise RuntimeError(f"no '{split}' training sequences (0 anchors): check the tile index, the partitions in "
                               f"config training.partitions and the observation times; summary {self.seq.summary()}")
        self.norm = Normalizer.load(stats_dir(cfg) / "normstats.json")
        rp = stats_dir(cfg) / "pace_ridge.npz"
        self.ridge = dict(np.load(rp)) if (tcfg["arm"] in ("C", "D") and rp.exists()) else None
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.weights = self._weights(d)

    def _weights(self, d: dict) -> np.ndarray:
        """Sampling weights over anchors: balanced by month, PACE era raised to pace_era_share; with
        training domains (J5) and `domain_share` {domain: share}, balanced within each domain and each
        domain then given its share (domains missing from domain_share keep their natural share)."""
        a = self.seq.obs.loc[self.seq.anchors]
        share = d.get("domain_share")
        if not share or "domain" not in a.columns:
            return self._weights_one(a, d)
        dom = a["domain"].to_numpy()
        present = sorted(set(dom))
        unknown = [k for k in share if k not in present]
        if unknown:
            raise RuntimeError(f"domain_share names domains without anchors {unknown}; present {present}")
        natural = {k: float((dom == k).mean()) for k in present}
        rest = [k for k in present if k not in share]
        left = max(0.0, 1.0 - sum(float(v) for v in share.values()))
        tot_rest = sum(natural[k] for k in rest)
        target = {k: float(share[k]) if k in share else (left * natural[k] / tot_rest if tot_rest else 0.0)
                  for k in present}
        w = np.zeros(len(a))
        for k in present:
            m = dom == k
            w[m] = self._weights_one(a[m], d) * target[k]
        return w / w.sum()

    def _weights_one(self, a, d: dict) -> np.ndarray:
        import pandas as pd

        t = pd.to_datetime(a["t"], unit="s", utc=True)
        month = t.dt.month.to_numpy()
        w = 1.0 / np.bincount(month, minlength=13)[month]
        pace0 = pd.Timestamp(str(self.cfg.raw["training"]["partitions"]["pace_start"]), tz="UTC")
        era = (t >= pace0).to_numpy()
        share = float(d.get("pace_era_share", 0.3))
        if era.any() and (~era).any():
            w[era] *= share / w[era].sum()
            w[~era] *= (1 - share) / w[~era].sum()
        return w / w.sum()

    def __len__(self) -> int:
        return len(self.seq)

    def _obs(self, o: dict, anchor_t: float, rng) -> dict:
        view = "surface" if o["product"].endswith("sfrefl") else "rrs"
        wl = o["wavelength"].astype("f8")
        fam = FAMILY[o["product"]]
        olci = "reflectance_300m" in o
        raw = o["reflectance_300m"] if olci else o["reflectance"]
        valid_px = o["valid_300m"] if olci else o["valid"]
        y, bm = self.norm.transform(view, wl, raw)
        bm &= valid_px[None]
        cell_valid = (bm.reshape(len(wl), 32, 4, 32, 4).any(axis=(0, 2, 4)) if olci else bm.any(0)).ravel()
        q = quality_channels(o["flags"], o["flag_meanings"], o["flag_masks"])
        r12 = np.where(o["valid"][None], o["reflectance"], np.nan)
        with np.errstate(invalid="ignore"):
            raw_mean = np.nan_to_num(np.nanmean(np.where(np.isfinite(r12), r12, np.nan), axis=0)).ravel() \
                if np.isfinite(r12).any() else np.zeros(1024)
        out = {"product": o["product"], "family": "SURFACE" if view == "surface" else fam, "view": view, "olci": olci, "wl": wl, "fwhm": nominal_fwhm(fam, wl),
               "values": y.astype(np.float16), "band_mask": bm, "quality": q, "cell_valid": cell_valid,
               "raw_mean": raw_mean.astype(np.float32), "_raw12": r12,
               "dt_days": (o["time"] - anchor_t) / 86400.0, "is_pace": o["is_pace"] and view == "rrs"}
        if out["is_pace"] and self.ridge is not None:
            out.update(self._residual(o, wl, y, bm))
        return out

    def _residual(self, o, wl, y, bm) -> dict:
        r = self.ridge
        raw = np.where(o["valid"][None], o["reflectance"], np.nan).reshape(len(wl), -1).T      # [1024, P]
        if raw.shape[1] != r["conv"].shape[0]:
            return {}
        ok = np.isfinite(raw)
        mass = ok.astype("f4") @ r["conv"]
        full = r["conv"].sum(0)
        h = np.where(mass >= 0.8 * full, (np.where(ok, raw, 0) @ r["conv"]) / np.maximum(mass, 1e-12) * full, np.nan)
        ht, hv = self.norm.transform("rrs", r["heritage_wl"], h.T)
        recon = (ht.T - r["mu_h"]) @ r["W"] + r["mu_p"]                                          # [1024, P]
        p = y.reshape(len(wl), -1).T
        m = bm.reshape(len(wl), -1).T & hv.all(0)[:, None]
        return {"pace_resid": (p - recon).T.astype(np.float16), "pace_resid_mask": m.T}

    def _phys_recon(self, ph: dict | None, rng) -> dict:
        """Physics input with hidden coarse cells + the anchor-day targets of the hidden cells."""
        it = physics_item(ph)
        if it is None:
            return {}
        # [Vr * S, KK]: anchor-day value (default) and optional summaries of the 90-day history
        v, m = phys_summaries(it["values"].astype(np.float32)[self.phys_recon_vars],
                              it["mask"][self.phys_recon_vars], getattr(self, "phys_summaries", ["anchor"]))
        kk = v.shape[1]
        out = {}
        if self.phys_input and rng.random() >= self.physics_dropout:
            hide = rng.random(kk) < rng.uniform(*self.phys_mask)
            if not hide.any():
                hide[int(rng.integers(kk))] = True
            it["values"][:, hide, :] = 0
            it["mask"][:, hide, :] = False
            out["physics"] = it
            m = m & hide[None, :]
        out["phys_tgt"] = {"values": np.where(m, v, 0.0).astype(np.float32), "mask": m}
        return out

    def __getitem__(self, k: int) -> dict[str, Any]:
        rng = np.random.default_rng((self.seed, k, int(self.rng.integers(1 << 31))))
        s = self.seq[int(k)]
        obs = [self._obs(o, s["anchor_time"], rng) for o in s["obs"]]
        obs = [o for o in obs if o["cell_valid"].any()]
        if not obs:
            return {"obs": [], "mode": "none"}
        mk = self.tcfg["masking"]
        mode = sample_mask(obs, rng, tuple(tuple(m) for m in mk["modes"]))
        # E2: in a share of sequences, a synthetic MODIS-band target from a hidden PACE or OLCI obs
        if rng.random() < float(mk.get("e2_reference_prob", 0.0)):
            src = [o for o in obs if o["family"] in ("PACE", "OLCI") and o["view"] == "rrs" and o["tgt_cells"].any()]
            if src:
                o = src[int(rng.integers(len(src)))]
                ref = reference_target(o, o["_raw12"], o["wl"], self.norm)
                if ref is not None:
                    obs.append(ref)
                    mode += "+e2ref"
        for o in obs:
            o.pop("_raw12", None)
        lo, hi = self.tcfg["masking"]["pace_band_keep"]
        for o in obs:
            o["band_mask_ctx"] = o["band_mask"]
            if o["is_pace"]:
                keep = rng.random(len(o["wl"])) < rng.uniform(lo, hi)
                keep[rng.integers(len(keep))] = True
                o["band_mask_ctx"] = o["band_mask"] & keep[:, None, None]
        item = {"obs": obs, "mode": mode, "tile_id": s["tile_id"]}
        if "domain" in self.seq.obs.columns:
            item["domain"] = str(self.seq.obs.at[int(self.seq.anchors[int(k)]), "domain"])
        if self.phys_recon:
            item.update(self._phys_recon(s.get("physics"), rng))
        elif self.physics and rng.random() >= self.physics_dropout:
            item["physics"] = physics_item(s.get("physics"))
        if self.nutrients:
            item["nutrients"] = nutrient_item(s.get("targets"))
        return item


def collate(items: list[dict]) -> dict:
    """Group observations by product across the batch; numpy -> torch (CPU)."""
    items = [it for it in items if it["obs"]]
    B = len(items)
    T = max(len(it["obs"]) for it in items) if items else 1
    groups: dict[str, dict] = {}
    for b, it in enumerate(items):
        for t, o in enumerate(it["obs"]):
            g = groups.setdefault(o["product"], {"product": o["product"], "family": o["family"], "view": o["view"], "olci": o["olci"],
                                                 "wl": o["wl"], "fwhm": o["fwhm"], "is_pace": o["is_pace"], "rows": []})
            g["rows"].append((b, t, o))
    out = []
    for g in groups.values():
        rows = g.pop("rows")
        os_ = [r[2] for r in rows]
        grid = GRID_NM  # one 340-2300 nm grid for every view; the view type conditions the generator
        gg = {**g, "view": 1 if g["view"] == "surface" else 0,
              "wl": torch.tensor(g["wl"], dtype=torch.float32),
              "srf": torch.tensor(srf_matrix(g["wl"], g["fwhm"], grid), dtype=torch.float32),
              "grid": torch.tensor(grid, dtype=torch.float32),
              "seq": torch.tensor([r[0] for r in rows]), "slot": torch.tensor([r[1] for r in rows]),
              "values": torch.from_numpy(np.stack([o["values"] for o in os_])),
              "band_mask": torch.from_numpy(np.stack([o["band_mask"] for o in os_])),
              "band_mask_ctx": torch.from_numpy(np.stack([o["band_mask_ctx"] for o in os_])),
              "quality": torch.from_numpy(np.stack([o["quality"] for o in os_])),
              "raw_mean": torch.from_numpy(np.stack([np.asarray(o["raw_mean"], np.float32) for o in os_])),
              "cell_valid": torch.from_numpy(np.stack([o["cell_valid"] for o in os_])),
              "ctx_cells": torch.from_numpy(np.stack([o["ctx_cells"] for o in os_])),
              "tgt_cells": torch.from_numpy(np.stack([o["tgt_cells"] for o in os_])),
              "dt": torch.tensor([o["dt_days"] for o in os_], dtype=torch.float32)}
        if g["is_pace"] and all("pace_resid" in o for o in os_):
            gg["pace_resid"] = torch.from_numpy(np.stack([o["pace_resid"] for o in os_]))
            gg["pace_resid_mask"] = torch.from_numpy(np.stack([o["pace_resid_mask"] for o in os_]))
        out.append(gg)
    res = {"B": B, "T": T, "groups": out, "modes": [it["mode"] for it in items],
           "domains": [it.get("domain", "") for it in items]}
    ph = [it.get("physics") for it in items]
    if any(p is not None for p in ph):
        ref = next(p for p in ph if p is not None)
        z = {k: np.zeros_like(v) for k, v in ref.items()}
        res["phys"] = {k: torch.from_numpy(np.stack([(p or z)[k] for p in ph])) for k in ref}
    nu = [it.get("nutrients") for it in items]
    if any(n is not None for n in nu):
        ref = next(n for n in nu if n is not None)
        z = {k: np.zeros_like(v) for k, v in ref.items()}
        res["nut"] = {k: torch.from_numpy(np.stack([(n or z)[k] for n in nu])) for k in ref}
    pt = [it.get("phys_tgt") for it in items]
    if any(p is not None for p in pt):
        ref = next(p for p in pt if p is not None)
        z = {k: np.zeros_like(v) for k, v in ref.items()}
        res["phys_tgt"] = {k: torch.from_numpy(np.stack([(p or z)[k] for p in pt])) for k in ref}
    return res


def to_device(batch: dict, device) -> dict:
    gs = []
    for g in batch["groups"]:
        gs.append({k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in g.items()})
    out = {**batch, "groups": gs, "device": device, "dtype": torch.float32}
    for key in ("phys", "nut", "phys_tgt"):
        if key in batch:
            out[key] = {k: v.to(device, non_blocking=True) for k, v in batch[key].items()}
    return out
