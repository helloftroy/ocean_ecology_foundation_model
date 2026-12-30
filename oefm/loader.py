"""Training sequences, partitions and masking (step 2.5).

Everything here is computed on the fly from the tile index, the per-granule tile stores and the
physics cube, using config `training`. Changing partitions, sensors, PACE visibility or masking
needs no rebuild.

Partitions
- Imagery (self-supervised pretraining and the PACE spectral-retention test): every observation
  gets a temporal label (train / val / gap / test, config `training.partitions.temporal`) and every
  tile a geographic label (train / geo_test / buffer). A split selects observations by both labels
  *before* windows are formed, so a sequence only ever contains observations of its own split and
  no held-out observation can enter training as context or target.
      train          tiles 'train', times 'train'      (2018 - 2025, incl. unlabeled 2024 PACE)
      val            tiles 'train', times 'val'        (Jan - Feb 2026)
      test_temporal  tiles 'train', times 'test'       (Apr - Oct 2026; March 2026 is unused)
      test_geo       tiles 'geo_test', times 'train'   (independent, geographically blocked)
  The 2024 biological hold-out applies to labels only (`label_split`), not to imagery.
- Labels (downstream probes): `label_split(dataset, time)` -> 'train' | 'test' from
  `training.partitions.labels`.

Samples (`TileSequences.__getitem__`, `sequence_for_point`) are plain dicts of numpy arrays:
    tile_id, anchor_time (UTC seconds), mode, cell (row, col) for point queries
    obs: list (time order) of dicts
        product, family, time (UTC s), dt_hours (relative to the anchor, <= 0 in causal mode),
        wavelength (B,), reflectance (B, 32, 32) float32 NaN where no valid pixel,
        valid (32, 32) bool, valid_weight (32, 32), strict (32, 32) bool, senz (32, 32),
        flags (32, 32) uint32, band_weight (B, 32, 32) red-band angle weights,
        hidden (bool, whole observation), patch_hidden (32, 32) bool, is_anchor, is_pace,
        [reflectance_300m (B, 128, 128), valid_300m] for OLCI when include_300m
    physics: values (D, V, K, K), day_offset (D,) (<= 0), available (D, V) bool, variables,
             hidden (bool)
    static: lon, lat, depth_m (32, 32); physics_static (S, K, K)
    targets (only with targets=True): pisces: values (3,) PO4/NO3/Si mmol m-3 on the anchor day,
             normalized (3,), coverage, source. Auxiliary TARGETS: never part of obs or physics.
Arrays are south-up (row 0 = south), as stored.

Tile stores (`tile_store`): 'v2' (default; the pilot grid, oefm/tiling.py) or 'v3' (catalog_v1,
oefm/tiling3.py; set `training.tile_store: v3`, env OEFM_TILE_STORE=v3, or the run's data.tile_store).
v3 is read into the same sample format, reproducing v2's training-mask reflectance:
  valid       = w_clean > 0 (some pixel finite and passing the product's training mask)
  reflectance = refl_clean where stored (mixed cells), else refl (every contributing pixel clean)
  OLCI        stored at 300 m only: reflectance_300m / valid_300m as above; the 1.2 km cell is the
              w_clean-weighted mean of its 4 x 4 sub-cells (flags OR, sensor zenith mean)
  strict      valid and none of the policy's strict flags in flags_or (conservative: flags_or covers
              every overlapping pixel)
The training tile set is the catalog_v1 tiles whose 1.2 km cell centres touch a config region, each
location once (a tile is kept in the zone that owns its centre). valid_fraction in the v3 index is the
share of cells with clean pixels (v2's meaning; 300 m cells for OLCI). Physics and PISCES targets come
from the v3 cubes (<v3_root>/physics|targets/<phase>/, built by `prep` with OEFM_TILE_STORE=v3); a tile
outside a cube gets physics / targets None. Targets add the 4 x 4 coarse-cell values (stage-2 nutrient
head): pisces.coarse_normalized (3, K, K), pisces.coarse_coverage (K, K).
"""

from __future__ import annotations

import hashlib
import os
import warnings
from collections import OrderedDict
from functools import lru_cache
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .config import Config
from .grid import TileGrid, grids
from .physics import physics_path
from .qcpolicy import red_angle_weight
from .tiling import tiles_root

SPLITS = ("train", "val", "test_temporal", "test_geo")
_DAY = 86400.0
TILE_STORES = ("v2", "v3")


def tile_store(cfg: Config) -> str:
    """'v2' | 'v3': env OEFM_TILE_STORE, else config training.tile_store, else 'v2'."""
    v = os.environ.get("OEFM_TILE_STORE") or (cfg.raw.get("training") or {}).get("tile_store") or "v2"
    if v not in TILE_STORES:
        raise ValueError(f"tile_store must be one of {TILE_STORES}, not {v!r}")
    return str(v)


def tile_cache_path(cfg: Config) -> Path | None:
    """The v3 training tile cache (oefm/tilecache.py): env OEFM_TILE_CACHE, else training.tile_cache, else None."""
    v = os.environ.get("OEFM_TILE_CACHE") or (cfg.raw.get("training") or {}).get("tile_cache")
    if not v:
        return None
    from .config import REPO_ROOT

    p = Path(v)
    return p if p.is_absolute() else REPO_ROOT / p


def set_tile_store(cfg: Config, store: str | None) -> None:
    """Use `store` for this config object (a run's data.tile_store); None leaves it unchanged."""
    if store:
        if store not in TILE_STORES:
            raise ValueError(f"tile_store must be one of {TILE_STORES}, not {store!r}")
        cfg.raw.setdefault("training", {})["tile_store"] = store
        os.environ["OEFM_TILE_STORE"] = store     # wins over the environment; inherited by loader workers


def _ts(d) -> float:
    if isinstance(d, str):
        d = date.fromisoformat(d)
    return datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp()


# ----------------------------------------------------------------------------- partitions
def temporal_labels(cfg: Config, t_unix: np.ndarray) -> np.ndarray:
    """'train' | 'val' | 'gap' | 'test' | 'none' per UTC time (end dates inclusive)."""
    out = np.full(t_unix.shape, "none", dtype=object)
    for name, (a, b) in cfg.raw["training"]["partitions"]["temporal"].items():
        out[(t_unix >= _ts(a)) & (t_unix < _ts(b) + _DAY)] = name
    return out


def geographic_labels(cfg: Config, grid: "TileGrid | list[TileGrid]") -> dict[str, str]:
    """tile_id -> 'train' | 'geo_test' | 'buffer'. Blocks of block_tiles x block_tiles tiles; a
    seeded hash picks test_fraction of the blocks; tiles within buffer_tiles of a test tile (and
    not in a test block) are 'buffer'. Several grids (zones): per zone, the zone in the hash."""
    if isinstance(grid, list):
        out: dict[str, str] = {}
        for gr in grid:
            out.update(geographic_labels(cfg, gr))
        return out
    g = cfg.raw["training"]["partitions"]["geographic"]
    b, frac, buf, seed = int(g["block_tiles"]), float(g["test_fraction"]), int(g["buffer_tiles"]), int(g["seed"])
    blocks = sorted({(int(ix) // b, int(iy) // b) for ix, iy in zip(grid.ix, grid.iy)})

    zp = f"{grid.zone}:" if getattr(grid, "zone", None) else ""

    def h(bk):
        return int(hashlib.sha256(f"{zp}{seed}:{bk[0]}:{bk[1]}".encode()).hexdigest()[:12], 16)

    ranked = sorted(blocks, key=h)
    test_blocks = set(ranked[: max(1, int(round(frac * len(blocks))))])
    lab = {}
    test_xy = {(int(ix), int(iy)) for ix, iy in zip(grid.ix, grid.iy) if (int(ix) // b, int(iy) // b) in test_blocks}
    for tid, ix, iy in zip(grid.ids, grid.ix, grid.iy):
        ix, iy = int(ix), int(iy)
        if (ix // b, iy // b) in test_blocks:
            lab[tid] = "geo_test"
        elif any((ix + a, iy + c) in test_xy for a in range(-buf, buf + 1) for c in range(-buf, buf + 1)):
            lab[tid] = "buffer"
        else:
            lab[tid] = "train"
    return lab


def label_split(cfg: Config, dataset: str, time_utc) -> str:
    """Downstream biological labels: 'train' before test_from, 'test' from it on."""
    spec = cfg.raw["training"]["partitions"]["labels"][dataset]
    t = time_utc if isinstance(time_utc, (int, float)) else datetime.fromisoformat(
        str(time_utc).replace("Z", "+00:00")).timestamp()
    return "test" if t >= _ts(spec["test_from"]) else "train"


# ----------------------------------------------------------------------------- catalog_v1 (v3)
class ZoneTiles:
    """The training tiles of one catalog_v1 zone, with the attributes geographic_labels and
    exclusions.tile_centres use (ids, ix, iy, zone, proj, tile_m, tc)."""

    def __init__(self, zone: str, tile_ids) -> None:
        from . import catalog as C

        z = C.zone_map()[zone]
        self.zone, self.proj, self.tile_m, self.tc = zone, z.proj, float(C.TILE_M), int(C.TILE_CELLS)
        parsed = [C.parse_tile_id(t) for t in tile_ids]
        self.ids = list(tile_ids)
        self.ix = np.array([p[1] for p in parsed], "i4")
        self.iy = np.array([p[2] for p in parsed], "i4")


def label_grids(cfg: Config) -> list:
    """The grids geographic_labels works on: the v2 pilot grids, or the v3 region tiles per zone
    (per domain and zone when regions carry a `domain`)."""
    if tile_store(cfg) == "v3":
        return zone_groups(cfg, v3_region_tiles(cfg))
    return grids(cfg)


def tile_domains(cfg: Config) -> dict[str, str]:
    """tile_id -> training domain ('' without domains). Domains are taken in config order and a
    tile belongs to the first domain whose regions hold it, so every location has one domain."""
    order: list[str] = []
    by: dict[str, list] = {}
    for r in sorted(cfg.regions.values(), key=lambda r: r.key):
        d = r.domain or ""
        by.setdefault(d, []).append(r)
    for r in cfg.regions.values():                  # config order decides which domain wins overlaps
        d = r.domain or ""
        if d not in order:
            order.append(d)
    out: dict[str, str] = {}
    for d in order:
        for t in _region_tiles(tuple(by[d]), 0.05):
            out.setdefault(t, d)
    return out


def zone_groups(cfg: Config, tile_ids) -> list["ZoneTiles"]:
    """ZoneTiles per (domain, zone): geographic blocks are drawn within one domain, so adding a
    domain (J5: the Bio-GO-SHIP corridors) leaves the other domain's held-out blocks unchanged."""
    dom = tile_domains(cfg) if any(r.domain for r in cfg.regions.values()) else {}
    by: dict[tuple[str, str], list[str]] = {}
    for t in tile_ids:
        by.setdefault((dom.get(t, ""), t.split(":")[0]), []).append(t)
    return [ZoneTiles(z, sorted(ts)) for (_, z), ts in sorted(by.items())]


def v3_region_tiles(cfg: Config, step_deg: float = 0.05) -> list[str]:
    """catalog_v1 tiles with a 1.2 km cell centre inside a config region, each kept only in the zone
    that owns its centre (point rule), so a location is in the training set once."""
    regions = tuple(sorted(cfg.regions.values(), key=lambda r: r.key))
    return list(_region_tiles(regions, float(step_deg)))


@lru_cache(maxsize=16)
def _region_tiles(regions: tuple, step_deg: float) -> tuple[str, ...]:
    from . import catalog as C

    out = set()
    for r in regions:
        la = np.arange(r.south, r.north + step_deg, step_deg)
        lo = np.arange(r.west, r.east + step_deg, step_deg)
        LO, LA = np.meshgrid(lo, la)
        for zk in sorted(set(C.zone_of(LA.ravel(), LO.ravel()).tolist()) - {""}):
            z = C.zone_map()[zk]
            x, y = z.proj.forward(LO.ravel(), LA.ravel())
            ix0, ix1 = int(np.floor(x.min() / C.TILE_M)) - 1, int(np.floor(x.max() / C.TILE_M)) + 1
            iy0, iy1 = int(np.floor(y.min() / C.TILE_M)) - 1, int(np.floor(y.max() / C.TILE_M)) + 1
            for iy in range(iy0, iy1 + 1):
                for ix in range(ix0, ix1 + 1):
                    lon, lat = C.tile_lonlat(z, ix, iy)
                    if not r.contains(lon, lat).any():
                        continue
                    clon, clat = C.tile_lonlat(z, ix, iy, n=1)
                    if C.zone_of(clat.ravel(), clon.ravel())[0] == zk:
                        out.add(C.tile_id(zk, ix, iy))
    return tuple(sorted(out))


V3_INDEX_COLUMNS = ["tile_id", "zone", "product", "family", "granule_key", "output_path", "row", "time_utc",
                    "valid_fraction", "clean_fraction", "cover_fraction"]


def v3_index(cfg: Config, tiles=None):
    """v3 tile observations (index/tile_observations_<phase>.parquet of `training.v3_phases`, default
    this config's phase), restricted to `tiles`; valid_fraction = clean_fraction (v2's meaning)."""
    import pandas as pd

    from .tiling3 import v3_root

    phases = (cfg.raw.get("training") or {}).get("v3_phases") or [str(cfg.raw.get("phase", "default"))]
    frames = []
    for ph in phases:
        f = v3_root(cfg) / "index" / f"tile_observations_{ph}.parquet"
        if not f.exists():
            raise FileNotFoundError(f"no v3 index {f} (python -m oefm index3)")
        filt = [("tile_id", "in", list(tiles))] if tiles is not None else None
        frames.append(pd.read_parquet(f, columns=V3_INDEX_COLUMNS, filters=filt))
    df = pd.concat(frames, ignore_index=True).drop_duplicates(["granule_key", "tile_id"])
    df = phase_membership(df, dict(zip(phases, frames)), domain_phases(cfg))
    return df.rename(columns={"valid_fraction": "any_valid_fraction"}).rename(columns={"clean_fraction": "valid_fraction"})


def domain_phases(cfg: Config) -> dict:
    """training.domain_phases {domain: [phase, ...]} (2026-12-28, J5p): a domain keeps only the observations
    listed in those phases' indexes. J5 merged pilot_florida_gulf + biogoship_global, so its 'biogoship' domain
    held 1.73 M Gulf / western-Atlantic pilot observations (47 % of its sampling weight) that j5b never had."""
    return {str(k): [str(p) for p in v] for k, v in ((cfg.raw.get("training") or {}).get("domain_phases") or {}).items()}


def phase_membership(df, frames: dict, dphases: dict):
    """Columns in_<phase> (observation listed in that phase's index) for the phases domain_phases names."""
    import pandas as pd

    need = sorted({p for v in dphases.values() for p in v})
    if not need:
        return df
    key = pd.MultiIndex.from_frame(df[["granule_key", "tile_id"]])
    for p in need:
        if p not in frames:
            raise ValueError(f"training.domain_phases names phase {p!r}, not in training.v3_phases {list(frames)}")
        df[f"in_{p}"] = key.isin(pd.MultiIndex.from_frame(frames[p][["granule_key", "tile_id"]]))
    return df


def filter_domain_phases(df, dphases: dict):
    """Drop observations of a domain that are not in any of its allowed phases (needs the domain and in_* columns)."""
    if not dphases or "domain" not in df.columns:
        return df
    import numpy as np

    keep = np.ones(len(df), bool)
    for dom, phs in dphases.items():
        cols = [f"in_{p}" for p in phs]
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"domain_phases for {dom!r}: index lacks {missing} (build the index with v3_index)")
        m = (df["domain"] == dom).to_numpy()
        keep &= ~m | df[cols].any(axis=1).to_numpy()
    return df[keep]


def _block_mean(a: np.ndarray, w: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Weighted k x k block means of a [..., n, n] (NaN = missing) with weights w [n, n]: (mean, weight)."""
    n = w.shape[-1] // k
    ok = np.isfinite(a)
    ww = np.where(ok, w, 0.0)
    num = (np.nan_to_num(a) * ww).reshape(a.shape[:-2] + (n, k, n, k)).sum(axis=(-3, -1))
    den = ww.reshape(a.shape[:-2] + (n, k, n, k)).sum(axis=(-3, -1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan).astype("f4"), den


# ----------------------------------------------------------------------------- v3 observation decoding
def v3_store_attrs(z) -> dict:
    """What decoding one stored tile needs from a v3 granule store's attributes (no training policy)."""
    at = dict(z.attrs)
    ri = at["variables"]["refl"]
    return {"product": str(at["product"]), "scale": float(ri["scale"]), "offset": float(ri["offset"]),
            "n": int(at["cells_per_side"]), "fill": int(at["fill_int16"]), "angle": float(at["angle_scale_deg"]),
            "flag_meanings": list(at["flag_meanings"]), "flag_masks": [int(m) for m in at["flag_masks"]],
            "tile_ids": list(at["tile_ids"]), "wavelength": np.asarray(z["wavelength"][:], dtype="f4")}


def strict_bits(cfg: Config, product: str, meanings, masks) -> np.uint32:
    """OR of the product policy's strict flags' masks."""
    from .qcpolicy import policy

    lut = dict(zip(meanings, masks))
    strict = 0
    for f in policy(cfg, product).strict_flags:
        strict |= int(lut.get(f, 0)) & 0xFFFFFFFF
    return np.uint32(strict)


def v3_raw(z, a: dict, j) -> tuple:
    """Stored codes of tile row(s) j at the stored resolution: reflectance int16 (refl_clean where stored,
    fill where w_clean <= 0), w_clean float32, senz int16, flags_or uint32. j: an int or a sorted index array
    (then every array has a leading row axis)."""
    fill = a["fill"]
    get = (lambda name: np.asarray(z[name][j])) if np.isscalar(j) else (lambda name: np.asarray(z[name].oindex[j]))
    code = get("refl")
    if "refl_clean" in z:
        rc = get("refl_clean")
        code = np.where(rc != fill, rc, code)
    wc = get("w_clean").astype("f4", copy=False)
    code = np.where(np.expand_dims(wc <= 0, -3), np.asarray(fill, code.dtype), code)
    return code, wc, get("senz"), get("flags_or").astype(np.uint32, copy=False)


def v3_decode(a: dict, code: np.ndarray, senz_code: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """int16 codes -> float32 reflectance (NaN = fill) and sensor zenith (deg, NaN = fill)."""
    fill = a["fill"]
    refl = np.where(code == fill, np.nan, code.astype("f4") * np.float32(a["scale"]) + np.float32(a["offset"]))
    senz = np.where(senz_code == fill, np.nan, senz_code.astype("f4") * np.float32(a["angle"]))
    return refl, senz


def v3_to_1200m(a: dict, refl, wc, senz, flags) -> tuple:
    """OLCI (n = 128): w_clean-weighted 4 x 4 block means (flags OR, zenith mean); others unchanged."""
    n = a["n"]
    if n == 32:
        return refl, wc, senz, flags
    k = n // 32
    refl12, _ = _block_mean(refl, wc, k)
    wv = wc.reshape(32, k, 32, k).sum(axis=(1, 3))
    fl = flags.reshape(32, k, 32, k)
    flags = np.bitwise_or.reduce(np.bitwise_or.reduce(fl, axis=3), axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # sub-cells outside the swath
        senz = np.nanmean(senz.reshape(32, k, 32, k), axis=(1, 3)).astype("f4")
    return refl12, wv, senz, flags


def _v3_obs(cfg: Config, r, a: dict, anchor_t: float, refl, wc, senz, flags) -> dict[str, Any]:
    wl = a["wavelength"]
    valid = wc > 0
    return {"product": r["product"], "family": r["family"], "time": float(r["t"]),
            "dt_hours": (float(r["t"]) - anchor_t) / 3600.0, "wavelength": wl,
            "is_pace": r["family"] == "PACE", "hidden": False,
            "granule_key": r["granule_key"], "output_path": r["output_path"],
            "flag_meanings": a["flag_meanings"], "flag_masks": a["flag_masks"],
            "reflectance": refl, "valid": valid, "valid_weight": wc, "senz": senz, "flags": flags,
            "strict": valid & ((flags & a["strict"]) == 0),
            "band_weight": red_angle_weight(cfg, r["product"], wl[:, None, None], senz[None, :, :]),
            "patch_hidden": np.zeros(senz.shape, bool)}


# ----------------------------------------------------------------------------- data access
class _Stores:
    """LRU cache of open per-granule tile stores (zipped Zarr)."""

    def __init__(self, root: Path, size: int = 256) -> None:
        self.root, self.size, self.c = root, size, OrderedDict()

    def get(self, rel: str):
        import zarr

        if rel in self.c:
            self.c.move_to_end(rel)
            return self.c[rel]
        z = zarr.open_group(zarr.ZipStore(str(self.root / rel), mode="r"), mode="r")
        self.c[rel] = z
        if len(self.c) > self.size:
            self.c.popitem(last=False)
        return z


class TileSequences:
    """Sequences of tile observations for one split.

    split: 'train' | 'val' | 'test_temporal' | 'test_geo' | 'all' (no partition filter; used for
           embedding extraction at evaluation points)
    mode: 'causal' (window [t - causal_days, t]) or 'retro' (t +/- retro_half_days)
    window_days: overrides causal_days (causal) or retro_half_days (retro), e.g. 3 for the tight
                 +/- 3 d evaluation matchups
    length: maximum observations per sequence (8 / 16 / 24); the anchor is always kept
    anchors: 'all' (every eligible observation) or 'pace' (PACE observations only: the spectral-
             retention set)
    sensors: products available to the encoder (default training.sensors.include)
    pace: 'visible' | 'hidden' (PACE observations returned with hidden=True) | 'drop' (removed)
    selection: 'recent' (deterministic: the anchor and the most recent / nearest others) or
               'random' (random subset; training augmentation)
    masking: True to apply training.masking, a dict to override it, None/False for no masking
    tiles: v3 only: None (tiles of the config regions), 'all' (every tile in the index) or tile IDs
    """

    def __init__(self, cfg: Config, split: str = "train", mode: str = "causal", length: int = 16,
                 anchors: str = "all", sensors: list[str] | None = None, pace: str = "visible",
                 selection: str = "recent", masking: bool | dict | None = None, include_300m: bool = False,
                 physics: bool = True, targets: bool = False, seed: int = 0, index=None,
                 window_days: float | None = None, tiles=None) -> None:
        import pandas as pd

        if split not in SPLITS + ("all",):
            raise ValueError(f"split must be one of {SPLITS + ('all',)}")
        self.cfg, self.split, self.mode, self.length = cfg, split, mode, int(length)
        self.pace, self.selection, self.include_300m = pace, selection, include_300m
        tr = cfg.raw["training"]
        self.seq = dict(tr["sequence"])
        if window_days is not None:
            self.seq["causal_days" if mode == "causal" else "retro_half_days"] = float(window_days)
        self.mask_cfg = ({**tr["masking"], **masking} if isinstance(masking, dict) else tr["masking"]) if masking else None
        self.rng = np.random.default_rng(seed)
        self.store = tile_store(cfg)
        if self.store == "v3":
            from .tiling3 import v3_root

            self.root = v3_root(cfg)
            self.stores = _Stores(self.root)
            want = v3_region_tiles(cfg) if tiles is None else (None if tiles == "all" else sorted(tiles))
            df = index if index is not None else v3_index(cfg, want)
            if want is not None:
                df = df[df["tile_id"].isin(set(want))]
            self.grids = zone_groups(cfg, sorted(set(df["tile_id"]) | set(want or [])))
            self.grid = self.grids[0] if self.grids else None
        else:
            self.grids = grids(cfg)
            self.grid = self.grids[0]
            self.root = tiles_root(cfg)
            self.stores = _Stores(cfg.data_root)
            df = index if index is not None else pd.read_parquet(self.root / "index" / "tile_observations.parquet")
        self._attrs: dict[str, dict] = {}
        self.sensors = list(sensors or tr["sensors"]["include"])
        df = df[df["product"].isin(self.sensors)]
        if pace == "drop":
            df = df[df["family"] != "PACE"]
        df = df[df["valid_fraction"] >= float(self.seq["min_valid_fraction"])].copy()
        # seconds since the epoch; independent of the datetime resolution (pandas 3 parses strings at
        # microseconds, so .astype("int64") / 1e9 would be 1,000 times too small)
        df["t"] = ((pd.to_datetime(df["time_utc"], utc=True, format="ISO8601") - pd.Timestamp(0, tz="UTC"))
                   / pd.Timedelta(seconds=1)).astype("f8")
        from .exclusions import drop_excluded

        df = drop_excluded(cfg, df, self.grids)          # e.g. the 2024-04-08 eclipse (processing.exclude_windows)
        df["t_label"] = temporal_labels(cfg, df["t"].to_numpy())
        geo = geographic_labels(cfg, self.grids)
        df["g_label"] = df["tile_id"].map(geo).fillna("none")
        self.geo = geo
        if self.store == "v3" and any(r.domain for r in cfg.regions.values()):
            df["domain"] = df["tile_id"].map(tile_domains(cfg)).fillna("")
            df = filter_domain_phases(df, domain_phases(cfg))
        if split != "all":
            want_g, want_t = {"train": ("train", "train"), "val": ("train", "val"),
                              "test_temporal": ("train", "test"), "test_geo": ("geo_test", "train")}[split]
            df = df[(df["g_label"] == want_g) & (df["t_label"] == want_t)]
        self.obs = df.sort_values(["tile_id", "t"]).reset_index(drop=True)
        self.cache = None
        if self.store == "v3" and tile_cache_path(cfg):
            from .tilecache import TileCache

            self.cache = TileCache(tile_cache_path(cfg), cfg)
            self.obs = self.cache.attach(self.obs)
        self._by_tile = {k: g.index.to_numpy() for k, g in self.obs.groupby("tile_id", sort=False)}
        self._times = self.obs["t"].to_numpy()
        cand = self.obs if anchors == "all" else self.obs[self.obs["family"] == "PACE"]
        self.anchors = self._eligible(cand.index.to_numpy())
        self._phys = None
        self.physics_on = physics
        self.targets_on = targets
        self._tg = None

    # ------------------------------------------------------------------ windows
    def _window(self, rows: np.ndarray, t: float) -> np.ndarray:
        if self.mode == "causal":
            lo, hi = t - float(self.seq["causal_days"]) * _DAY, t
        else:
            h = float(self.seq["retro_half_days"]) * _DAY
            lo, hi = t - h, t + h
        times = self._times[rows]
        a, b = np.searchsorted(times, lo, "left"), np.searchsorted(times, hi, "right")
        return rows[a:b]

    def _eligible(self, cand: np.ndarray) -> np.ndarray:
        keep = []
        need = int(self.seq["min_observations"])
        tiles = self.obs["tile_id"].to_numpy()
        for i in cand:
            rows = self._by_tile[tiles[i]]
            if self._window(rows, self._times[i]).size >= need:
                keep.append(i)
        return np.asarray(keep, dtype=int)

    def __len__(self) -> int:
        return int(self.anchors.size)

    def _select(self, win: np.ndarray, anchor: int) -> np.ndarray:
        if win.size <= self.length:
            return win
        others = win[win != anchor]
        if self.selection == "random":
            pick = self.rng.choice(others, self.length - 1, replace=False)
        else:
            d = np.abs(self._times[others] - self._times[anchor])
            pick = others[np.argsort(d, kind="stable")[: self.length - 1]]
        return np.sort(np.r_[pick, anchor])

    # ------------------------------------------------------------------ reading
    def _read_obs(self, i: int, anchor_t: float, cell: tuple[int, int] | None = None) -> dict[str, Any]:
        if self.store == "v3":
            return self._read_obs_v3(i, anchor_t)
        r = self.obs.iloc[i]
        z = self.stores.get(r["output_path"])
        j = int(r["row"])
        wl = np.asarray(z["wavelength"][:], dtype="f4")
        refl = np.asarray(z["reflectance"][j])
        wv = np.asarray(z["w_valid"][j])
        senz = np.asarray(z["senz"][j])
        o = {"product": r["product"], "family": r["family"], "time": float(r["t"]),
             "dt_hours": (float(r["t"]) - anchor_t) / 3600.0, "wavelength": wl, "reflectance": refl,
             "valid": wv > 0, "valid_weight": wv, "strict": np.asarray(z["w_strict"][j]) > 0, "senz": senz,
             "flags": np.asarray(z["flags_or"][j]),
             "band_weight": red_angle_weight(self.cfg, r["product"], wl[:, None, None], senz[None, :, :]),
             "is_pace": r["family"] == "PACE", "hidden": False, "patch_hidden": np.zeros(senz.shape, bool),
             "granule_key": r["granule_key"], "output_path": r["output_path"],
             "flag_meanings": list(z.attrs["flag_meanings"]), "flag_masks": list(z.attrs["flag_masks"])}
        if self.include_300m and "reflectance_300m" in z:
            o["reflectance_300m"] = np.asarray(z["reflectance_300m"][j])
            o["valid_300m"] = np.asarray(z["w_valid_300m"][j]) > 0
        return o

    def _store_attrs(self, rel: str, z) -> dict:
        a = self._attrs.get(rel)
        if a is None:
            a = v3_store_attrs(z)
            a["strict"] = strict_bits(self.cfg, a["product"], a["flag_meanings"], a["flag_masks"])
            self._attrs[rel] = a
            if len(self._attrs) > 1024:
                self._attrs.pop(next(iter(self._attrs)))
        return a

    def _read_obs_v3(self, i: int, anchor_t: float) -> dict[str, Any]:
        """One v3 tile observation in the v2 sample format (module docstring). From the tile cache
        (oefm/tilecache.py) when the observation is in it (same arrays, one read), else the granule store."""
        r = self.obs.iloc[i]
        rel = r["output_path"]
        cf = int(r["cache_file"]) if self.cache is not None else -1
        if cf >= 0 and (not self.include_300m or self.cache.coded(cf)):   # OLCI 300 m (training, evaluation): stores
            a, refl, wc, senz, flags = self.cache.read(cf, int(r["cache_rec"]), int(r["cache_attrs"]))
            return _v3_obs(self.cfg, r, a, anchor_t, refl, wc, senz, flags)
        z = self.stores.get(rel)
        a = self._store_attrs(rel, z)
        j = int(r["row"])
        if j >= len(a["tile_ids"]) or a["tile_ids"][j] != r["tile_id"]:
            raise RuntimeError(f"v3 index row {j} of {rel} is not tile {r['tile_id']} (store holds "
                               f"{len(a['tile_ids'])} tiles): stale index; run `python -m oefm index3` (prunes it)")
        code, wc, sz, flags = v3_raw(z, a, j)
        refl, senz = v3_decode(a, code, sz)
        extra = {}
        if a["n"] != 32 and self.include_300m:            # OLCI: 300 m stored, 1.2 km built here
            extra = {"reflectance_300m": refl, "valid_300m": wc > 0}
        refl, wc, senz, flags = v3_to_1200m(a, refl, wc, senz, flags)
        o = _v3_obs(self.cfg, r, a, anchor_t, refl, wc, senz, flags)
        o.update(extra)
        return o

    def _physics(self, tile_id: str, anchor_t: float) -> dict[str, Any] | None:
        if not self.physics_on:
            return None
        if self._phys is None:
            import zarr

            p = physics_path(self.cfg)
            if not p.exists():
                self.physics_on = False
                return None
            z = zarr.open_group(str(p), mode="r")
            self._phys = (z, date.fromisoformat(z.attrs["day0"]), {t: k for k, t in enumerate(z.attrs["tile_ids"])})
        z, day0, tix = self._phys
        if tile_id not in tix:
            return None
        n = int(self.seq["physics_lookback_days"])
        d_anchor = (datetime.fromtimestamp(anchor_t, timezone.utc).date() - day0).days
        d_from = d_anchor - n + 1
        a, b = max(0, d_from), min(z["values"].shape[0], d_anchor + 1)
        k = tix[tile_id]
        vals = np.full((n,) + z["values"].shape[2:], np.nan, dtype="f4")
        if b > a:
            vals[a - d_from: b - d_from] = z["values"][a:b, k]
        return {"values": vals, "day_offset": np.arange(-n + 1, 1), "available": np.isfinite(vals).any(axis=(2, 3)),
                "variables": [v["name"] for v in z.attrs["variables"]], "hidden": False, "norm": z.attrs.get("norm"),
                "static": np.asarray(z["static"][k])}

    def _targets(self, tile_id: str, anchor_t: float) -> dict[str, Any] | None:
        if not self.targets_on:
            return None
        if self._tg is None:
            import zarr

            from .targets import targets_path

            p = targets_path(self.cfg)
            if not p.exists():
                self.targets_on = False
                return None
            z = zarr.open_group(str(p), mode="r")
            self._tg = (z, date.fromisoformat(z.attrs["day0"]), {t: k for k, t in enumerate(z.attrs["tile_ids"])})
        z, day0, tix = self._tg
        d = (datetime.fromtimestamp(anchor_t, timezone.utc).date() - day0).days
        if not 0 <= d < z["values"].shape[0] or tile_id not in tix:
            return None
        k = tix[tile_id]
        out = {"values": np.asarray(z["values"][d, k]), "normalized": np.asarray(z["normalized"][d, k]),
               "coverage": float(z["coverage"][d, k]), "source": int(z["source"][d]),
               "variables": list(z.attrs["variables"])}
        if "normalized_coarse" in z:
            out["coarse_normalized"] = np.asarray(z["normalized_coarse"][d, k])
            out["coarse_coverage"] = np.asarray(z["coverage_coarse"][d, k])
        return {"pisces": out}

    def _static(self, tile_id: str) -> dict[str, np.ndarray]:
        import zarr

        if self.store == "v3":                 # bathymetry not in catalog_v1 yet (stage 2, L3)
            from . import catalog as C

            zk, ix, iy = C.parse_tile_id(tile_id)
            lon, lat = C.tile_lonlat(C.zone_map()[zk], ix, iy)
            return {"lon": lon.astype("f4"), "lat": lat.astype("f4"), "depth_m": np.full(lon.shape, np.nan, "f4")}

        if not hasattr(self, "_st"):
            z = zarr.open_group(zarr.ZipStore(str(self.root / "grid" / "static.zarr.zip"), mode="r"), mode="r")
            self._st = (z, {t: k for k, t in enumerate(z.attrs["tile_ids"])})
        z, tix = self._st
        k = tix[tile_id]
        return {"lon": np.asarray(z["lon"][k]), "lat": np.asarray(z["lat"][k]), "depth_m": np.asarray(z["depth_m"][k])}

    def _assemble(self, tile_id: str, rows: np.ndarray, anchor_t: float, anchor_row: int | None) -> dict[str, Any]:
        obs = [self._read_obs(int(i), anchor_t) for i in rows]
        for i, o in zip(rows, obs):
            o["is_anchor"] = anchor_row is not None and int(i) == int(anchor_row)
            if self.pace == "hidden" and o["is_pace"]:
                o["hidden"] = True
        s = {"tile_id": tile_id, "anchor_time": anchor_t, "mode": self.mode, "split": self.split, "obs": obs,
             "physics": self._physics(tile_id, anchor_t), "static": self._static(tile_id),
             "targets": self._targets(tile_id, anchor_t)}
        if self.mask_cfg:
            apply_masking(s, self.mask_cfg, self.rng)
        return s

    def __getitem__(self, k: int) -> dict[str, Any]:
        i = int(self.anchors[k])
        tile = self.obs.at[i, "tile_id"]
        win = self._window(self._by_tile[tile], self._times[i])
        return self._assemble(tile, self._select(win, i), float(self._times[i]), i)

    # ------------------------------------------------------------------ evaluation points
    def sequence_for_point(self, lat: float, lon: float, time_utc: str | float) -> dict[str, Any] | None:
        """Sequence around a sample time for the tile containing (lat, lon); no anchor observation.
        mode 'causal': [t - causal_days, t]; 'retro': t +/- retro_half_days; the `length` observations
        nearest in time are kept. Use split='all' so partitions do not filter imagery at evaluation
        points."""
        t = time_utc if isinstance(time_utc, (int, float)) else datetime.fromisoformat(
            str(time_utc).replace("Z", "+00:00")).timestamp()
        if self.store == "v3":
            from . import catalog as C

            tile, row, col = C.point_tile(float(lat), float(lon))
            return self._point_sequence(tile, (int(row), int(col)), t)
        s, gr = -1, self.grid
        for gr in self.grids:   # zones: the first whose tile set contains the point
            x, y = gr.proj.forward(np.array([lon]), np.array([lat]))
            s = int(gr.slots(x, y)[0])
            if s >= 0:
                break
        if s < 0:
            return None
        n = gr.tc
        tile = gr.ids[s // (n * n)]
        return self._point_sequence(tile, ((s % (n * n)) // n, s % n), t)

    def _point_sequence(self, tile: str, cell: tuple[int, int], t: float) -> dict[str, Any]:
        rows = self._by_tile.get(tile, np.zeros(0, int))
        if self.mode == "retro":
            lo, hi = t - float(self.seq["retro_half_days"]) * _DAY, t + float(self.seq["retro_half_days"]) * _DAY
        else:
            lo, hi = t - float(self.seq["causal_days"]) * _DAY, t
        win = rows[(self._times[rows] >= lo) & (self._times[rows] <= hi)]
        if win.size > self.length:
            win = win[np.argsort(np.abs(t - self._times[win]), kind="stable")[: self.length]]
        out = self._assemble(tile, np.sort(win), float(t), None)
        out["cell"] = cell
        return out

    # ------------------------------------------------------------------ summary
    def summary(self) -> dict[str, Any]:
        a = self.obs.loc[self.anchors]
        years = (a["t"] // (365.25 * _DAY) + 1970).astype(int)
        return {"split": self.split, "mode": self.mode, "tiles": int(a["tile_id"].nunique()),
                "anchors": int(len(a)), "pace_anchors": int((a["family"] == "PACE").sum()),
                "anchors_by_year": {int(k): int(v) for k, v in years.value_counts().sort_index().items()},
                "observations": int(len(self.obs)),
                **({"anchors_by_domain": {str(k): int(v) for k, v in a["domain"].value_counts().sort_index().items()}}
                   if "domain" in a.columns else {}),
                "first": str(a["time_utc"].min()) if len(a) else None, "last": str(a["time_utc"].max()) if len(a) else None}


# ----------------------------------------------------------------------------- masking
def apply_masking(s: dict[str, Any], m: dict[str, Any], rng: np.random.Generator) -> None:
    """The five masking types (Objective 3), keeping >= min_visible_observations real observations
    visible. Sets obs['hidden'], obs['patch_hidden'] and physics['hidden'] in place."""
    obs = s["obs"]
    fams = sorted({o["family"] for o in obs})
    if len(fams) > 1 and rng.random() < m["drop_sensor_prob"]:
        f = fams[rng.integers(len(fams))]
        for o in obs:
            if o["family"] == f:
                o["hidden"] = True
    for o in obs:
        if rng.random() < m["drop_time_prob"]:
            o["hidden"] = True
    if any(o["is_pace"] for o in obs) and any(not o["is_pace"] for o in obs) and rng.random() < m["pace_mask_prob"]:
        for o in obs:
            if o["is_pace"]:
                o["hidden"] = True
    need = int(m["min_visible_observations"])
    hidden = [k for k, o in enumerate(obs) if o["hidden"]]
    rng.shuffle(hidden)
    while sum(not o["hidden"] for o in obs) < min(need, len(obs)) and hidden:
        obs[hidden.pop()]["hidden"] = False
    p = int(m["spatial_patch_cells"])
    for o in obs:
        if o["hidden"]:
            continue
        n = o["valid"].shape[0]
        g = n // p
        pick = rng.random((g, g)) < m["spatial_patch_ratio"]
        o["patch_hidden"] = np.kron(pick, np.ones((p, p), bool))[:n, :n]
    if s.get("physics") is not None and rng.random() < m["physics_mask_prob"]:
        s["physics"]["hidden"] = True
