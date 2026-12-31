"""Training tile cache: v3 tile observations as fixed-size records in a few flat files (2026-12-29).

Why: a training sequence holds ~16 observations, each in a different granule's zipped Zarr store. Reading
one costs a zip directory, a group and five array-metadata reads before its few KB of data (loader profile
L1: ~62 % of the time is that overhead), and 4 concurrent loaders cap at ~33 sequences/s whether they get
32 or 96 CPUs (loader steps 2-3): the file system's small-file / metadata rate is the limit. The cache
reads each granule once (granule-major) and writes every observation it holds as one contiguous record,
so the loader does one `pread` per observation.

Records hold exactly what `TileSequences._read_obs_v3` computes before building the sample dict:
- 32-cell products (MODIS, VIIRS, PACE): the stored int16 codes after the training-mask merge
  (refl_clean where stored, fill where w_clean <= 0), w_clean float32, senz int16, flags_or uint32;
  decoded at read time with the same expression -> bit-identical arrays.
- OLCI (300 m stored): the 1.2 km float32 result (block means, flags OR, zenith mean). With include_300m
  (TrainData and evaluation read OLCI at 300 m) OLCI is read from the stores; every other product from the cache.
  (Before 2026-12-30 include_300m bypassed the cache for every product, so the C2 / D throughput tests never used it.)
Per granule attributes (wavelengths, scale/offset/fill, flag names/masks) are kept once per distinct set; the
training policy's strict bits are recomputed from the config at load time.

Layout: <cache>/shard_<k>/{meta.json, index.npz, <product>_<bands>_<c|f>.bin}. Shards partition the granules
(md5 of the store path), so an array job builds them independently; a shard is written to shard_<k>.tmp and
renamed when complete (a rerun skips finished shards). Observations missing from the cache are read from
the granule stores as before, so a cache built for one config serves any config.
A product's .bin files may be deleted (2026-12-31: OLCI, never read in training since include_300m reads it at
300 m from the stores); their observations then count as not cached and are read from the stores.

Use: env OEFM_TILE_CACHE=<cache dir> (or training.tile_cache). Build / check:
    python -m oefm.tilecache build --out DIR --shard K --shards N     (OEFM_CONFIG selects the observations)
    python -m oefm.tilecache check --cache DIR --n 2000               (cache vs stores, bit for bit)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from .config import Config, load_config

VERSION = 1
ROW_BITS = 20


def record_dtype(coded: bool, nb: int) -> np.dtype:
    c = "i2" if coded else "f4"
    return np.dtype([("refl", c, (nb, 32, 32)), ("wc", "f4", (32, 32)), ("senz", c, (32, 32)), ("flags", "u4", (32, 32))])


def shard_of(path: str, shards: int) -> int:
    return int(hashlib.md5(path.encode()).hexdigest()[:8], 16) % shards


def _attrs_key(a: dict) -> str:
    return json.dumps({k: (np.asarray(a[k]).tolist() if k == "wavelength" else a[k])
                       for k in ("product", "scale", "offset", "n", "fill", "angle", "flag_meanings",
                                 "flag_masks", "wavelength")}, sort_keys=True)


def cache_observations(cfg: Config):
    """Every observation TileSequences(split='all') would read for this config (the anchor search is limited to
    PACE to keep it fast; the observation table does not depend on it)."""
    from .loader import TileSequences

    os.environ.pop("OEFM_TILE_CACHE", None)
    return TileSequences(cfg, split="all", anchors="pace", physics=False).obs


def _log(msg: str) -> None:
    print(msg, flush=True)


def build(cfg: Config, out: Path, shard: int, shards: int, obs=None, log=_log) -> Path | None:
    from .loader import _Stores, v3_decode, v3_raw, v3_store_attrs, v3_to_1200m
    from .tiling3 import v3_root

    out = Path(out)
    final = out / f"shard_{shard:03d}"
    if (final / "meta.json").exists():
        log(f"shard {shard}: done already ({final})")
        return final
    t0 = time.time()
    obs = cache_observations(cfg) if obs is None else obs
    paths = obs["output_path"].to_numpy()
    mine = np.array([shard_of(p, shards) == shard for p in paths]) if len(paths) else np.zeros(0, bool)
    sub = obs.loc[mine, ["output_path", "row", "tile_id", "product"]]
    groups = sub.groupby("output_path", sort=True)
    log(f"shard {shard}/{shards}: {len(sub):,} of {len(obs):,} observations in {groups.ngroups:,} granule stores "
        f"({time.time() - t0:.0f} s to list)")
    tmp = out / f"shard_{shard:03d}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    stores = _Stores(v3_root(cfg), size=4)
    files: dict[tuple, dict] = {}
    handles = {}
    attrs: dict[str, int] = {}
    attr_list: list[dict] = []
    path_ids, rows_o, file_o, rec_o, attr_o = [], [], [], [], []
    path_list: list[str] = []
    nbytes = 0
    for g, (rel, df) in enumerate(groups):
        z = stores.get(rel)
        a = v3_store_attrs(z)
        rows = np.unique(df["row"].to_numpy().astype(int))
        want = dict(zip(df["row"].astype(int), df["tile_id"]))
        bad = [j for j in rows if j >= len(a["tile_ids"]) or a["tile_ids"][j] != want[j]]
        if bad:
            raise RuntimeError(f"{rel}: index rows {bad[:5]} do not match the store's tile_ids (stale index)")
        if np.any(rows >= 1 << ROW_BITS):
            raise RuntimeError(f"{rel}: row >= 2**{ROW_BITS}")
        ak = _attrs_key(a)
        if ak not in attrs:
            attrs[ak] = len(attr_list)
            attr_list.append(json.loads(ak))
        code, wc, sz, fl = v3_raw(z, a, rows)
        coded = a["n"] == 32
        nb = code.shape[1]
        key = (a["product"], nb, coded)
        if key not in files:
            name = f"{a['product']}_{nb}_{'c' if coded else 'f'}.bin"
            files[key] = {"file": name, "product": a["product"], "bands": nb, "coded": coded, "records": 0}
            handles[key] = open(tmp / name, "wb")
        rec = np.zeros(len(rows), record_dtype(coded, nb))
        if coded:
            rec["refl"], rec["wc"], rec["senz"], rec["flags"] = code, wc, sz, fl
        else:
            for q in range(len(rows)):
                refl, senz = v3_decode(a, code[q], sz[q])
                rec["refl"][q], rec["wc"][q], rec["senz"][q], rec["flags"][q] = v3_to_1200m(a, refl, wc[q], senz, fl[q])
        handles[key].write(rec.tobytes())
        nbytes += rec.nbytes
        fi = list(files).index(key)
        start = files[key]["records"]
        files[key]["records"] += len(rows)
        path_list.append(rel)
        path_ids.append(np.full(len(rows), g, "i4"))
        rows_o.append(rows.astype("i4"))
        file_o.append(np.full(len(rows), fi, "i2"))
        rec_o.append(np.arange(start, start + len(rows), dtype="i8"))
        attr_o.append(np.full(len(rows), attrs[ak], "i4"))
        if (g + 1) % 500 == 0:
            el = time.time() - t0
            log(f"  {g + 1:,}/{groups.ngroups:,} stores, {sum(len(r) for r in rows_o):,} records, "
                f"{nbytes / 1e9:.1f} GB, {el / 60:.1f} min")
    for h in handles.values():
        h.close()
    cat = (lambda xs, dt: np.concatenate(xs) if xs else np.zeros(0, dt))
    np.savez(tmp / "index.npz", paths=np.asarray(path_list, dtype=str), path_id=cat(path_ids, "i4"),
             row=cat(rows_o, "i4"), file_id=cat(file_o, "i2"), rec=cat(rec_o, "i8"), attrs=cat(attr_o, "i4"))
    (tmp / "meta.json").write_text(json.dumps({"version": VERSION, "shard": shard, "shards": shards,
                                               "config": str(cfg.path), "files": list(files.values()),
                                               "attrs": attr_list, "records": int(sum(len(r) for r in rows_o)),
                                               "bytes": int(nbytes), "seconds": round(time.time() - t0, 1)}))
    tmp.rename(final)
    log(f"shard {shard}: {sum(len(r) for r in rows_o):,} records, {nbytes / 1e9:.2f} GB, "
        f"{(time.time() - t0) / 60:.1f} min -> {final}")
    return final


class TileCache:
    """Read side: attach cache positions to an observation table, read one record per observation."""

    def __init__(self, root, cfg: Config) -> None:
        import pandas as pd

        from .loader import strict_bits

        self.root = Path(root)
        metas = sorted(self.root.glob("shard_*/meta.json"))
        metas = [m for m in metas if not m.parent.name.endswith(".tmp")]
        if not metas:
            raise FileNotFoundError(f"tile cache {self.root}: no finished shard (python -m oefm.tilecache build)")
        self.files: list[tuple[Path, np.dtype, bool]] = []
        self.attrs: list[dict] = []
        path_id: dict[str, int] = {}
        keys, fil, rec, att = [], [], [], []
        for m in metas:
            meta = json.loads(m.read_text())
            if meta.get("version") != VERSION:
                raise ValueError(f"{m}: cache version {meta.get('version')} != {VERSION}")
            f0, a0 = len(self.files), len(self.attrs)
            for f in meta["files"]:
                self.files.append((m.parent / f["file"], record_dtype(bool(f["coded"]), int(f["bands"])), bool(f["coded"])))
            for a in meta["attrs"]:
                a = dict(a, wavelength=np.asarray(a["wavelength"], dtype="f4"))
                a["strict"] = strict_bits(cfg, a["product"], a["flag_meanings"], a["flag_masks"])
                self.attrs.append(a)
            ix = np.load(m.parent / "index.npz")
            gids = np.empty(len(ix["paths"]), "i8")
            for k, p in enumerate(ix["paths"]):
                gids[k] = path_id.setdefault(str(p), len(path_id))
            keys.append((gids[ix["path_id"]] << ROW_BITS) | ix["row"].astype("i8"))
            fil.append(ix["file_id"].astype("i4") + f0)
            rec.append(ix["rec"])
            att.append(ix["attrs"] + a0)
        self.path_id = path_id
        self.key_index = pd.Index(np.concatenate(keys))
        self.file_of, self.rec_of, self.attr_of = np.concatenate(fil), np.concatenate(rec), np.concatenate(att)
        self._fd: dict[int, int] = {}
        self._pid = os.getpid()

    def __len__(self) -> int:
        return len(self.key_index)

    def attach(self, obs, log=None):
        """obs with cache_file (-1 = not cached), cache_rec, cache_attrs columns."""
        gid = obs["output_path"].map(self.path_id).fillna(-1).to_numpy().astype("i8")
        key = np.where(gid >= 0, (gid << ROW_BITS) | obs["row"].to_numpy().astype("i8"), -1)
        pos = self.key_index.get_indexer(key)
        hit = (pos >= 0) & (gid >= 0)
        present = np.array([f[0].exists() for f in self.files], bool)   # a deleted .bin (e.g. OLCI) = not cached
        hit &= present[np.where(hit, self.file_of[pos], 0)] if len(present) else False
        obs = obs.copy()
        obs["cache_file"] = np.where(hit, self.file_of[pos], -1)
        obs["cache_rec"] = np.where(hit, self.rec_of[pos], -1)
        obs["cache_attrs"] = np.where(hit, self.attr_of[pos], -1)
        (log or _log)(f"tile cache {self.root}: {int(hit.sum()):,} of {len(obs):,} observations cached "
                      f"({hit.mean() if len(obs) else 0:.1%})")
        return obs

    def coded(self, f: int) -> bool:
        """32-cell product (stored codes). False = OLCI 1.2 km floats, which cannot serve include_300m (training)."""
        return self.files[f][2]

    def read(self, f: int, rec: int, ai: int):
        from .loader import v3_decode

        if os.getpid() != self._pid:                 # forked DataLoader worker: own descriptors
            self._fd, self._pid = {}, os.getpid()
        fd = self._fd.get(f)
        path, dt, coded = self.files[f]
        if fd is None:
            fd = self._fd[f] = os.open(path, os.O_RDONLY)
        buf = os.pread(fd, dt.itemsize, rec * dt.itemsize)
        if len(buf) != dt.itemsize:
            raise IOError(f"{path}: short read at record {rec}")
        x = np.frombuffer(buf, dt)[0]
        a = self.attrs[ai]
        if coded:
            refl, senz = v3_decode(a, x["refl"], x["senz"])
        else:
            refl, senz = x["refl"].copy(), x["senz"].copy()
        return a, refl, x["wc"].copy(), senz, x["flags"].copy()


def check(cfg: Config, cache: Path, n: int, seed: int = 0) -> bool:
    """Random cached observations (stratified by product) read via the cache and via the stores: bit-identical?"""
    import pandas as pd

    from .loader import TileSequences

    os.environ["OEFM_TILE_CACHE"] = str(cache)
    seq = TileSequences(cfg, split="all", anchors="pace", physics=False)
    obs = seq.obs
    print("coverage by product:", obs.assign(c=obs["cache_file"] >= 0).groupby("product")["c"].mean().round(4).to_dict())
    rng = np.random.default_rng(seed)
    cached = obs.index[obs["cache_file"] >= 0].to_numpy()
    per = max(1, n // max(1, obs.loc[cached, "product"].nunique()))
    pick = np.concatenate([rng.choice(g.index.to_numpy(), min(per, len(g)), replace=False)
                           for _, g in obs.loc[cached].groupby("product")]) if len(cached) else np.zeros(0, int)
    keys = ("reflectance", "valid", "valid_weight", "senz", "flags", "strict", "band_weight", "wavelength", "patch_hidden")
    bad, tc, ts = [], 0.0, 0.0
    cache_obj = seq.cache
    for i in pick:
        t = float(obs.at[i, "t"])
        seq.cache = cache_obj
        t0 = time.perf_counter()
        o1 = seq._read_obs_v3(int(i), t)
        t1 = time.perf_counter()
        seq.cache = None
        o2 = seq._read_obs_v3(int(i), t)
        t2 = time.perf_counter()
        tc, ts = tc + t1 - t0, ts + t2 - t1
        for k in keys:
            x, y = np.asarray(o1[k]), np.asarray(o2[k])
            if x.dtype != y.dtype or x.shape != y.shape or not np.array_equal(x, y, equal_nan=x.dtype.kind == "f"):
                bad.append((int(i), obs.at[i, "product"], k))
        for k in ("product", "family", "time", "dt_hours", "flag_meanings", "flag_masks", "granule_key", "output_path"):
            if o1[k] != o2[k]:
                bad.append((int(i), obs.at[i, "product"], k))
    seq.cache = cache_obj
    m = max(1, len(pick))
    print(f"checked {len(pick):,} observations ({obs.loc[pick, 'product'].value_counts().to_dict()}): "
          f"{len(bad)} mismatches; ms per observation: cache {1e3 * tc / m:.2f}, stores {1e3 * ts / m:.2f} "
          f"(single process, stores read second = warm LRU / page cache)")
    for b in bad[:20]:
        print("  MISMATCH", b)
    return not bad and len(pick) > 0


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    b.add_argument("--shards", type=int, required=True)
    c = sp.add_parser("check")
    c.add_argument("--cache", required=True)
    c.add_argument("--n", type=int, default=2000)
    c.add_argument("--seed", type=int, default=0)
    s = sp.add_parser("status")
    s.add_argument("--cache", required=True)
    args = ap.parse_args(argv)
    cfg = load_config()
    if args.cmd == "build":
        build(cfg, Path(args.out), args.shard, args.shards)
    elif args.cmd == "check":
        ok = check(cfg, Path(args.cache), args.n, args.seed)
        print("CACHE CHECK OK" if ok else "CACHE CHECK FAILED")
        raise SystemExit(0 if ok else 1)
    else:
        metas = sorted(Path(args.cache).glob("shard_*/meta.json"))
        tot = [json.loads(m.read_text()) for m in metas]
        shards = tot[0]["shards"] if tot else 0
        print(f"{len(tot)} of {shards} shards done; {sum(t['records'] for t in tot):,} records, "
              f"{sum(t['bytes'] for t in tot) / 1e9:.1f} GB; build time per shard "
              f"{min((t['seconds'] for t in tot), default=0) / 60:.1f}-{max((t['seconds'] for t in tot), default=0) / 60:.1f} min")
        by = {}
        for t in tot:
            for f in t["files"]:
                by[f["product"]] = by.get(f["product"], 0) + f["records"]
        print("records by product:", by)


if __name__ == "__main__":
    main()
