"""Where does the training loader spend its time? (CPU only; no GPU, no training)

Training logs show the 4 x A100 runs waiting on data 0.5-34 % of the time (J5bT 0.5 %, J5T 5 %, J5 12 %,
v3_A_s1 22 %, T3's resumed job 26 %, S3 28 %, j5n 34 %). At ~25-32 sequences/s from 32 workers each
worker needs ~1 s per sequence. This builds the training dataset exactly as oefm.model.train does
(train_stage1.yaml + overrides, the run's OEFM_CONFIG, its domain shares) and measures, per domain:

  1. single process, fresh anchors drawn with the training weights: seconds per sequence and where they go
     - store_open: opening a granule's zipped Zarr store (LRU misses in loader._Stores)
     - read_decode: reading + decoding the tile's arrays (the rest of _read_obs_v3)
     - olci_block_mean / angle_weight: OLCI 300 m -> 1.2 km and the red-band angle weight
     - physics: the physics cube window (stage2.physics=true)
     - normalise: TrainData._obs (asinh normalisation, quality channels, PACE residual)
     - other: index window, masking, physics item
     plus observations and distinct stores per sequence, and the store files' sizes;
  2. the same anchors again with the store-handle cache emptied (files now in the OS page cache):
     separates file-system latency from per-open overhead;
  3. cProfile of pass 1 (top functions by cumulative time);
  4. DataLoader throughput (sequences/s) at each --workers, mixed as in training and per domain alone.
     Training needs > ~32 sequences/s in total (4 ranks x 8 workers) to keep the GPUs busy.

    OEFM_CONFIG=config/j5t_florida_biogoship_sst.yaml python scripts/loader_profile.py \\
        --override data.tile_store=v3 stage2.physics=true --n 150 --workers 8 32 --batches 15
"""

from __future__ import annotations

import argparse
import cProfile
import io
import os
import pstats
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

T: dict[str, float] = defaultdict(float)
C: dict[str, int] = defaultdict(int)


def timed(name, fn):
    def w(*a, **k):
        t0 = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            T[name] += time.perf_counter() - t0
    return w


def patch() -> None:
    from oefm import loader as L
    from oefm.model import data as D

    get0 = L._Stores.get

    def get(self, rel):
        if rel in self.c:
            C["store_hits"] += 1
            return get0(self, rel)
        C["store_opens"] += 1
        C["_bytes"] += os.path.getsize(self.root / rel) if (self.root / rel).exists() else 0
        t0 = time.perf_counter()
        try:
            return get0(self, rel)
        finally:
            T["store_open"] += time.perf_counter() - t0

    L._Stores.get = get
    L._block_mean = timed("olci_block_mean", L._block_mean)
    L.red_angle_weight = timed("angle_weight", L.red_angle_weight)
    L.TileSequences._read_obs_v3 = timed("_read_obs_v3", L.TileSequences._read_obs_v3)
    L.TileSequences._physics = timed("physics", L.TileSequences._physics)
    D.TrainData._obs = timed("normalise", D.TrainData._obs)


def build(args):
    import yaml

    from oefm.config import load_config
    from oefm.loader import set_tile_store, tile_store
    from oefm.model.data import TrainData

    tcfg = yaml.safe_load(Path(args.config).read_text())
    if args.arm:
        tcfg["arm"] = args.arm
    for kv in args.override:
        k, v = kv.split("=", 1)
        node = tcfg
        *path, last = k.split(".")
        for p in path:
            node = node.setdefault(p, {})
        node[last] = yaml.safe_load(v)
    cfg = load_config()
    tcfg["data"]["tile_store"] = tcfg["data"].get("tile_store") or tile_store(cfg)
    set_tile_store(cfg, tcfg["data"]["tile_store"])
    if (cfg.raw.get("training") or {}).get("domain_share") and not tcfg["data"].get("domain_share"):
        tcfg["data"]["domain_share"] = dict(cfg.raw["training"]["domain_share"])
    t0 = time.perf_counter()
    data = TrainData(cfg, tcfg, "train", seed=args.seed)
    print(f"config {cfg.path.name} | store {tcfg['data']['tile_store']} | length {tcfg['data']['length']} | "
          f"physics {data.physics} | {len(data):,} anchors | dataset built in {time.perf_counter() - t0:.0f} s", flush=True)
    return cfg, tcfg, data


def domains(data) -> np.ndarray:
    a = data.seq.obs.loc[data.seq.anchors]
    return a["domain"].to_numpy() if "domain" in a.columns else np.full(len(a), "all")


def draw(data, dom, which, n, rng) -> np.ndarray:
    w = data.weights.copy()
    if which != "mixed":
        w = np.where(dom == which, w, 0.0)
    return rng.choice(len(w), size=n, replace=True, p=w / w.sum())


def single(data, ks, label) -> dict:
    T.clear()
    C.clear()
    per, nobs = [], []
    for k in ks:
        t0 = time.perf_counter()
        it = data[int(k)]
        per.append(time.perf_counter() - t0)
        nobs.append(len(it.get("obs", [])))
    per = np.asarray(per)
    tot = per.sum()
    rd = T["_read_obs_v3"] - T["store_open"] - T["olci_block_mean"] - T["angle_weight"]
    parts = {"store_open": T["store_open"], "read_decode": rd, "olci_block_mean": T["olci_block_mean"],
             "angle_weight": T["angle_weight"], "physics": T["physics"], "normalise": T["normalise"]}
    parts["other"] = tot - sum(parts.values())
    n = len(ks)
    row = {"pass": label, "sequences": n, "s_per_seq_mean": per.mean(), "s_per_seq_median": float(np.median(per)),
           "s_per_seq_p90": float(np.quantile(per, 0.9)), "obs_per_seq": float(np.mean(nobs)),
           "store_opens_per_seq": C["store_opens"] / n, "store_hits_per_seq": C["store_hits"] / n,
           "mb_opened_per_seq": C["_bytes"] / n / 1e6}
    row.update({f"share_{k}": v / tot for k, v in parts.items()})
    row.update({f"s_{k}_per_seq": v / n for k, v in parts.items()})
    return row


def _collate_light(items):
    """collate in the worker, return only the batch size: throughput without the worker -> main transfer."""
    from oefm.model.data import collate

    return {"B": collate(items)["B"]}


def throughput(data, ks, workers, batch, batches, light=False) -> float:
    """Steady-state sequences/s: the first `workers` batches (built in parallel while the workers start, which
    inflated the first version of this measurement) are skipped, then `batches` batches are timed."""
    import torch

    from oefm.model.data import collate

    dl = torch.utils.data.DataLoader(data, batch_size=batch, sampler=[int(k) for k in ks],
                                     collate_fn=_collate_light if light else collate, num_workers=workers, prefetch_factor=4, persistent_workers=False)
    it = iter(dl)
    for _ in range(max(1, workers)):
        next(it)
    t0 = time.perf_counter()
    got = 0
    for _ in range(batches):
        try:
            next(it)
        except StopIteration:
            break
        got += batch
    dt = time.perf_counter() - t0
    del it, dl
    return got / dt


def main(argv=None) -> None:
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "config" / "train_stage1.yaml"))
    ap.add_argument("--arm", default="A")
    ap.add_argument("--override", nargs="*", default=[])
    ap.add_argument("--n", type=int, default=150, help="sequences per domain for the single-process passes")
    ap.add_argument("--workers", type=int, nargs="*", default=[8, 32])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--batches", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--throughput-only", action="store_true",
                    help="skip the single-process passes; only DataLoader sequences/s (run 4 copies at once to mimic 4 ranks)")
    ap.add_argument("--domain", default="", help="throughput for this domain only (default: mixed and each domain)")
    ap.add_argument("--light", action="store_true",
                    help="DataLoader passes return only the batch size (no tensor transfer to the main process)")
    ap.add_argument("--mixed-only", action="store_true", help="single-process passes: mixed only")
    ap.add_argument("--out", default="data/runs/loader_profile.csv")
    args = ap.parse_args(argv)

    import torch

    aff = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    print(f"CPUs usable {aff} (os.cpu_count {os.cpu_count()}), torch threads {torch.get_num_threads()}, "
          + ", ".join(f"{k}={os.environ.get(k, '-')}" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                              "OEFM_TILE_CACHE")), flush=True)
    patch()
    cfg, tcfg, data = build(args)
    dom = domains(data)
    present = sorted(set(dom))
    obs = data.seq.obs
    for d in ([] if args.throughput_only else present):
        o = obs[obs["domain"] == d] if "domain" in obs.columns else obs
        tiles = o["tile_id"].nunique()
        stores = o["output_path"].drop_duplicates()
        samp = stores.sample(min(200, len(stores)), random_state=0)
        sz = np.array([os.path.getsize(data.seq.root / p) for p in samp if (data.seq.root / p).exists()])
        prods = o["product"].value_counts(normalize=True).round(3).to_dict()
        print(f"domain {d}: {(dom == d).sum():,} anchors, {len(o):,} observations in {tiles:,} tiles "
              f"({len(o) / max(1, tiles):,.0f} per tile), {len(stores):,} granule stores, store size median "
              f"{np.median(sz) / 1e6:.2f} MB (p90 {np.quantile(sz, 0.9) / 1e6:.2f}), products {prods}", flush=True)

    rng = np.random.default_rng(args.seed)
    rows, prof = [], None
    singles = (["mixed"] if args.mixed_only and len(present) > 1 else present + (["mixed"] if len(present) > 1 else []))
    for which in ([] if args.throughput_only else singles):
        ks = draw(data, dom, which, args.n, rng)
        data.seq.stores.c.clear()
        data.seq._attrs.clear()
        if which == "mixed":
            prof = cProfile.Profile()
            prof.enable()
        r1 = single(data, ks, "first")
        if prof is not None and which == "mixed":
            prof.disable()
        data.seq.stores.c.clear()             # same anchors, store handles closed, files in the page cache
        data.seq._attrs.clear()
        r2 = single(data, ks, "again_reopen")
        for r in (r1, r2):
            r["domain"] = which
            rows.append(r)
            print(f"{which:>10} {r['pass']:>12}: {r['s_per_seq_mean']:.3f} s/seq (median {r['s_per_seq_median']:.3f}, "
                  f"p90 {r['s_per_seq_p90']:.3f}); {r['obs_per_seq']:.1f} obs, {r['store_opens_per_seq']:.1f} store "
                  f"opens ({r['mb_opened_per_seq']:.1f} MB) / seq; shares " +
                  ", ".join(f"{k[6:]} {v:.0%}" for k, v in r.items() if k.startswith("share_")), flush=True)
    if prof is not None:
        s = io.StringIO()
        pstats.Stats(prof, stream=s).sort_stats("cumulative").print_stats(30)
        print("\ncProfile, mixed sample, first pass (top 30 by cumulative time):")
        print("\n".join(s.getvalue().splitlines()[:60]))

    for nw in args.workers:
        whiches = [args.domain] if args.domain else (["mixed"] if len(present) > 1 else []) + present
        for which in whiches:
            ks = draw(data, dom, which, args.batch * (args.batches + nw + 2), rng)
            t0 = time.perf_counter()
            sps = throughput(data, ks, nw, args.batch, args.batches, light=args.light)
            rows.append({"pass": f"dataloader_w{nw}", "domain": which, "seq_per_s": sps, "light": args.light})
            print(f"DataLoader {nw:>2} workers{' light' if args.light else ''}, {which:>10}: {sps:6.1f} sequences/s "
                  f"({sps / nw:.2f} per worker; {time.perf_counter() - t0:.0f} s)", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
