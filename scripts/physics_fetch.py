"""Physics beyond SST for the corridors (2027-01-01): sea level, mixed-layer depth and CCMP wind, for the physics
cube of a config with Bio-GO-SHIP corridor regions (masked-physics runs after RP / RH).

What is on disk: CCMP wind global daily files from 2017-11 (data/raw/ccmp_wind); CMEMS sea level and GLORYS MLD only
as Florida (pilot domain) subsets. The corridor cube needs, for every region and its windows (with the 90-day
physics lead; oefm.physics.physics_days), the fields over the region box:

  cmems  --product cmems_sealevel | glorys_mld
      Copernicus Marine subsets, one per (month, 20 x 20 degree block touched by a region active that month,
      each region box + 1 degree margin for the tiles' coarse context). MY / reanalysis dataset first, then the
      interim and NRT / analysis-forecast datasets for the days after (as oefm.sources.cmems). Sea level: adt, sla,
      ugos, vgos; MLD: mlotst. -> data/raw/<product>_extra/<dataset>_b<lon>_<lat>_<YYYYMMDD>_<YYYYMMDD>.nc
      (~1,700 requests per product, ~20 GB sea level, ~12 GB MLD as float32; compressed files are smaller).
  ccmp   [--before 2017-11-01]
      Global daily CCMP v3.1 files (~35 MB each) for the physics days before the archive -> data/raw/ccmp_wind_extra.

Both resumable (existing files are skipped, partial files never count), no download manifest (can run beside a
manifest job). --dry-run plans and counts only. Credentials as for every download (cluster/env.sh). oefm.physics
build --raw-products then reads data/raw/<product> and data/raw/<product>_extra.

    OEFM_CONFIG=config/j5t_florida_biogoship_sst.yaml python scripts/physics_fetch.py cmems --product cmems_sealevel
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import time
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

VARIABLES = {"cmems_sealevel": ["adt", "sla", "ugos", "vgos"], "glorys_mld": ["mlotst"]}
EXTRA_DATASETS = {"glorys_mld": ["cmems_mod_glo_phy_myint_0.083deg_P1D-m"]}   # GLORYS interim (after MY); skipped if unknown


def region_months(cfg, lead_days: int | None = None):
    """(month start, month end, region) for every region window, windows extended back by the physics lead;
    regions without windows use the config's physical windows (already led)."""
    from oefm.sources.cmems import _months

    lead = timedelta(days=int((cfg.raw.get("time") or {}).get("physical_lead_days", 0)) if lead_days is None else lead_days)
    for r in cfg.regions.values():
        wins = [(w.start - lead, w.end) for w in r.windows] if r.windows else [(w.start, w.end) for w in cfg.physical_windows()]
        for s, e in wins:
            for m0, m1 in _months(s, e):
                yield date(m0.year, m0.month, 1), r


def blocks(cfg, block: float, margin: float) -> dict:
    """{month start: set of (bx, by) blocks} touched by a region box (+ margin) active that month."""
    out: dict = {}
    for m, r in region_months(cfg):
        for bx in range(math.floor((r.west - margin) / block), math.floor((r.east + margin) / block) + 1):
            for by in range(math.floor((r.south - margin) / block), math.floor((r.north + margin) / block) + 1):
                if -90 <= by * block < 90:
                    out.setdefault(m, set()).add((bx % int(360 / block), by))
    return out


def plan_cmems(cfg, product: str, block: float, margin: float, log=print) -> list[dict]:
    import calendar

    from oefm.sources.cmems import _known_infos

    prod = dict(cfg.physical_products[product])
    prod["datasets"] = list(prod["datasets"]) + [d for d in EXTRA_DATASETS.get(product, []) if d not in prod["datasets"]]
    # MY first, then interim, then NRT / forecast: order by start date, MY / interim before the others
    infos = sorted(_known_infos(prod, log), key=lambda i: (("_my_" not in i["dataset_id"] and "_myint_" not in i["dataset_id"]),
                                                          "_myint_" in i["dataset_id"], str(i["start"])))
    for i in infos:
        log(f"  {i['dataset_id']}: {i['start']} .. {i['end']}, version {i['version']}")
    reqs, gaps = [], 0
    nb = int(360 / block)
    for m, bl in sorted(blocks(cfg, block, margin).items()):
        m1 = date(m.year, m.month, calendar.monthrange(m.year, m.month)[1])
        pieces, cursor = [], m
        for info in infos:
            if cursor > m1:
                break
            if (info["start"] and info["start"] > m1) or (info["end"] and info["end"] < cursor):
                continue
            s, e = max(cursor, info["start"] or cursor), min(m1, info["end"] or m1)
            if s <= e:
                pieces.append((info, s, e))
                cursor = e + timedelta(days=1)
        if cursor <= m1:
            gaps += (m1 - cursor).days + 1
        for info, s, e in pieces:
            for bx, by in sorted(bl):
                w = bx * block if bx < nb / 2 else bx * block - 360
                reqs.append({"dataset_id": info["dataset_id"], "dataset_version": info["version"],
                             "variables": VARIABLES[product],
                             "minimum_longitude": max(-180.0, w), "maximum_longitude": min(180.0, w + block),
                             "minimum_latitude": max(-90.0, by * block), "maximum_latitude": min(90.0, (by + 1) * block),
                             "start_datetime": f"{s:%Y-%m-%d}T00:00:00", "end_datetime": f"{e:%Y-%m-%d}T23:59:59",
                             "_name": f"{info['dataset_id']}_b{int(w):+04d}_{by * int(block):+03d}_{s:%Y%m%d}_{e:%Y%m%d}.nc"})
    log(f"{product}: {len(reqs):,} requests over {len(blocks(cfg, block, margin))} months; {gaps} month-days not covered")
    return reqs


def fetch_cmems(cfg, product: str, out: Path, block: float, margin: float, dry: bool) -> None:
    from oefm.sources.cmems import download

    reqs = plan_cmems(cfg, product, block, margin)
    todo = [r for r in reqs if not (out / r["_name"]).exists()]
    print(f"{len(reqs) - len(todo):,} present, {len(todo):,} to download -> {out}", flush=True)
    if dry:
        import collections

        print("to download by year: " + ", ".join(f"{y} {n}" for y, n in
                                                   sorted(collections.Counter(r["start_datetime"][:4] for r in todo).items())))
        return
    out.mkdir(parents=True, exist_ok=True)
    bad = []
    t0 = time.time()
    for i, r in enumerate(todo, 1):
        req = {k: v for k, v in r.items() if not k.startswith("_")}
        msg = "ok"
        for k in range(4):
            try:
                download({"request": req}, out / r["_name"])
                break
            except Exception as exc:  # noqa: BLE001 - retry, then report
                msg = f"failed ({type(exc).__name__}: {str(exc)[:200]})"
                for p in out.glob(r["_name"] + ".part*"):
                    p.unlink(missing_ok=True)
                time.sleep(15 * (k + 1))
        else:
            bad.append(r["_name"])
        if i % 25 == 0 or i == len(todo) or not msg.startswith("ok"):
            print(f"[{i}/{len(todo)}] {r['_name']} {msg}; {(time.time() - t0) / 60:.0f} min", flush=True)
    print(f"done: {len(todo) - len(bad)} downloaded, {len(bad)} failed" + (f" (first: {bad[:5]})" if bad else ""))


CCMP = {"short_name": "CCMP_WINDS_10M6HR_L4_V3.1", "version": "3.1", "provider": "POCLOUD"}


def ccmp_have(dirs) -> set:
    out = set()
    for d in dirs:
        for f in Path(d).rglob("*.nc"):
            m = re.search(r"_(\d{8})_", f.name)
            if m:
                out.add(date(int(m.group(1)[:4]), int(m.group(1)[4:6]), int(m.group(1)[6:])))
    return out


def fetch_ccmp(cfg, out: Path, before: date | None, dry: bool) -> None:
    from oefm.physics import physics_days
    from oefm.sources import nasa

    days = set()
    for w in physics_days(cfg):
        d = w.start
        while d <= w.end:
            days.add(d)
            d += timedelta(days=1)
    if before:
        days = {d for d in days if d < before}
    have = ccmp_have([cfg.data_root / "raw" / "ccmp_wind", out])
    todo = sorted(days - have)
    print(f"CCMP: {len(days):,} physics days{f' before {before}' if before else ''}, {len(days) - len(todo):,} present, "
          f"{len(todo):,} to download (~{len(todo) * 0.035:.0f} GB) -> {out}", flush=True)
    if dry:
        import collections

        print("to download by year: " + ", ".join(f"{y} {n}" for y, n in sorted(collections.Counter(d.year for d in todo).items())))
        return
    out.mkdir(parents=True, exist_ok=True)
    bad = []
    for i, day in enumerate(todo, 1):
        msg = "no granule"
        try:
            hits = nasa.search(CCMP, None, day - timedelta(days=1), day + timedelta(days=1))
            urls = [u for g in hits for u in g.data_links(access="external")
                    if f"_{day:%Y%m%d}_" in u.split("/")[-1] and u.endswith(".nc")]
        except Exception as exc:  # noqa: BLE001
            urls, msg = [], f"search failed ({type(exc).__name__})"
        if urls:
            dest = out / urls[0].split("/")[-1]
            part = dest.with_name(dest.name + ".part")
            for k in range(4):
                try:
                    with nasa.session().get(urls[0], stream=True, timeout=(30, 300)) as r:
                        r.raise_for_status()
                        with open(part, "wb") as f:
                            for chunk in r.iter_content(8 << 20):
                                f.write(chunk)
                    import xarray as xr

                    with xr.open_dataset(part, decode_times=False) as ds:
                        next(iter(ds.data_vars.values())).isel({d: 0 for d in ds[next(iter(ds.data_vars))].dims}).values
                    part.rename(dest)
                    msg = f"ok {dest.stat().st_size / 1e6:.0f} MB"
                    break
                except Exception as exc:  # noqa: BLE001
                    part.unlink(missing_ok=True)
                    msg = f"failed ({type(exc).__name__}: {str(exc)[:160]})"
                    time.sleep(10 * (k + 1))
        if not msg.startswith("ok"):
            bad.append(day)
        if i % 25 == 0 or i == len(todo) or not msg.startswith("ok"):
            print(f"[{i}/{len(todo)}] {day} {msg}", flush=True)
    print(f"done: {len(todo) - len(bad)} downloaded, {len(bad)} missing" + (f" (first: {bad[:10]})" if bad else ""))


def main(argv=None) -> None:
    from oefm.config import load_config

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("cmems")
    c.add_argument("--product", required=True, choices=sorted(VARIABLES))
    c.add_argument("--block", type=float, default=20.0)
    c.add_argument("--margin", type=float, default=1.0)
    c.add_argument("--out", default=None)
    c.add_argument("--dry-run", action="store_true")
    w = sp.add_parser("ccmp")
    w.add_argument("--before", default="2017-11-01")
    w.add_argument("--out", default=None)
    w.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config()
    print(f"config {cfg.path.name}: {len(cfg.regions)} regions", flush=True)
    if args.cmd == "cmems":
        out = Path(args.out) if args.out else cfg.data_root / "raw" / f"{args.product}_extra"
        fetch_cmems(cfg, args.product, out, args.block, args.margin, args.dry_run)
    else:
        out = Path(args.out) if args.out else cfg.data_root / "raw" / "ccmp_wind_extra"
        fetch_ccmp(cfg, out, date.fromisoformat(args.before) if args.before else None, args.dry_run)


if __name__ == "__main__":
    main()
