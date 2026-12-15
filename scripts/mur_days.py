"""Download the global daily MUR SST files for the Bio-GO-SHIP sample days the archive lacks.

The archive in data/raw/mur_sst starts 2017-11-03 (pilot years), so the 2011-2017 cruises got no SST in
scripts/biogoship_sst.py. This fetches the MUR file of every sample day (UTC) not already present in any
of --have, into --out (~680 MB each, kept whole like the archive). It does not touch the download
manifest, so it can run beside a manifest download job. Resumable: finished files are skipped, a file is
written as .part and renamed after it opens with xarray.

    python scripts/mur_days.py --bundle data_biogoship/processed/regional/eval/benchmark_export \
        --have data/raw/mur_sst --out data/raw/mur_sst_extra --before 2017-11-03

Credentials as for every NASA download (credentials.sh via cluster/env.sh, or ~/.netrc).

--config-windows (J5 + SST training, 2026-12-15): also every day of the config's physics cube span
(oefm.physics.physics_days: satellite windows and the per-region corridor windows, each with the 90-day
physics lead), so the cube has SST on every training and evaluation day. --no-lead drops the lead (fewer
files; early anchors of each window then see a partly empty physics history). --dry-run only counts.

    OEFM_CONFIG=config/j5_florida_biogoship.yaml python scripts/mur_days.py --bundle ... --have data/raw/mur_sst \
        --out data/raw/mur_sst_extra --before 2017-11-03 --config-windows --dry-run
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from biogoship_sst import mur_files  # noqa: E402

PRODUCT = {"short_name": "MUR-JPL-L4-GLOB-v4.1", "version": "4.1", "provider": "POCLOUD"}


def sample_days(bundle: Path) -> list[date]:
    s = pd.read_csv(bundle / "samples.csv")
    t = pd.to_datetime(s["collection_time_utc"], utc=True, errors="coerce")
    t = t[t.notna() & s["lat"].notna() & s["lon"].notna()]
    return sorted(set(t.dt.date))


def fetch(day: date, out: Path, tries: int = 4) -> str:
    from oefm.sources import nasa

    hits = nasa.search(PRODUCT, None, day - timedelta(days=1), day + timedelta(days=1))
    want = f"{day:%Y%m%d}090000-JPL-L4_GHRSST-SSTfnd-MUR"
    urls = [u for g in hits for u in g.data_links(access="external")
            if u.split("/")[-1].startswith(want) and u.endswith(".nc")]
    if not urls:
        return "no granule"
    url = urls[0]
    dest = out / url.split("/")[-1]
    part = dest.with_suffix(".nc.part")
    for k in range(tries):
        try:
            with nasa.session().get(url, stream=True, timeout=(30, 300)) as r:
                r.raise_for_status()
                with open(part, "wb") as f:
                    for chunk in r.iter_content(8 << 20):
                        f.write(chunk)
            import xarray as xr

            with xr.open_dataset(part, decode_times=False) as ds:
                ds["analysed_sst"].isel(time=0, lat=slice(0, 2), lon=slice(0, 2)).values
            part.rename(dest)
            return f"ok {dest.stat().st_size / 1e6:.0f} MB"
        except Exception as exc:  # noqa: BLE001 - retry, then report
            part.unlink(missing_ok=True)
            err = f"{type(exc).__name__}: {exc}"
            time.sleep(10 * (k + 1))
    return f"failed ({err})"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--have", nargs="*", default=[], help="directories already holding MUR files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--before", default=None, help="only days before this date (YYYY-MM-DD)")
    ap.add_argument("--config-windows", action="store_true", help="add every day of the config's physics span")
    ap.add_argument("--no-lead", action="store_true", help="with --config-windows: without the physics lead")
    ap.add_argument("--dry-run", action="store_true", help="count only")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    have = set()
    for d in [*args.have, args.out]:
        have |= set(mur_files(Path(d)))
    days = sample_days(Path(args.bundle))
    if args.config_windows:
        from datetime import timedelta as td

        from oefm.config import load_config
        from oefm.physics import physics_days

        cfg = load_config()
        if args.no_lead:
            cfg.raw.setdefault("time", {})["physical_lead_days"] = 0
        extra = set()
        for w in physics_days(cfg):
            d = w.start
            while d <= w.end:
                extra.add(d)
                d += td(days=1)
        print(f"config {cfg.path.name}: physics span {len(extra):,} days", flush=True)
        days = sorted(set(days) | extra)
    if args.before:
        days = [d for d in days if d < date.fromisoformat(args.before)]
    todo = [d for d in days if d not in have]
    print(f"{len(days)} days, {len(days) - len(todo)} already present, {len(todo)} to download "
          f"(~{len(todo) * 0.68:.0f} GB)", flush=True)
    if args.dry_run:
        import collections

        print("to download by year: " + ", ".join(f"{y} {n}" for y, n in sorted(collections.Counter(d.year for d in todo).items())))
        return
    bad = []
    for i, d in enumerate(todo, 1):
        msg = fetch(d, out)
        print(f"[{i}/{len(todo)}] {d} {msg}", flush=True)
        if not msg.startswith("ok"):
            bad.append(d)
    print(f"done: {len(todo) - len(bad)} downloaded, {len(bad)} missing"
          + (f" ({', '.join(map(str, bad))})" if bad else ""))


if __name__ == "__main__":
    main()
