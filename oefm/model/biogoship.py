"""Bio-GO-SHIP metagenome benchmark: frozen embeddings vs Granite, same samples, targets and protocol.

Instructions: multimodal_seusmbol/instructions_agent_biogoship.md. The bundle (benchmark_export:
samples, tiles, targets, Granite reference, benchmark_eval.py) is unzipped to
<data_root>/processed/regional/eval/benchmark_export (config/biogoship.yaml, data_biogoship/).

Steps:
  embed     every sample with time and position (1,977), windows causal / retro, PACE visible /
            dropped, every run (evaluate.embed; runs from `runs_root`, normalisation from
            `stats_dir`, i.e. the Florida-trained encoders and their statistics).
  paired    the 1,215 benchmark tiles. One feature vector per tile = the mean of its samples'
            embeddings (the tile's `sample_keys`; samples without a valid observation are
            skipped). Scored with the bundle's own benchmark_eval.run, unchanged: technical removal,
            standardise -> PCA 64 -> first --pcs -> standardise, ridge with leave-one-cruise-out
            penalty, one cruise held out at a time. All feature sets of a window are scored on the
            same tiles (those where every set has features), and Granite is rerun on exactly those
            tiles (`granite_on_<window>`). Also --pcs 0 for E1 (all standardised dimensions).
  pace      paired tiles with PACE in the window (I09N-2025, parts of A13.5-2024 and I08S-2024): E1
            with PACE visible vs dropped, and Granite on the same tiles. Leave-one-cruise-out over the
            2-3 cruises: indicative only.
            In-situ temperature (tiles.csv temperature_c), as in the Granite project: `temperature` (cubic
            spline alone), `granite+T` (32 Granite PCs + spline), `<run>_e1+T` and `raw+T`; checks on all
            1,215 tiles against the project's values (`temperature_check`, `granite+T_check`).
  split     the paired predictions split by J5's geographic label of each tile (trained on / held out /
            buffer) and by cruise era (before 2018 / from 2018): seen vs unseen inside the benchmark.
  extended  all samples, grouped into tiles by the new model's input: same cruise, same 1.2 km cell
            (zone grid slot), same UTC day and same sequencing platform. Targets = mean of the
            samples' targets; log10_depth = tile mean of log10(read_pairs) (ko_reads in pre-R71 bundles). Platform is a
            three-level factor (NovaSeq 6000, NovaSeq X, HiSeq 4000: the pre-2016 cruises add HiSeq).
            Same protocol (copy of benchmark_eval.run with a categorical platform term), 16 cruises.
  report    per target: explained share of the non-technical and of the reproducible non-technical
            variance, the difference to Granite on the same tiles, per-column R^2 medians, the
            number of KOs ahead of Granite by >= 0.1 R^2 and in >= 9 of 13 cruises, and per-cruise
            level / pattern / SD for C and all KOs (I09N-2025, I07N, P02-2022, GOMECC4).

    python -m oefm.model.biogoship --runs stage1_A stage1_B stage1_C --tag stage1 [--steps embed paired pace extended report]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

TARGETS = ["clr_all", "C", "D", "A", "Dp", "B", "De"]
FOCUS_CRUISES = ("I09N-2025", "I07N", "P02-2022", "GOMECC4")
# instructions section 4: Granite main model, % of non-technical variance (reproduction check)
# Granite reproduction check per bundle: R71 (2026-11-24; depth covariate = read pairs sequenced) and the
# bundles before it (depth = KO-assigned reads)
GRANITE_EXPECTED = {"clr_all": 16.86, "C": 51.87, "D": 13.18, "A": 13.01, "Dp": 15.57, "B": 10.68, "De": 20.01}
GRANITE_EXPECTED_PRE_R71 = {"clr_all": 17.60, "C": 53.80, "D": 13.96, "A": 13.71, "Dp": 16.36, "B": 10.33, "De": 18.89}
# the Granite project's in-situ temperature references on all 1,215 tiles (granite/scores.csv, penalty cv): "temp" =
# temperature spline alone, "baseline" = 32 Granite PCs + temperature spline. Our reimplementation should be close.
TEMP_EXPECTED = {"clr_all": 11.17, "C": 47.51, "D": 5.82, "A": 6.80, "Dp": 7.00, "B": 8.13, "De": 20.02}
GRANITE_T_EXPECTED = {"clr_all": 16.60, "C": 51.22, "D": 12.79, "A": 13.04, "Dp": 15.51, "B": 10.40, "De": 20.28}
PRE_SATELLITE_YEAR = 2018      # J5 / Florida training imagery starts 2018: earlier cruises are seen only via seasonal windows


def wanted(name: str, window: str, sets_other: tuple[str, ...]) -> bool:
    """Every set in the causal window; in other windows only raw and the listed embedding levels."""
    return window == "causal" or name == "raw" or name.rsplit("/", 1)[-1] in sets_other
PLATFORM_LEVELS = ("NovaSeq 6000", "NovaSeq X", "HiSeq 4000")


def bundle_dir(cfg) -> Path:
    from ..targets import eval_dir

    return eval_dir(cfg) / "benchmark_export"


def load_bench(bundle: Path):
    """The bundle's benchmark_eval.py as a module (it is not a package)."""
    spec = importlib.util.spec_from_file_location("benchmark_eval", bundle / "benchmark_eval.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["benchmark_eval"] = mod
    spec.loader.exec_module(mod)
    return mod


def sample_points(bundle: Path):
    import pandas as pd

    s = pd.read_csv(bundle / "samples.csv")
    t = pd.to_datetime(s["collection_time_utc"], utc=True, errors="coerce")
    s = s[t.notna() & s["lat"].notna() & s["lon"].notna()].copy()
    s["time_utc"] = pd.to_datetime(s["collection_time_utc"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
    s["key"] = s["lat"].round(5).astype(str) + "|" + s["lon"].round(5).astype(str) + "|" + s["time_utc"]
    return s.reset_index(drop=True)


# ----------------------------------------------------------------------------- features
def sample_features(out_dir: Path, window: str, pace: str) -> dict:
    """{feature set: frame indexed by point key}, plus 'n_pace' / 'n_obs' series."""
    import pandas as pd

    f = out_dir / f"embeddings_{window}_{pace}.npz"
    if not f.exists():
        return {}
    e = dict(np.load(f, allow_pickle=False))
    keys = e["key"].astype(str)
    out = {"raw": pd.DataFrame(e["raw"], index=keys)}
    for k, v in e.items():
        if "__" in k:
            out[k.replace("__", "/")] = pd.DataFrame(v, index=keys)
    out["_n_pace"] = pd.Series(e["n_pace"], index=keys)
    out["_n_obs"] = pd.Series(e["n_obs"], index=keys)
    return out


def tile_features(samples, tile_members: dict[str, list[str]], feats) -> "pd.DataFrame":  # noqa: F821
    """Mean of the members' sample features per tile (NaN if no member has all of them)."""
    import pandas as pd

    key_of = dict(zip(samples["sample_key"], samples["key"]))
    rows, idx = [], []
    for tk, members in tile_members.items():
        ks = [key_of[m] for m in members if m in key_of and key_of[m] in feats.index]
        sub = feats.loc[ks].to_numpy(float) if ks else np.zeros((0, feats.shape[1]))
        sub = sub[np.isfinite(sub).all(1)]
        rows.append(sub.mean(0) if len(sub) else np.full(feats.shape[1], np.nan))
        idx.append(tk)
    return pd.DataFrame(np.array(rows), index=idx)


def _tile_any(samples, tile_members, series) -> "pd.Series":  # noqa: F821
    import pandas as pd

    key_of = dict(zip(samples["sample_key"], samples["key"]))
    return pd.Series({tk: int(sum(series.get(key_of.get(m, ""), 0) for m in ms)) for tk, ms in tile_members.items()})


# ----------------------------------------------------------------------------- paired benchmark
class with_temperature:
    """Within this block, benchmark_eval's features_fold treats the LAST column as in-situ temperature: the
    other columns go through the usual protocol (standardise -> PCA -> first pcs -> standardise) and the
    temperature becomes a cubic spline (8 knots, linear extrapolation) of its standardised value, appended.
    This is the Granite project's "P32 + T~" baseline (main_model.py); with no other columns it is "T~" alone.
    Options (diagnose2): n_lin > 0 = the n_lin columns before the temperature are extra covariates, standardised
    and appended linearly (SST field: tile SD, gradient); interact > 0 = also the products of the first
    `interact` processed embedding columns (the leading PCs at pcs 32) with standardised temperature, all
    fitted inside the fold (optics x temperature interactions a ridge cannot form from additive terms).
    spline_weight w != 1 multiplies the spline columns by w, which divides their ridge penalty by w^2 (the
    embedding columns keep theirs): w = 100 leaves the spline practically unpenalised (diagnose --diag-sst-weight)."""

    def __init__(self, be, n_lin: int = 0, interact: int = 0, spline_weight: float = 1.0):
        self.be, self.orig = be, be.features_fold
        self.n_lin, self.interact, self.w = n_lin, interact, spline_weight

    def __enter__(self):
        from sklearn.preprocessing import SplineTransformer, StandardScaler

        orig, n_lin, inter, w = self.orig, self.n_lin, self.interact, self.w

        def fold(x, tr, te, pcs):
            e, lin, t = x[:, :x.shape[1] - 1 - n_lin], x[:, x.shape[1] - 1 - n_lin:-1], x[:, -1:]
            s = StandardScaler().fit(t[tr])
            za, zb = s.transform(t[tr]), s.transform(t[te])
            sp = SplineTransformer(n_knots=8, degree=3, extrapolation="linear").fit(za)
            ta, tb = sp.transform(za) * w, sp.transform(zb) * w
            if n_lin:
                sl = StandardScaler().fit(lin[tr])
                ta, tb = np.hstack([ta, sl.transform(lin[tr])]), np.hstack([tb, sl.transform(lin[te])])
            if e.shape[1] == 0:
                return ta, tb
            a, b = orig(e, tr, te, pcs)
            if inter:
                k = min(inter, a.shape[1])
                ta, tb = np.hstack([ta, a[:, :k] * za]), np.hstack([tb, b[:, :k] * zb])
            return np.hstack([a, ta]), np.hstack([b, tb])

        self.be.features_fold = fold
        return self

    def __exit__(self, *exc):
        self.be.features_fold = self.orig
        return False


def plus_temperature(f, temp) -> "pd.DataFrame":  # noqa: F821
    """Feature frame with the tile's in-situ temperature as its last column."""
    out = f.copy()
    out.columns = [str(c) for c in out.columns]
    out["temperature_c"] = temp.reindex(out.index).to_numpy(float)
    return out


def paired(cfg, out_dir: Path, windows, pcs: int = 32, sets_other=("e1",), log=print,
           use_temperature: bool = True) -> None:
    import pandas as pd

    bundle = bundle_dir(cfg)
    be = load_bench(bundle)
    samples = sample_points(bundle)
    tiles = pd.read_csv(bundle / "tiles.csv", index_col="tile_key")
    members = {tk: str(v).split(";") for tk, v in tiles["sample_keys"].items()}
    res_all = []
    # step 1 of the instructions: the bundle must reproduce Granite on all 1,215 tiles
    chk = be.run(bundle, be.load_features(bundle / "granite" / "tile_embeddings.npy", tiles), "granite_check",
                 TARGETS, 32, set(tiles.index))
    got = chk.set_index("target")["explained_of_nontechnical"].mul(100)
    r71 = "read_pairs" in samples.columns
    exp = GRANITE_EXPECTED if r71 else GRANITE_EXPECTED_PRE_R71
    diff = {t: round(float(got[t]) - v, 2) for t, v in exp.items()}
    log(f"granite reproduction, {'R71' if r71 else 'pre-R71 (depth = KO-assigned reads; replace the bundle)'} bundle "
        f"(% of non-technical; expected {exp}): {got.round(2).to_dict()}; differences {diff} "
        f"(B and De may differ by <= 0.03)")
    chk["window"], chk["pcs"], chk["set"], chk["feature_set"] = "-", 32, "granite_check", "granite"
    res_all.append(chk)
    temp = tiles["temperature_c"] if (use_temperature and "temperature_c" in tiles.columns) else None
    gran_all = be.load_features(bundle / "granite" / "tile_embeddings.npy", tiles)
    if temp is not None:
        t_ok = set(tiles.index[temp.notna()])
        for cname, f0, exp in (("temperature_check", pd.DataFrame({"temperature_c": temp}), TEMP_EXPECTED),
                               ("granite+T_check", plus_temperature(gran_all, temp), GRANITE_T_EXPECTED)):
            with with_temperature(be):
                c = be.run(bundle, f0, cname, TARGETS, 32, t_ok)
            g = c.set_index("target")["explained_of_nontechnical"].mul(100)
            log(f"{cname} ({len(t_ok):,} tiles with temperature; the Granite project's values {exp}): "
                f"{g.round(2).to_dict()}")
            c["window"], c["pcs"], c["set"], c["feature_set"] = "-", 32, cname, cname.removesuffix("_check")
            res_all.append(c)
    for window in windows:
        feats = sample_features(out_dir, window, "visible")
        if not feats:
            log(f"biogoship paired {window}: no embeddings_{window}_visible.npz (run --steps embed)")
            continue
        tf = {name: tile_features(samples, members, f).reindex(tiles.index)
              for name, f in feats.items() if not name.startswith("_") and wanted(name, window, sets_other)}
        keep = set(tiles.index)
        for name, f in tf.items():
            keep &= set(f.index[f.notna().all(1)])
        log(f"biogoship paired {window}: {len(keep):,} of {len(tiles):,} benchmark tiles have every feature set "
            f"({len(tf)} sets); dropped by cruise: "
            f"{tiles.loc[sorted(set(tiles.index) - keep), 'cruise'].value_counts().to_dict()}")
        runs = [(f"granite_on_{window}", be.load_features(bundle / "granite" / "tile_embeddings.npy", tiles), 32)]
        runs += [(f"{name.replace('/', '_')}_{window}", f, pcs) for name, f in tf.items()]
        runs += [(f"{name.replace('/', '_')}_{window}_pcs0", f, 0) for name, f in tf.items() if name.endswith("/e1")]
        truns = []
        if temp is not None:
            keep &= set(tiles.index[temp.notna()])
            truns = [(f"temperature_{window}", pd.DataFrame({"temperature_c": temp}), 32),
                     (f"granite+T_on_{window}", plus_temperature(gran_all, temp), 32)]
            truns += [(f"{name.replace('/', '_')}+T_{window}", plus_temperature(f, temp), pcs)
                      for name, f in tf.items() if name.endswith("/e1") or name == "raw"]
        for k, (rname, f, p) in enumerate(runs + truns):
            log(f"benchmark {rname} (pcs {p})")
            if k >= len(runs):                       # the temperature sets
                with with_temperature(be):
                    part = be.run(bundle, f, rname, TARGETS, p, keep)
            else:
                part = be.run(bundle, f, rname, TARGETS, p, keep)
            part["window"], part["pcs"], part["set"] = window, p, "paired"
            part["feature_set"] = rname.removesuffix(f"_{window}").removesuffix(f"_{window}_pcs0")
            res_all.append(part)
    if res_all:
        pd.concat(res_all).to_csv(out_dir / "biogoship_paired.csv", index=False)
        log(f"-> {out_dir / 'biogoship_paired.csv'}")


def year_tiles(tiles, years) -> set:
    """Tiles whose mean sample time falls in [years[0], years[1]] (inclusive; None = open); all if years is None."""
    import pandas as pd

    if not years:
        return set(tiles.index)
    y = pd.to_datetime(tiles["sample_time_mean"], utc=True, errors="coerce").dt.year
    lo, hi = years
    ok = y.notna() & (y >= (lo if lo is not None else -10**9)) & (y <= (hi if hi is not None else 10**9))
    return set(tiles.index[ok])


def year_suffix(years) -> str:
    if not years:
        return ""
    lo, hi = years
    return f"_{lo or ''}-{hi or ''}"


def diagnose(cfg, out_dir: Path, windows, sst_file: Path, log=print, pace: str = "visible",
             years: tuple | None = None, spline_weight: float | None = None) -> None:
    """Why is E1 below Granite on Bio-GO-SHIP? Probe-side tests on one common set of paired tiles (every
    embedding, in-situ temperature and satellite SST present), the bundle's protocol otherwise unchanged:
      - all dimensions (pcs 0) vs the protocol's 32 PCs, for E1 and for Granite (512 dimensions both);
      - in-situ temperature (+T) and satellite SST (+SST, MUR at the sample day; Granite's input has an SST
        channel) as the same cubic spline, alone and added to each set, at 32 PCs and at pcs 0;
      - E1 pooled over larger neighbourhoods (e1r2 = 5 x 5 cells, e1r5 = 11 x 11 ~ 13 km, Granite's tile is
        12.6 km), when the embeddings were made with --pool-radii.
    spline_weight (--diag-sst-weight w): only the runs with a covariate (T or SST spline alone and added to
    each set), the spline multiplied by w so the ridge barely shrinks it (w = 100: practically unpenalised;
    the same as fitting the spline by least squares and the embedding by ridge on what it leaves). Tests
    whether the shared penalty keeps the probe from using the downstream temperature (J5T's C, 2026-12-19).
    -> biogoship_diagnose[_<pace>][_<years>][_w<w>].csv (same columns as biogoship_paired.csv); each run's
    bundle folder eval_<name> (per_cruise.csv, predictions) carries the same suffix."""
    import re

    import pandas as pd

    bundle = bundle_dir(cfg)
    be = load_bench(bundle)
    samples = sample_points(bundle)
    tiles = pd.read_csv(bundle / "tiles.csv", index_col="tile_key")
    members = {tk: str(v).split(";") for tk, v in tiles["sample_keys"].items()}
    temp = tiles["temperature_c"]
    sst = None
    if sst_file.exists():
        sv = pd.read_csv(sst_file)
        sst = tile_features(samples, members, sv.set_index("key")[["sst_c"]]).reindex(tiles.index)[0]
        ok = temp.notna() & sst.notna()
        log(f"diagnose: satellite SST for {int(sst.notna().sum()):,} of {len(tiles):,} tiles; vs in-situ temperature "
            f"r {np.corrcoef(temp[ok], sst[ok])[0, 1]:.3f}, mean difference (SST - in situ) "
            f"{float((sst - temp)[ok].mean()):+.2f} C, |difference| median {float((sst - temp)[ok].abs().median()):.2f} C")
    else:
        log(f"diagnose: no {sst_file}; the +SST sets are skipped (run scripts/biogoship_sst.py)")
    gran = be.load_features(bundle / "granite" / "tile_embeddings.npy", tiles)
    res = []
    wtag = "" if spline_weight is None else f"w{spline_weight:g}"
    sfx = ("" if pace == "visible" else f"_{pace}") + year_suffix(years) + (f"_{wtag}" if wtag else "")
    for window in windows:
        feats = sample_features(out_dir, window, pace)
        if not feats:
            log(f"diagnose {window}: no embeddings_{window}_{pace}.npz")
            continue
        tf = {n: tile_features(samples, members, f).reindex(tiles.index) for n, f in feats.items()
              if n == "raw" or re.search(r"/e1(r\d+)?$", n)}
        keep = set(tiles.index[temp.notna()]) & year_tiles(tiles, years)
        if sst is not None:
            keep &= set(tiles.index[sst.notna()])
        for f in tf.values():
            keep &= set(f.index[f.notna().all(1)])
        log(f"diagnose {window}: {len(keep):,} tiles with every set ({', '.join(tf)}), temperature"
            f"{' and SST' if sst is not None else ''}")
        covs = {"T": temp} | ({"SST": sst} if sst is not None else {})
        runs = []   # (name, features, pcs, spline covariate or None)
        for cn, cv in covs.items():
            runs.append(({"T": "temperature", "SST": "sst"}[cn], pd.DataFrame({"c": cv}), 32, cn))
        for name, f in [("granite", gran)] + [(n.replace("/", "_"), f) for n, f in tf.items()]:
            pcs_list = [32] if name == "raw" else [32, 0]
            for p in pcs_list:
                tag = "" if p == 32 else "_pcs0"
                if not wtag:
                    runs.append((f"{name}{tag}", f, p, None))
                for cn, cv in covs.items():
                    runs.append((f"{name}{tag}+{cn}{wtag}", plus_temperature(f, cv), p, cn))
        for rname, f, p, cn in runs:
            full = f"{rname}_{window}{sfx}"
            log(f"diagnose {full} (pcs {p})")
            if cn is not None:
                with with_temperature(be, spline_weight=spline_weight or 1.0):
                    part = be.run(bundle, f, full, TARGETS, p, keep)
            else:
                part = be.run(bundle, f, full, TARGETS, p, keep)
            part["window"], part["pcs"], part["set"], part["feature_set"] = window, p, "diagnose", rname
            res.append(part)
    if not res:
        return
    d = pd.concat(res)
    d.to_csv(out_dir / f"biogoship_diagnose{sfx}.csv", index=False)
    log(f"-> {out_dir / f'biogoship_diagnose{sfx}.csv'}")
    log("Bio-GO-SHIP diagnose: explained % of non-technical variance")
    log(d.pivot_table(index=["window", "feature_set"], columns="target", values="explained_of_nontechnical",
                      sort=False)[TARGETS].mul(100).round(2).to_string())


DIAG2_SETS = ("granite", "raw", "j5_A_s1/e1", "j5_A_s1/e1r5", "v3_A_s1/e1", "j5t_A_s1/e1")


def diagnose2(cfg, out_dir: Path, windows, sst_file: Path, interact: int = 10, log=print, pace: str = "visible",
             years: tuple | None = None) -> None:
    """Follow-up to diagnose (tracker causes 8 and 9), on the same common tiles, at the protocol's 32 PCs:
      +TxPC / +SSTxPC  temperature (or SST) spline plus the products of the first `interact` PCs with it
                       (optics x temperature interactions; Granite learned optics and SST jointly)
      +SSTf            SST spline plus the SST field over the 12.6 km box: SD and mean gradient magnitude
      +SSTfxPC         both
    for Granite, raw and the DIAG2_SETS embeddings present. -> biogoship_diagnose2.csv"""
    import re

    import pandas as pd

    bundle = bundle_dir(cfg)
    be = load_bench(bundle)
    samples = sample_points(bundle)
    tiles = pd.read_csv(bundle / "tiles.csv", index_col="tile_key")
    members = {tk: str(v).split(";") for tk, v in tiles["sample_keys"].items()}
    temp = tiles["temperature_c"]
    sv = pd.read_csv(sst_file).set_index("key")
    if not {"sst_sd_c", "sst_grad_c_per_km"} <= set(sv.columns):
        raise SystemExit(f"{sst_file} has no SST field columns: rerun scripts/biogoship_sst.py (2026-12-14 or later)")
    sf = tile_features(samples, members, sv[["sst_c", "sst_sd_c", "sst_grad_c_per_km"]]).reindex(tiles.index)
    sf.columns = ["sst", "sd", "grad"]
    gran = be.load_features(bundle / "granite" / "tile_embeddings.npy", tiles)
    res = []
    for window in windows:
        feats = sample_features(out_dir, window, pace)
        if not feats:
            log(f"diagnose2 {window}: no embeddings_{window}_{pace}.npz")
            continue
        tf = {n: tile_features(samples, members, f).reindex(tiles.index) for n, f in feats.items()
              if n == "raw" or (re.search(r"/e1(r\d+)?$", n) and n in DIAG2_SETS)}
        keep = set(tiles.index[temp.notna()]) & set(sf.index[sf.notna().all(1)]) & year_tiles(tiles, years)
        for f in tf.values():
            keep &= set(f.index[f.notna().all(1)])
        log(f"diagnose2 {window}: {len(keep):,} tiles with every set ({', '.join(tf)}), temperature and the SST field")

        def cat(f, *cols):
            out = f.copy()
            out.columns = [str(c) for c in out.columns]
            for i, c in enumerate(cols):
                out[f"_c{i}"] = c.reindex(out.index).to_numpy(float)
            return out

        runs = [("sst_field", cat(pd.DataFrame(index=tiles.index), sf["sd"], sf["grad"], sf["sst"]), 2, 0)]
        for name, f in [("granite", gran)] + [(n.replace("/", "_"), f) for n, f in tf.items()]:
            runs += [(f"{name}+TxPC", cat(f, temp), 0, interact),
                     (f"{name}+SSTxPC", cat(f, sf["sst"]), 0, interact),
                     (f"{name}+SSTf", cat(f, sf["sd"], sf["grad"], sf["sst"]), 2, 0),
                     (f"{name}+SSTfxPC", cat(f, sf["sd"], sf["grad"], sf["sst"]), 2, interact)]
        for rname, f, n_lin, inter in runs:
            full = f"{rname}_{window}"
            log(f"diagnose2 {full}")
            with with_temperature(be, n_lin=n_lin, interact=inter):
                part = be.run(bundle, f, full, TARGETS, 32, keep)
            part["window"], part["pcs"], part["set"], part["feature_set"] = window, 32, "diagnose2", rname
            res.append(part)
    if not res:
        return
    d = pd.concat(res)
    sfx = ("" if pace == "visible" else f"_{pace}") + year_suffix(years)
    d.to_csv(out_dir / f"biogoship_diagnose2{sfx}.csv", index=False)
    log(f"-> {out_dir / f'biogoship_diagnose2{sfx}.csv'}")
    log("Bio-GO-SHIP diagnose2: explained % of non-technical variance")
    log(d.pivot_table(index=["window", "feature_set"], columns="target", values="explained_of_nontechnical",
                      sort=False)[TARGETS].mul(100).round(2).to_string())


def diag_years(args):
    if not args.diag_years:
        return None
    lo, hi = (None if v == "-" else int(v) for v in args.diag_years)
    return lo, hi


def pace_subset(cfg, out_dir: Path, windows, pcs: int = 32, log=print) -> None:
    import pandas as pd

    bundle = bundle_dir(cfg)
    be = load_bench(bundle)
    samples = sample_points(bundle)
    tiles = pd.read_csv(bundle / "tiles.csv", index_col="tile_key")
    members = {tk: str(v).split(";") for tk, v in tiles["sample_keys"].items()}
    res = []
    for window in windows:
        vis, drop = sample_features(out_dir, window, "visible"), sample_features(out_dir, window, "drop")
        if not vis or not drop:
            continue
        npace = _tile_any(samples, members, vis["_n_pace"]).reindex(tiles.index).fillna(0)
        sets = {f"{n}|{p}": tile_features(samples, members, d[n]).reindex(tiles.index)
                for n in vis if n.endswith("/e1") for p, d in (("visible", vis), ("drop", drop))}
        keep = set(npace.index[npace > 0])
        for f in sets.values():
            keep &= set(f.index[f.notna().all(1)])
        by = tiles.loc[sorted(keep), "cruise"].value_counts().to_dict()
        if len(by) < 2 or len(keep) < 20:
            log(f"biogoship pace {window}: {len(keep)} tiles with PACE in {by}; too few, skipped")
            continue
        log(f"biogoship pace {window}: {len(keep)} benchmark tiles with PACE in the window, by cruise {by}")
        runs = [(f"pace_granite_{window}", be.load_features(bundle / "granite" / "tile_embeddings.npy", tiles), 32)]
        runs += [(f"pace_{k.replace('/', '_').replace('|', '_')}_{window}", f, pcs) for k, f in sets.items()]
        for rname, f, p in runs:
            part = be.run(bundle, f, rname, TARGETS, p, keep)
            part["window"], part["set"] = window, "pace_era"
            part["feature_set"] = rname
            res.append(part)
    if res:
        pd.concat(res).to_csv(out_dir / "biogoship_pace.csv", index=False)
        log(f"-> {out_dir / 'biogoship_pace.csv'}")


# ----------------------------------------------------------------------------- extended set
def extended_tiles(cfg, bundle: Path):
    """(tiles frame, {tile: sample keys}) grouping all samples by the new model's input."""
    import pandas as pd

    from ..grid import grids

    s = sample_points(bundle)
    gl = grids(cfg)
    slot = []
    for la, lo in zip(s["lat"].to_numpy(float), s["lon"].to_numpy(float)):
        lab = "none"
        for g in gl:
            x, y = g.proj.forward(np.array([lo]), np.array([la]))
            k = int(g.slots(x, y)[0])
            if k >= 0:
                lab = f"{g.zone}:{k}"
                break
        slot.append(lab)
    s["slot"] = slot
    s["day"] = s["time_utc"].str[:10]
    s["platform_level"] = s["platform"].where(s["platform"].isin(PLATFORM_LEVELS), "NovaSeq X")
    # depth covariate as the bundle's benchmark_eval: read pairs sequenced since R71 (2026-11-24); bundles
    # before that have only ko_reads (KO-assigned reads, which partly track the eukaryote fraction)
    depth = "read_pairs" if "read_pairs" in s.columns else "ko_reads"
    s["log10_depth"] = np.log10(s[depth].astype(float))
    # samples without a sequencing depth (R71: 2 HiSeq I09N-2016 samples lack read pairs; the bundle's own
    # benchmark has them in no tile) cannot be corrected for depth: left out, as there
    s = s[np.isfinite(s["log10_depth"])]
    g = s.groupby(["cruise", "slot", "day", "platform_level"], sort=True)
    rows, members = [], {}
    for i, ((cruise, sl, day, plat), d) in enumerate(g):
        tk = f"x{i:05d}"
        members[tk] = list(d["sample_key"])
        rows.append({"tile_key": tk, "cruise": cruise, "platform_level": plat, "k_samples": len(d),
                     "sample_keys": ";".join(d["sample_key"]), "log10_depth": float(d["log10_depth"].mean()),
                     "slot": sl, "day": day})
    return pd.DataFrame(rows).set_index("tile_key"), members


def technical3(y, plat_codes, logtot):
    """benchmark_eval.technical with a categorical platform (one indicator per non-reference level)."""
    from sklearn.preprocessing import SplineTransformer

    levels = sorted(set(plat_codes))
    ind = [(plat_codes == lv).astype(float)[:, None] for lv in levels[1:]]
    X = np.hstack([np.ones((len(y), 1)), *ind, SplineTransformer(n_knots=8, degree=3).fit_transform(logtot[:, None])])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    fit = X @ beta
    return y - (fit - y.mean(0)), fit - fit.mean(0)


def run_extended(be, tiles, targets_by: dict, feats, name: str, pcs: int, keep: set, out_dir: Path):
    """benchmark_eval.run's protocol on the extended tiles (categorical platform; within-tile noise from
    the extended tiles' own same-tile pairs)."""
    import pandas as pd

    parts = []
    od = out_dir / f"ext_{name}"
    od.mkdir(exist_ok=True)
    for t, Yall in targets_by.items():
        Y = Yall.loc[[k for k in Yall.index if k in keep]]
        tt = tiles.loc[Y.index]
        x = feats.loc[Y.index].to_numpy(float)
        y = Y.to_numpy(float)
        cr = tt["cruise"].to_numpy()
        ya, tech = technical3(y, tt["platform_level"].to_numpy(), tt["log10_depth"].to_numpy())
        pred = np.full_like(ya, np.nan)
        for c in np.unique(cr):
            te, tr = np.where(cr == c)[0], np.where(cr != c)[0]
            a, b = be.features_fold(x, tr, te, pcs)
            pred[te] = be.ridge_loco_alpha(a, ya[tr], b, cr[tr])
        np.savez_compressed(od / f"predictions_{t}.npz", predicted=pred.astype(np.float32), observed=ya.astype(np.float32),
                            tile_key=Y.index.to_numpy(), columns=np.array(Y.columns), cruise=cr)
        yac, res = ya - ya.mean(0), ya - pred
        r2 = 1 - (res ** 2).sum(0) / (yac ** 2).sum(0)
        tot = ((y - y.mean(0)) ** 2).sum()
        p = {"target": t, "features": name, "tiles": len(y), "columns": y.shape[1], "technical": (tech ** 2).sum() / tot,
             "explained": ((yac ** 2).sum() - (res ** 2).sum()) / tot, "median_column_r2": float(np.median(r2))}
        p["explained_of_nontechnical"] = p["explained"] / (1 - p["technical"])
        parts.append(p)
    return pd.DataFrame(parts)


def extended(cfg, out_dir: Path, windows, pcs: int = 32, sets_other=("e1",), log=print) -> None:
    import pandas as pd

    bundle = bundle_dir(cfg)
    be = load_bench(bundle)
    tiles, members = extended_tiles(cfg, bundle)
    tiles.to_csv(out_dir / "biogoship_extended_tiles.csv")
    samples = sample_points(bundle)
    targets_by = {}
    for t in TARGETS:
        st = pd.read_csv(bundle / "targets_sample" / f"{t}.csv.gz", index_col="sample_key")
        rows = {tk: st.loc[[m for m in ms if m in st.index]].mean(0) for tk, ms in members.items()
                if any(m in st.index for m in ms)}
        targets_by[t] = pd.DataFrame(rows).T
    log(f"biogoship extended: {len(samples):,} samples -> {len(tiles):,} tiles in {tiles['cruise'].nunique()} cruises; "
        f"platform levels {tiles['platform_level'].value_counts().to_dict()}")
    res = []
    for window in windows:
        feats = sample_features(out_dir, window, "visible")
        if not feats:
            continue
        tf = {n: tile_features(samples, members, f).reindex(tiles.index) for n, f in feats.items()
              if not n.startswith("_") and wanted(n, window, sets_other)}
        keep = set(tiles.index)
        for f in tf.values():
            keep &= set(f.index[f.notna().all(1)])
        log(f"biogoship extended {window}: {len(keep):,} tiles with every feature set, by cruise "
            f"{tiles.loc[sorted(keep), 'cruise'].value_counts().to_dict()}")
        for n, f in tf.items():
            part = run_extended(be, tiles, targets_by, f, f"{n.replace('/', '_')}_{window}", pcs, keep, out_dir)
            part["window"], part["set"], part["feature_set"] = window, "extended", n
            res.append(part)
            log(f"  {n:14s} " + "  ".join(f"{r.target} {100 * r.explained_of_nontechnical:.2f}" for r in part.itertuples()))
    if res:
        pd.concat(res).to_csv(out_dir / "biogoship_extended.csv", index=False)
        log(f"-> {out_dir / 'biogoship_extended.csv'}")


# ----------------------------------------------------------------------------- seen / unseen
def tile_geo_labels(tiles, split_config: Path) -> "pd.Series":  # noqa: F821
    """Benchmark tile -> the J5 run's geographic label of the catalog_v1 tile holding it ('train', 'geo_test',
    'buffer'; 'none' outside every region tile)."""
    import pandas as pd

    from ..catalog import point_tile
    from ..config import load_config
    from ..loader import geographic_labels, label_grids

    jc = load_config(split_config)
    lab = geographic_labels(jc, label_grids(jc))
    return pd.Series({tk: lab.get(point_tile(float(la), float(lo))[0], "none")
                      for tk, la, lo in zip(tiles.index, tiles["sample_lat"], tiles["sample_lon"])})


def subset_scores(pred_file: Path, groups: "pd.Series") -> list[dict]:  # noqa: F821
    """Explained share within each tile group: 1 - SS(residual) / SS(observed around the pooled mean), from
    the leave-one-cruise-out predictions (so it adds up with the pooled score)."""
    z = np.load(pred_file, allow_pickle=True)
    o, q = z["observed"].astype(float), z["predicted"].astype(float)
    g = groups.reindex(z["tile_key"]).fillna("none").to_numpy()
    oc = o - o.mean(0)
    out = []
    for lv in sorted(set(g)):
        m = g == lv
        out.append({"group": lv, "tiles": int(m.sum()),
                    "explained": float(1 - ((o[m] - q[m]) ** 2).sum() / max((oc[m] ** 2).sum(), 1e-12))})
    return out


def seen_unseen(cfg, out_dir: Path, split_config: Path, log=print) -> None:
    """Scores of the paired feature sets split by (a) the J5 geographic label of each tile (was the tile in
    J5's training set?) and (b) cruise era (before 2018 the training imagery has no matching year). Reads the
    leave-one-cruise-out predictions of the paired step (<bundle>/eval_<features>/), so run it right after."""
    import pandas as pd

    bundle = bundle_dir(cfg)
    f = out_dir / "biogoship_paired.csv"
    if not f.exists():
        log("biogoship split: no biogoship_paired.csv")
        return
    tiles = pd.read_csv(bundle / "tiles.csv", index_col="tile_key")
    geo = tile_geo_labels(tiles, split_config)
    yr = pd.to_datetime(tiles["sample_time_mean"], utc=True, errors="coerce").dt.year
    era = pd.Series(np.where(yr < PRE_SATELLITE_YEAR, "pre2018", "2018on"), index=tiles.index)
    log(f"biogoship split: J5 labels of the 1,215 tiles {geo.value_counts().to_dict()}; era {era.value_counts().to_dict()}")
    p = pd.read_csv(f)
    rows = []
    for (feat, window), _ in p.groupby(["features", "window"], sort=False):
        for t in TARGETS:
            pf = bundle / f"eval_{feat}" / f"predictions_{t}.npz"
            if not pf.exists():
                continue
            for split, gr in (("geo", geo), ("era", era)):
                for r in subset_scores(pf, gr):
                    rows.append({"features": feat, "window": window, "target": t, "split": split, **r})
    if not rows:
        log("biogoship split: no prediction files")
        return
    d = pd.DataFrame(rows)
    d.to_csv(out_dir / "biogoship_split.csv", index=False)
    for split in ("geo", "era"):
        x = d[(d["split"] == split) & d["target"].isin(["clr_all", "C"])]
        log(f"biogoship split by {split}: explained % within each group (LOCO predictions)")
        log(x.pivot_table(index=["window", "features"], columns=["target", "group"], values="explained",
                          sort=False).mul(100).round(2).to_string())
    log(f"-> {out_dir / 'biogoship_split.csv'}")


# ----------------------------------------------------------------------------- report
def ko_comparison(bundle: Path, new: str, ref: str, target: str = "clr_all", margin: float = 0.1, min_cruises: int = 9):
    """Per KO: R^2 of `new` and `ref` (same tiles) and the cruises where new has the lower squared
    error. Returns (frame, n ahead by >= margin, n ahead by >= margin and in >= min_cruises cruises)."""
    import pandas as pd

    a = np.load(bundle / f"eval_{new}" / f"predictions_{target}.npz", allow_pickle=True)
    b = np.load(bundle / f"eval_{ref}" / f"predictions_{target}.npz", allow_pickle=True)
    assert (a["tile_key"] == b["tile_key"]).all()
    o = a["observed"]
    oc = o - o.mean(0)
    r2a = 1 - ((o - a["predicted"]) ** 2).sum(0) / (oc ** 2).sum(0)
    r2b = 1 - ((o - b["predicted"]) ** 2).sum(0) / (oc ** 2).sum(0)
    cr = a["cruise"]
    wins = np.zeros(o.shape[1], int)
    for c in np.unique(cr):
        m = cr == c
        wins += (((o[m] - a["predicted"][m]) ** 2).sum(0) < ((o[m] - b["predicted"][m]) ** 2).sum(0)).astype(int)
    df = pd.DataFrame({"column": a["columns"], "r2_new": r2a, "r2_ref": r2b, "cruises_better": wins,
                       "n_cruises": len(np.unique(cr))})
    ahead = (df["r2_new"] - df["r2_ref"]) >= margin
    return df, int(ahead.sum()), int((ahead & (df["cruises_better"] >= min_cruises)).sum())


def report(cfg, out_dir: Path, log=print) -> None:
    import pandas as pd

    bundle = bundle_dir(cfg)
    f = out_dir / "biogoship_paired.csv"
    if not f.exists():
        log("biogoship report: no biogoship_paired.csv")
        return
    p = pd.read_csv(f)
    for window, d in p.groupby("window", sort=False):
        if window == "-":
            continue
        ref = d[d["features"] == f"granite_on_{window}"].set_index("target")
        tab = d.pivot_table(index="features", columns="target", values="explained_of_nontechnical", sort=False)[TARGETS]
        rep = d.pivot_table(index="features", columns="target", values="explained_of_reproducible", sort=False)[TARGETS]
        log(f"Bio-GO-SHIP paired benchmark, window {window}, {int(ref['tiles'].iloc[0]):,} tiles: explained % of "
            f"non-technical variance (Granite rerun on the same tiles first)")
        log(tab.mul(100).round(2).to_string())
        log("  % of reproducible non-technical variance:")
        log(rep.mul(100).round(2).to_string())
        log("  difference to Granite on the same tiles (percentage points):")
        log(tab.sub(tab.loc[f"granite_on_{window}"], axis=1).mul(100).round(2).to_string())
        med = d.pivot_table(index="features", columns="target", values="median_column_r2", sort=False)[TARGETS]
        log("  median per-column R^2:")
        log(med.round(4).to_string())
        rows = []
        for name in d["features"].unique():
            if name.startswith("granite"):
                continue
            try:
                _, n1, n9 = ko_comparison(bundle, name, f"granite_on_{window}")
            except (FileNotFoundError, AssertionError):
                continue
            rows.append({"features": name, "KOs ahead >= 0.1": n1, "and in >= 9 cruises": n9})
        if rows:
            log("  all-KO comparison with Granite (3,933 KOs):")
            log(pd.DataFrame(rows).to_string(index=False))
        pcs = []
        for name in d["features"].unique():
            pc = bundle / f"eval_{name}" / "per_cruise.csv"
            if pc.exists():
                c = pd.read_csv(pc)
                pcs.append(c[c["target"].isin(["C", "clr_all"])])
        if pcs:
            c = pd.concat(pcs)
            c = c[c["cruise"].isin(FOCUS_CRUISES)]
            log("  per cruise (C and all KOs): level bias / pattern r / within-cruise SD")
            c["cell"] = (c["bias_mean"].round(2).astype(str) + " / " + c["r_median"].round(2).astype(str)
                         + " / " + c["sd_obs_median"].round(2).astype(str))
            log(c.pivot_table(index=["target", "cruise"], columns="features", values="cell", aggfunc="first").to_string())
    for name, label in (("biogoship_pace.csv", "PACE-era subset"), ("biogoship_extended.csv", "extended set")):
        g = out_dir / name
        if g.exists():
            d = pd.read_csv(g)
            log(f"Bio-GO-SHIP {label}: explained % of non-technical variance")
            log(d.pivot_table(index=["window", "feature_set"], columns="target", values="explained_of_nontechnical",
                              sort=False)[TARGETS].mul(100).round(2).to_string())


def main(argv=None) -> None:
    from ..config import load_config

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=["stage1_A", "stage1_B", "stage1_C"])
    ap.add_argument("--weights", default="final")
    ap.add_argument("--tag", default="stage1")
    ap.add_argument("--steps", nargs="+", default=["embed", "paired", "split", "pace", "extended", "report"],
                    choices=["embed", "paired", "split", "pace", "extended", "report", "diagnose", "diagnose2"])
    ap.add_argument("--no-temperature", action="store_true",
                    help="paired: leave out the in-situ temperature sets (temperature, granite+T, <run>/e1+T, raw+T)")
    ap.add_argument("--split-config", default="config/j5_florida_biogoship.yaml",
                    help="split: the config whose geographic labels define seen / held-out tiles (J5)")
    ap.add_argument("--windows", nargs="+", default=["causal", "retro"], choices=["causal", "retro"])
    ap.add_argument("--pcs", type=int, default=32)
    ap.add_argument("--sets-other", nargs="+", default=["e1"],
                    help="embedding levels scored in windows other than causal (causal: all)")
    ap.add_argument("--pool-radii", nargs="+", type=int, default=[1],
                    help="embed: E1 also over (2 r + 1)^2 cells for each r > 1 (feature e1r<r>); 1 = the usual 3 x 3")
    ap.add_argument("--paces", nargs="+", default=["visible", "drop"], help="embed: PACE settings")
    ap.add_argument("--diag-pace", default="visible",
                    help="diagnose / diagnose2: score embeddings_<window>_<pace>.npz (e.g. modis: MODIS-only context); "
                         "output biogoship_diagnose[2]_<pace>.csv")
    ap.add_argument("--diag-years", nargs=2, default=None, metavar=("FROM", "TO"),
                    help="diagnose / diagnose2: only tiles sampled in these years ('-' = open), e.g. 2018 -")
    ap.add_argument("--diag-sst-weight", type=float, default=None,
                    help="diagnose: only the + T / + SST runs, spline columns x this weight (100 = practically "
                         "unpenalised); output biogoship_diagnose[...]_w<weight>.csv")
    ap.add_argument("--sst-file", default=None,
                    help="diagnose: per-sample satellite SST (scripts/biogoship_sst.py; default "
                         "<data_root>/eval_external/biogoship_sst.csv)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)
    cfg = load_config()
    out_dir = cfg.data_root / "runs" / f"eval_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = bundle_dir(cfg)
    if not (bundle / "benchmark_eval.py").exists():
        raise SystemExit(f"bundle not found: unzip benchmark_export.zip to {bundle}")
    if "embed" in args.steps:
        import torch   # GPU environment only; the scoring steps need numpy, pandas and scikit-learn

        from .evaluate import embed, load_run

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        models, tcfg = [], None
        for r in args.runs:
            m, info = load_run(cfg, r, args.weights, device)
            models.append((m, info))
            tcfg = tcfg or m.train_config
            print(f"loaded {info['run']}: arm {info['arm']}, step {info['step']:,}, {info['weights']}", flush=True)
        stores = {(m.train_config.get("data") or {}).get("tile_store") or "v2" for m, _ in models}
        if len(stores) > 1:
            raise SystemExit(f"runs trained on different tile stores {sorted(stores)}: embed them separately")
        from ..loader import set_tile_store

        set_tile_store(cfg, stores.pop())   # v3 runs read the v3 store
        from .evaluate import follow_run_stats

        follow_run_stats(cfg, models)       # each run's own statistics (J5); older runs: Florida's (stats_dir)
        (out_dir / "models.json").write_text(json.dumps([i for _, i in models], indent=1))
        pts = sample_points(bundle)[["key", "lat", "lon", "time_utc"]].drop_duplicates("key").reset_index(drop=True)
        from . import evaluate as ev

        ev.POOL_RADII = list(args.pool_radii)
        embed(cfg, models, out_dir, tcfg, args.windows, args.paces, args.batch, args.workers, args.limit,
              points=pts)
    if "paired" in args.steps:
        paired(cfg, out_dir, args.windows, args.pcs, tuple(args.sets_other), use_temperature=not args.no_temperature)
    if "split" in args.steps:
        from ..config import REPO_ROOT

        sc = Path(args.split_config)
        seen_unseen(cfg, out_dir, sc if sc.is_absolute() else REPO_ROOT / sc)
    if "pace" in args.steps:
        pace_subset(cfg, out_dir, args.windows, args.pcs)
    if "extended" in args.steps:
        extended(cfg, out_dir, args.windows, args.pcs, tuple(args.sets_other))
    if "diagnose" in args.steps:
        sf = Path(args.sst_file) if args.sst_file else cfg.data_root / "eval_external" / "biogoship_sst.csv"
        diagnose(cfg, out_dir, args.windows, sf, pace=args.diag_pace, years=diag_years(args),
                 spline_weight=args.diag_sst_weight)
    if "diagnose2" in args.steps:
        sf = Path(args.sst_file) if args.sst_file else cfg.data_root / "eval_external" / "biogoship_sst.csv"
        diagnose2(cfg, out_dir, args.windows, sf, pace=args.diag_pace, years=diag_years(args))
    if "report" in args.steps:
        report(cfg, out_dir)


if __name__ == "__main__":
    main()
