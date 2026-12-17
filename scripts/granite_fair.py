"""Granite vs our E1 on the Granite project's own eDNA test: its targets, folds, probe and metric.

Our Florida benchmark (RESULTS.md, Granite benchmark) scores Granite at ~0.25 (16S family mean): our
targets (NMF k5-k20 fitted on training years, pc, phyto, taxon), train < 2024 / test 2024, ridge, median
test R^2 per family. The Granite project reports ~0.40 for Granite alone: Hellinger NMF 16S k7 / 18S k8
fitted on all samples, CatBoost on the embedding, grouped 5-fold CV over all years (event date, 12.6 km
block, cruise; 3 repeats), mean over components of the pooled out-of-fold R^2. This script puts our
embeddings through that exact test, next to Granite, on the same rows and folds.

Two steps:

  prepare (laptop; reads multimodal_granite and eval_targets):
    python scripts/granite_fair.py prepare --root .. --out ../eval_results/granite_fair/granite_fair_inputs.npz
  -> per assay: group_id, our evaluation key (lat|lon|time; empty when the sample is not in our evaluation
     set, i.e. before 2018), the NMF scores, the Granite embedding (the project's bundle), and the project's
     fold assignment and groups for each scheme and repeat (read from its OOF files, so identical).

  run (cluster CPU; reads embeddings_<window>_visible.npz of an evaluation):
    python scripts/granite_fair.py run --inputs data/eval_external/granite_fair_inputs.npz \
        --emb-dir data/runs/eval_stage2_j5 --sets v3_A_s1/e1 j5_A_s1/e1 --out data/runs/granite_fair

Schemes: event_date, block12.6km, cruise (the project's folds; inner validation split for CatBoost early
stopping drawn as the project does), plus year2024 (train < 2024, test 2024, as our benchmark).
Probes: catboost (the project's settings) and ridge (standardised, penalty by grouped 5-fold CV on the
training rows). Rows: "paired" = rows where every feature set exists (our sets need a valid observation);
Granite is also scored on all of the project's rows ("granite_allrows") to reproduce its numbers.
No covariates (the project's Granite-only model has none).

Outputs: oof.csv.gz (every out-of-fold prediction), summary.csv (pooled R^2 per target / scheme / probe /
set, mean over repeats), compare.csv (mean over components, set - granite with a 95 % cluster bootstrap
over the scheme's groups, 2,000 draws).
"""

from __future__ import annotations

import argparse
import io
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMES = ["event_date", "block12.6km", "cruise"]
OOF = {"16s": "16s_NMF1_NMF2_NMF3_NMF4_NMF5_NMF6_NMF7", "18s": "18s_NMF1_NMF2_NMF3_NMF4_NMF5_NMF6_NMF7_NMF8"}


# ----------------------------------------------------------------------------------------------- prepare
def prepare(args) -> None:
    root = Path(args.root)
    cv = root / "multimodal_granite/sensitivity/outputs/nmf_feature_block_cv"
    with zipfile.ZipFile(root / "multimodal_granite/eDNA_processing/edna_physchem_granite_embeddings_bundle.zip") as z:
        meta = pd.read_csv(io.BytesIO(z.read("metadata.csv")),
                           usecols=["group_id", "edna_time", "cruise_id", "phys_temp"])
        emb = np.load(io.BytesIO(z.read("embeddings.npy"))).astype("f4")
    brow = {g: i for i, g in enumerate(meta["group_id"])}
    out = {}
    for assay, stem in OOF.items():
        marker = assay.upper()
        o = pd.concat([pd.read_csv(cv / f"{stem}_oof.csv.gz"), pd.read_csv(cv / f"{stem}_cruise_oof.csv.gz")])
        o = o[o["block"] == "granite"]
        first = o[(o["scheme"] == "event_date") & (o["repeat"] == 0) & (o["target"] == "NMF1")]
        gid = first["group_id"].to_numpy()                       # the project's row order
        targets = sorted(o["target"].unique(), key=lambda s: int(s[3:]))
        Y = np.column_stack([o[(o["scheme"] == "event_date") & (o["repeat"] == 0) & (o["target"] == t)]
                             .set_index("group_id").loc[gid, "observed"].to_numpy(float) for t in targets])
        t = pd.read_csv(root / f"eval_targets/edna_{marker}.csv.gz", dtype={"sample_id": str},
                        usecols=["sample_id", "lat", "lon", "time_utc"]).drop_duplicates("sample_id")
        t["key"] = t["lat"].round(5).astype(str) + "|" + t["lon"].round(5).astype(str) + "|" + t["time_utc"].astype(str)
        key = pd.Series(gid).map(dict(zip(t["sample_id"], t["key"]))).fillna("").to_numpy()
        year = pd.to_datetime(meta.set_index("group_id").loc[gid, "edna_time"], utc=True).dt.year.to_numpy()
        out[f"{assay}/group_id"] = np.asarray(gid.tolist(), dtype="U")
        out[f"{assay}/key"] = np.asarray(key.tolist(), dtype="U")
        out[f"{assay}/targets"] = np.array(targets)
        out[f"{assay}/Y"] = Y
        out[f"{assay}/year"] = np.asarray(year, dtype=int)
        out[f"{assay}/granite"] = emb[[brow[g] for g in gid]]
        out[f"{assay}/temp"] = meta.set_index("group_id").loc[gid, "phys_temp"].to_numpy(float)  # in-situ CTD, C
        for sc in SCHEMES:
            for rep in sorted(o["repeat"].unique()):
                r = o[(o["scheme"] == sc) & (o["repeat"] == rep) & (o["target"] == "NMF1")].set_index("group_id").loc[gid]
                out[f"{assay}/fold/{sc}/{rep}"] = r["fold"].to_numpy(int)
                out[f"{assay}/group/{sc}/{rep}"] = np.asarray(r["group"].astype(str).tolist(), dtype="U")
        print(f"{assay}: {len(gid)} rows, {len(targets)} targets, in our evaluation set {int((key != '').sum())}, "
              f"years {year.min()}-{year.max()}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **out)
    print(f"-> {args.out}")


# --------------------------------------------------------------------------------------------------- run
def inner_val(train_idx, groups, frac, seed):
    """As multimodal_granite/sensitivity/spatial_block_sensitivity.inner_val."""
    rng = np.random.default_rng(seed)
    g = groups[train_idx]
    uniq = np.unique(g)
    n_val = max(1, int(round(len(uniq) * frac)))
    val_g = set(rng.choice(uniq, n_val, replace=False))
    m = np.array([x in val_g for x in g])
    return train_idx[~m], train_idx[m]


def fit_catboost(X, y, tr, va, te, threads):
    from catboost import CatBoostRegressor, Pool

    m = CatBoostRegressor(loss_function="RMSE", eval_metric="RMSE", iterations=300, learning_rate=0.05, depth=6,
                          random_seed=7, od_type="Iter", od_wait=30, verbose=False, allow_writing_files=False,
                          thread_count=threads)
    m.fit(Pool(X[tr], y[tr]), eval_set=Pool(X[va], y[va]), use_best_model=True)
    return m.predict(Pool(X[te]))


def fit_ridge(X, y, tr, groups, te):
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold

    mu, sd = X[tr].mean(0), X[tr].std(0)
    sd[sd == 0] = 1
    Z = (X - mu) / sd
    alphas = np.logspace(-1, 5, 13)
    g = groups[tr]
    nf = min(5, len(np.unique(g)))
    err = np.zeros(len(alphas))
    for a_tr, a_va in GroupKFold(nf).split(Z[tr], groups=g):
        for i, a in enumerate(alphas):
            p = Ridge(alpha=a).fit(Z[tr][a_tr], y[tr][a_tr]).predict(Z[tr][a_va])
            err[i] += ((p - y[tr][a_va]) ** 2).sum()
    return Ridge(alpha=alphas[err.argmin()]).fit(Z[tr], y[tr]).predict(Z[te])


def r2(o, p):
    ok = np.isfinite(o) & np.isfinite(p)
    o, p = o[ok], p[ok]
    return 1 - ((o - p) ** 2).sum() / ((o - o.mean()) ** 2).sum()


def _task(job):
    (assay, rows_name, set_name, probe, scheme, rep, k, t_i, X, y, fold, groups, threads) = job
    fin = np.isfinite(y)
    te = np.where((fold == k) & fin)[0]
    tr_all = np.where((fold != k) & (fold >= 0) & fin)[0]
    if len(te) == 0 or len(tr_all) < 20:
        return None
    if probe == "catboost":
        tr, va = inner_val(tr_all, groups, 0.15 / 0.85, 100 * rep + k)
        p = fit_catboost(X, y, tr, va, te, threads)
    else:
        p = fit_ridge(X, y, tr_all, groups, te)
    return assay, rows_name, set_name, probe, scheme, rep, k, t_i, te, p


def run(args) -> None:
    from joblib import Parallel, delayed

    inp = dict(np.load(args.inputs, allow_pickle=False))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    emb, other = {}, {}   # other[(w, pace)]: sets named "<run>/e1:<pace>" (e.g. :nophys) from embeddings_<w>_<pace>.npz
    paces = sorted({x.split(":", 1)[1] for x in args.sets if ":" in x})
    for w in args.windows:
        f = Path(args.emb_dir) / f"embeddings_{w}_visible.npz"
        emb[w] = dict(np.load(f, allow_pickle=False))
        print(f"{f}: {len(emb[w]['key'])} samples; sets {[k for k in emb[w] if '__' in k]}", flush=True)
        for pc in paces:
            fp = Path(args.emb_dir) / f"embeddings_{w}_{pc}.npz"
            other[(w, pc)] = dict(np.load(fp, allow_pickle=False))
            print(f"{fp}: {len(other[(w, pc)]['key'])} samples", flush=True)
    jobs, frames = [], {}
    for assay in ("16s", "18s"):
        key, Y, year = inp[f"{assay}/key"], inp[f"{assay}/Y"], inp[f"{assay}/year"]
        targets = inp[f"{assay}/targets"]
        sets = {"granite": inp[f"{assay}/granite"].astype("f8")}
        temp = inp.get(f"{assay}/temp")
        if "temperature" in args.extras and temp is None:
            raise SystemExit("--extras temperature needs an inputs file made after 2026-12-14 (has <assay>/temp)")
        for w, e in emb.items():
            pos = {k: i for i, k in enumerate(e["key"])}
            ix = np.array([pos.get(k, -1) for k in key])
            for s in ["raw"] + args.sets:
                if ":" in s:
                    eo = other[(w, s.split(":", 1)[1])]
                    po = {k: i for i, k in enumerate(eo["key"])}
                    jx = np.array([po.get(k, -1) for k in key])
                    v = eo[s.split(":", 1)[0].replace("/", "__")]
                else:
                    jx = ix
                    v = np.arcsinh(e["raw"] / 5e-4) if s == "raw" else e[s.replace("/", "__")]
                X = np.full((len(key), v.shape[1]), np.nan)
                X[jx >= 0] = v[jx[jx >= 0]]
                sets[f"{s}@{w}"] = X
        ours = [f"{s}@{w}" for w in emb for s in args.sets]
        if "concat" in args.extras:                       # does Granite add anything to our E1?
            for o in ours:
                sets[f"granite+{o}"] = np.hstack([sets["granite"], sets[o]])
        if "temperature" in args.extras:
            # in-situ CTD T as a cubic in standardised T (z, z^2, z^3). Not the 8-knot spline of the Bio-GO-SHIP
            # benchmark: with uniform knots a basis column is ~0 except on a few cold samples, standardising
            # it inside ridge blows those up (T-alone event-date R^2 -1.8 / -4.8 in the local test; cubic 0.13 / 0.10)
            z = (temp - np.nanmean(temp)) / np.nanstd(temp)
            T = np.column_stack([z, z ** 2, z ** 3])
            sets["T"] = T
            for o in ["granite"] + ours:
                sets[f"{o}+T"] = np.hstack([sets[o], T])
        raw = [k for k in sets if k.startswith("raw@")]
        common = np.ones(len(key), bool)
        for name, X in sets.items():
            common &= np.isfinite(X).any(1) if name in raw else np.isfinite(X).all(1)
        for name in raw:                                  # a band missing for a sample: fill with the column mean
            X = sets[name]
            sets[name] = np.where(np.isfinite(X), X, np.nanmean(X[common], 0))
        print(f"{assay}: {len(key)} project rows, {int((key != '').sum())} in our evaluation set, "
              f"{int(common.sum())} with every feature set (paired rows)", flush=True)
        frames[assay] = dict(group_id=inp[f"{assay}/group_id"], Y=Y, targets=targets, common=common)
        schemes = {}
        for sc in SCHEMES:
            for rep in range(args.repeats):
                schemes[(sc, rep)] = (inp[f"{assay}/fold/{sc}/{rep}"], inp[f"{assay}/group/{sc}/{rep}"])
        g_date = inp[f"{assay}/group/event_date/0"]
        schemes[("year2024", 0)] = (np.where(year >= 2024, 0, 1), g_date)   # fold 0 = test 2024
        for rows_name, mask in (("paired", common), ("granite_allrows", np.ones(len(key), bool))):
            for set_name, X in sets.items():
                if rows_name == "granite_allrows" and set_name != "granite":
                    continue
                for probe in args.probes:
                    for (sc, rep), (fold, groups) in schemes.items():
                        f = np.where(mask, fold, -1)
                        ks = [0] if sc == "year2024" else range(5)
                        for k in ks:
                            for t_i in range(Y.shape[1]):
                                jobs.append((assay, rows_name, set_name, probe, sc, rep, k, t_i,
                                             X, np.where(mask, Y[:, t_i], np.nan), f, groups, 1))
    print(f"{len(jobs)} fits on {args.workers} workers", flush=True)
    t0 = time.time()
    res = Parallel(n_jobs=args.workers, verbose=5, batch_size=8)(delayed(_task)(j) for j in jobs)
    print(f"fits done in {time.time() - t0:.0f} s", flush=True)
    recs = []
    for r in res:
        if r is None:
            continue
        assay, rows_name, set_name, probe, sc, rep, k, t_i, te, p = r
        fr = frames[assay]
        recs.append(pd.DataFrame(dict(assay=assay, rows=rows_name, set=set_name, probe=probe, scheme=sc, repeat=rep,
                                      fold=k, target=fr["targets"][t_i], group_id=fr["group_id"][te],
                                      observed=fr["Y"][te, t_i], oof_pred=p)))
    oof = pd.concat(recs, ignore_index=True)
    oof.to_csv(out / "oof.csv.gz", index=False)
    summarise(oof, out, args.n_boot, inp, args.pairs)


def summarise(oof: pd.DataFrame, out: Path, n_boot: int, inp: dict, pairs=()) -> None:
    keys = ["assay", "rows", "set", "probe", "scheme", "repeat", "target"]
    pooled = oof.groupby(keys).apply(lambda d: r2(d["observed"].to_numpy(), d["oof_pred"].to_numpy())).rename("r2")
    pooled = pooled.reset_index()
    summ = pooled.groupby(["assay", "rows", "set", "probe", "scheme", "target"]).r2.mean().reset_index()
    summ.to_csv(out / "summary.csv", index=False)
    mean = summ.groupby(["assay", "rows", "set", "probe", "scheme"]).r2.mean().unstack("scheme")
    pd.set_option("display.width", 200)
    print("\nMean over components of the pooled out-of-fold R^2 (mean of repeats):")
    print(mean.round(3).to_string())
    print("\nMedian over components (robust to a component nearly absent in the test year, e.g. 18S NMF5 in 2024):")
    print(summ.groupby(["assay", "rows", "set", "probe", "scheme"]).r2.median().unstack("scheme").round(3).to_string())
    # paired comparisons: set - granite, cluster bootstrap over the scheme's groups
    rng = np.random.default_rng(0)
    rows = []
    p = oof[oof["rows"] == "paired"]
    for (assay, probe, sc), d in p.groupby(["assay", "probe", "scheme"]):
        gcol = inp[f"{assay}/group/{'event_date' if sc == 'year2024' else sc}/0"]
        gmap = dict(zip(inp[f"{assay}/group_id"], gcol))
        piv = d.pivot_table(index=["repeat", "target", "group_id"], columns="set", values="oof_pred")
        obs = d.drop_duplicates(["repeat", "target", "group_id"]).set_index(["repeat", "target", "group_id"])["observed"]
        piv = piv.join(obs).reset_index()
        piv["g"] = piv["group_id"].map(gmap)
        groups = piv["g"].unique()
        gi = {g: i for i, g in enumerate(groups)}
        piv["gi"] = piv["g"].map(gi)
        sets = [c for c in d["set"].unique()]

        # weights: row 0 = the data as is, rows 1.. = bootstrap draws (group multiplicities)
        W = np.vstack([np.ones(len(groups))] +
                      [np.bincount(rng.integers(0, len(groups), len(groups)), minlength=len(groups))
                       for _ in range(n_boot)]).astype(float)
        parts = [(q["gi"].to_numpy(), q["observed"].to_numpy(), q) for _, q in piv.groupby(["repeat", "target"])]
        score = {}
        for st in sets:
            vals = []
            for g_ix, o, q in parts:
                ww = W[:, g_ix]
                pr = q[st].to_numpy()
                m = (ww * o).sum(1, keepdims=True) / ww.sum(1, keepdims=True)
                vals.append(1 - (ww * (o - pr) ** 2).sum(1) / (ww * (o - m) ** 2).sum(1))
            score[st] = np.mean(vals, axis=0)  # mean over repeats and components (equal per component)
        base = {st: v[0] for st, v in score.items()}
        for st, ref in reference_pairs(sets, pairs):
            diff = score[st][1:] - score[ref][1:]
            rows.append(dict(assay=assay, probe=probe, scheme=sc, set=st, ref=ref, r2=base[st], granite=base[ref],
                             minus_granite=base[st] - base[ref], ci_lo=np.percentile(diff, 2.5),
                             ci_hi=np.percentile(diff, 97.5), p_better=(diff > 0).mean(), groups=len(groups)))
    cmp_ = pd.DataFrame(rows)
    cmp_.to_csv(out / "compare.csv", index=False)
    print(f"\nPaired rows, set - reference (95 % cluster bootstrap over the scheme's groups, {n_boot} draws; "
          "the column 'granite' in compare.csv holds the reference's R^2):")
    for (assay, probe), d in cmp_.groupby(["assay", "probe"]):
        print(f"\n{assay} {probe}")
        print(d.assign(v=d.apply(lambda r: f"{r.r2:.3f} vs {r.granite:.3f}: {r.minus_granite:+.3f} "
                                           f"[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]", axis=1))
              .pivot(index=["set", "ref"], columns="scheme", values="v").to_string())


def reference_pairs(sets, extra=()):
    """(set, reference) comparisons: every set vs Granite; X+T also vs Granite+T and vs X (gain from T);
    Granite+X vs X (does Granite add to our E1); plus `extra` ("a~b": a vs b, e.g. J5T vs J5), and with
    temperature on, a+T vs b+T."""
    out = [(st, "granite") for st in sets if st != "granite"]
    for x in extra:
        a, b = x.split("~", 1)
        out += [(a, b), (f"{a}+T", f"{b}+T")]
    for st in sets:
        if st.endswith("+T") and st != "granite+T":
            base = st[:-2]
            if "granite+T" in sets:
                out.append((st, "granite+T"))
            if base in sets:
                out.append((st, base))
        if st == "granite+T":
            out.append((st, "T"))
        if st.startswith("granite+") and not st.endswith("+T") and st[8:] in sets:
            out.append((st, st[8:]))
    return [(a, b) for a, b in out if a in sets and b in sets]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--root", required=True, help="folder holding multimodal_granite and eval_targets")
    a.add_argument("--out", required=True)
    b = sub.add_parser("run")
    b.add_argument("--inputs", required=True)
    b.add_argument("--emb-dir", required=True)
    b.add_argument("--sets", nargs="+", default=["v3_A_s1/e1", "j5_A_s1/e1"],
                   help="embedding sets; '<run>/e1:<pace>' reads embeddings_<window>_<pace>.npz (e.g. j5t_A_s1/e1:nophys)")
    b.add_argument("--windows", nargs="+", default=["causal", "retro"])
    b.add_argument("--probes", nargs="+", default=["catboost", "ridge"], choices=["catboost", "ridge"])
    b.add_argument("--extras", nargs="*", default=[], choices=["temperature", "concat"],
                   help="temperature: T alone and every set + in-situ CTD T (cubic; rows need T, 1,089 16S / 1,070 18S of the "
                        "project rows have it); concat: Granite + each of our sets")
    b.add_argument("--pairs", nargs="*", default=[],
                   help="extra paired comparisons 'a~b' of set names as in summary.csv, e.g. "
                        "j5t_A_s1/e1@causal~j5_A_s1/e1@causal")
    b.add_argument("--repeats", type=int, default=3)
    b.add_argument("--n-boot", type=int, default=2000)
    b.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    b.add_argument("--out", required=True)
    s = sub.add_parser("summarise", help="redo the tables from an existing oof.csv.gz")
    s.add_argument("--inputs", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        prepare(args)
    elif args.cmd == "run":
        run(args)
    else:
        summarise(pd.read_csv(Path(args.out) / "oof.csv.gz"), Path(args.out), args.n_boot,
                  dict(np.load(args.inputs, allow_pickle=False)), getattr(args, "pairs", []))


if __name__ == "__main__":
    main()
