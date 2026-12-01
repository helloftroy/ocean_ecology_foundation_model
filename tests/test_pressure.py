"""Pressure tests: where-and-when baselines and the repeated-station leakage step (robust --robust spatial)."""

import contextlib
import importlib.util
import io
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import pandas as pd
except ImportError:
    pd = None

ROOT = Path(__file__).resolve().parents[1]


def _world(rng, n_st=30, years=range(2019, 2024), per_year=2):
    """Fixed stations visited per_year times a year. Target = station identity (a 'site' signal) +
    ocean state; the embedding 'good' sees ocean state only, 'siteid' encodes the station."""
    st_lat = 24.5 + 3 * rng.random(n_st)
    st_lon = -84 + 3.5 * rng.random(n_st)
    site_eff = rng.normal(0, 1, n_st)
    rows, state = [], []
    for y in years:
        for v in range(per_year):
            for s in range(n_st):
                t = pd.Timestamp(f"{y}-0{3 + 4 * v}-10T15:00Z") + pd.Timedelta(hours=s)
                rows.append({"sample_id": f"WS{y % 100:02d}{v:03d}_{s}", "dataset": "edna_16S",
                             "lat": round(st_lat[s], 4), "lon": round(st_lon[s], 4),
                             "time_utc": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                             "label_split": "test" if y == max(years) else "train",
                             "seq_element_frac": 0.0, "seq_log10_input_reads": 5 + rng.normal(0, 0.1), "s": s})
                state.append(rng.normal(size=3))
    df = pd.DataFrame(rows)
    z = np.array(state)
    df["nmf_k5_1"] = site_eff[df["s"]] * 2 + rng.normal(0, 0.3, len(df))          # pure site signal
    df["nmf_k5_2"] = site_eff[df["s"]] * 2 + rng.normal(0, 0.3, len(df))
    df["pc_1"] = z[:, 0] + rng.normal(0, 0.3, len(df))                          # pure ocean state
    df["pc_2"] = z[:, 1] + rng.normal(0, 0.3, len(df))
    df = df.drop(columns="s")
    key = (df["lat"].round(5).astype(str) + "|" + df["lon"].round(5).astype(str) + "|" + df["time_utc"]).to_numpy().astype(str)
    S = np.eye(n_st)[[int(i.split("_")[1]) for i in df["sample_id"]]]
    emb = {"key": key, "raw": rng.normal(size=(len(df), 3)), "n_pace": np.zeros(len(df)),
           "good__e1": np.c_[z, rng.normal(size=(len(df), 3))], "siteid__e1": np.c_[S, rng.normal(size=(len(df), 2))]}
    return df, emb


@unittest.skipIf(pd is None, "pandas not installed")
class TestPressure(unittest.TestCase):
    def test_spatial_folds(self):
        from oefm.model.evaluate import station_of
        from oefm.model.robust import spatial_folds

        rng = np.random.default_rng(0)
        lat, lon = 24 + 4 * rng.random(60), -84 + 4 * rng.random(60)
        lat, lon = np.repeat(lat, 7), np.repeat(lon, 7)
        for mode, res in (("siteout", 0.05), ("blockout", 0.5)):
            f = spatial_folds(lat, lon, mode)
            u = station_of(lat, lon, res)
            self.assertTrue(all(len(set(f[u == x])) == 1 for x in set(u)), mode)
            self.assertEqual(len(set(f)), 5)
        f = spatial_folds(lat, lon, "randfold")
        self.assertTrue(np.bincount(f).max() - np.bincount(f).min() <= 1)

    def test_baselines_and_leakage(self):
        from oefm.config import load_config
        from oefm.model import evaluate as ev
        from oefm.model import robust

        spec = importlib.util.spec_from_file_location("pressure_tests", ROOT / "scripts" / "pressure_tests.py")
        pt = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pt)
        old = os.environ.get("OEFM_DATA_ROOT")
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            try:
                os.environ["OEFM_DATA_ROOT"] = str(d)
                cfg = load_config()
                df, emb = _world(np.random.default_rng(1))
                md = ev.eval_dir(cfg) / "matched"
                md.mkdir(parents=True)
                df.to_csv(md / "edna_16S.csv.gz", index=False)
                (d / "emb").mkdir()
                np.savez(d / "emb" / "embeddings_causal_visible.npz", **emb)
                ev.EMB_DIR, ev.EXTRA_FEATURES[:] = d / "emb", []
                od = d / "out"
                od.mkdir()
                robust.robustness(cfg, od, ["causal"], steps=("rotate", "spatial"), log=lambda *a: None)
                sp = pd.read_csv(od / "robust_spatial.csv", dtype={"test_period": str})
                self.assertEqual(set(sp["split"]), {"randfold", "siteout", "blockout"})
                seen = sp.drop_duplicates(["split", "test_period"]).groupby("split")["test_station_in_training"].mean()
                self.assertEqual(seen["siteout"], 0.0)
                self.assertEqual(seen["blockout"], 0.0)
                self.assertGreater(seen["randfold"], 0.9)
                v = sp.pivot_table(index=["features", "family"], columns="split", values="r2_median", aggfunc="mean")
                # site memorisation: high with sites shared, gone when sites are held out
                self.assertGreater(v.loc[("site_season", "nmf_k5"), "randfold"], 0.7)
                self.assertLess(v.loc[("site_season", "nmf_k5"), "siteout"], 0.2)
                self.assertGreater(v.loc[("siteid/e1", "nmf_k5"), "randfold"], 0.7)
                self.assertLess(v.loc[("siteid/e1", "nmf_k5"), "siteout"], 0.2)
                # ocean state: no site effect
                g = v.loc[("good/e1", "pc")]
                self.assertGreater(g["siteout"], 0.5)
                self.assertLess(abs(g["randfold"] - g["siteout"]), 0.1)
                r = pd.read_csv(od / "robust_rotate.csv")
                self.assertTrue({"meta", "meta_rff", "site_season"} <= set(r["features"]))
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    pt.main([str(od), "--n-boot", "200"])
                out = buf.getvalue()
                self.assertIn("best where-and-when baseline", out)
                self.assertIn("drop to siteout", out)
            finally:
                ev.EMB_DIR = None
                if old is None:
                    os.environ.pop("OEFM_DATA_ROOT", None)
                else:
                    os.environ["OEFM_DATA_ROOT"] = old


if __name__ == "__main__":
    unittest.main()
