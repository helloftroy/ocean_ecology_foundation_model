"""Stage 2 evaluation: --with-paces (e.g. physics left out), --concat after extra features, PISCES
features at evaluation points, and the residual-phosphate summary."""

import contextlib
import importlib.util
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

try:
    import pandas as pd
except ImportError:
    pd = None

ROOT = Path(__file__).resolve().parents[1]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@unittest.skipIf(pd is None, "pandas not installed")
class TestStage2Eval(unittest.TestCase):
    def test_with_paces_concat_and_residual(self):
        from test_pressure import _world

        from oefm.config import load_config
        from oefm.model import evaluate as ev
        from oefm.model import robust

        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"OEFM_DATA_ROOT": str(Path(d) / "data")}):
            d = Path(d)
            try:
                cfg = load_config()
                rng = np.random.default_rng(4)
                df, emb = _world(rng)
                md = ev.eval_dir(cfg) / "matched"
                md.mkdir(parents=True)
                df.to_csv(md / "edna_16S.csv.gz", index=False)
                (d / "emb").mkdir()
                np.savez(d / "emb" / "embeddings_causal_visible.npz", **emb)
                nop = dict(emb)
                nop["good__e1"] = rng.normal(size=emb["good__e1"].shape)      # 'without physics': no signal
                np.savez(d / "emb" / "embeddings_causal_nophys.npz", **nop)
                state = emb["good__e1"][:, :1]                                 # the ocean state behind pc_1
                np.savez(d / "pis.npz", key=emb["key"], **{"pisces/po4": state})
                ev.EMB_DIR, ev.EXTRA_FEATURES[:] = d / "emb", [d / "pis.npz"]
                ev.CONCAT[:] = ["good/e1+pisces/po4", "siteid/e1+pisces/po4"]
                ev.WITH_PACES[:] = ["nophys"]
                od = d / "out"
                od.mkdir()
                robust.robustness(cfg, od, ["causal"], steps=("rotate",), log=lambda *a: None)
                r = pd.read_csv(od / "robust_rotate.csv", dtype={"test_period": str})
                feats = set(r["features"])
                self.assertTrue({"good/e1@nophys", "good/e1+pisces/po4", "siteid/e1+pisces/po4"} <= feats)
                v = r[r["family"] == "pc"].groupby("features")["r2_median"].mean()
                self.assertGreater(v["good/e1"], v["good/e1@nophys"] + 0.3)    # the setting matters
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    _script("residual_phosphate").main([str(od), "--runs", "good", "siteid", "--n-boot", "200"])
                out = buf.getvalue()
                self.assertIn("gain(siteid) - gain(good)", out)
                w = r.pivot_table(index=["family", "test_period"], columns="features", values="r2_median")
                g_good = (w["good/e1+pisces/po4"] - w["good/e1"]).loc["pc"].mean()
                g_site = (w["siteid/e1+pisces/po4"] - w["siteid/e1"]).loc["pc"].mean()
                self.assertGreater(g_site, g_good + 0.1)     # PO4 adds little where E1 already has it
            finally:
                ev.EMB_DIR, ev.EXTRA_FEATURES[:], ev.CONCAT[:], ev.WITH_PACES[:] = None, [], [], []

    def test_pisces_features_lookup(self):
        import zarr

        from oefm import catalog as C
        from oefm.config import load_config
        from oefm.loader import v3_region_tiles

        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"OEFM_TILE_STORE": "v3"}):
            cfg = load_config()
            cfg.raw["processing"]["v3_root"] = d
            from oefm.targets import targets_path

            tiles = v3_region_tiles(cfg)[:2]
            p = targets_path(cfg)
            p.parent.mkdir(parents=True)
            z = zarr.open_group(str(p), mode="w")
            vals = np.zeros((3, 2, 3, 4, 4), "f4")
            vals[1, 1, 0] = np.arange(16).reshape(4, 4)                          # day 1, tile 1, PO4
            cov = np.ones((3, 2, 4, 4), "f4")
            cov[1, 1, 3, 3] = 0.1
            z.create_dataset("normalized_coarse", data=vals)
            z.create_dataset("coverage_coarse", data=cov)
            z.attrs.update({"tile_ids": tiles, "day0": "2024-01-01", "coarse_cells": 4})
            zk, ix, iy = C.parse_tile_id(tiles[1])
            lon, lat = C.tile_lonlat(C.zone_map()[zk], ix, iy)
            pts = pd.DataFrame({"lat": [lat[20, 5], lat[31, 31], lat[20, 5]], "lon": [lon[20, 5], lon[31, 31], lon[20, 5]],
                                "time_utc": ["2024-01-02T12:00:00Z", "2024-01-02T12:00:00Z", "2025-06-01T00:00:00Z"]})
            f = _script("pisces_features").features(cfg, pts)
            if C.point_tile(float(lat[20, 5]), float(lon[20, 5]))[0] == tiles[1]:
                self.assertEqual(float(f["pisces/po4"][0, 0]), float(2 * 4 + 0))  # row 20 -> coarse 2, col 5 -> 0
            self.assertTrue(np.isnan(f["pisces/po4"][1, 0]))                       # coverage 0.1
            self.assertTrue(np.isnan(f["pisces/po4"][2, 0]))                       # outside the cube's days
            self.assertEqual(f["pisces/po4no3"].shape, (3, 2))

    def test_physics_features(self):
        import zarr

        from oefm import catalog as C
        from oefm.config import load_config
        from oefm.loader import v3_region_tiles

        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"OEFM_TILE_STORE": "v3"}):
            cfg = load_config()
            cfg.raw["processing"]["v3_root"] = d
            from oefm.physics import physics_path

            tiles = v3_region_tiles(cfg)[:2]
            p = physics_path(cfg)
            p.parent.mkdir(parents=True)
            z = zarr.open_group(str(p), mode="w")
            nd = 40
            vals = np.zeros((nd, 2, 2, 4, 4), "f4")
            vals[:, 1, 0] = np.arange(nd)[:, None, None]                   # sst rises 1 per day
            vals[:, 1, 1] = 10.0
            vals[25, 1, 1] = 100.0                                         # one deep mixed-layer day
            vals[38:, 1, 0] = np.nan                                       # last two days of sst missing
            z.create_dataset("values", data=vals)
            z.attrs.update({"tile_ids": tiles, "day0": "2024-01-01", "coarse_cells": 4,
                            "variables": [{"name": "sst"}, {"name": "mld"}],
                            "norm": {"sst": {"mean": 0.0, "std": 1.0}, "mld": {"transform": "log", "mean": 0.0, "std": 1.0}}})
            zk, ix, iy = C.parse_tile_id(tiles[1])
            lon, lat = C.tile_lonlat(C.zone_map()[zk], ix, iy)
            pts = pd.DataFrame({"lat": [lat[20, 5], 60.0], "lon": [lon[20, 5], 0.0],
                                "time_utc": ["2024-02-09T12:00:00Z", "2024-02-09T12:00:00Z"]})   # day 39
            f = _script("physics_features").features(cfg, pts)
            self.assertEqual(f["physics/all"].shape, (2, 5))
            self.assertTrue(np.isnan(f["physics/all"][1]).all())              # outside the cube
            if C.point_tile(float(lat[20, 5]), float(lon[20, 5]))[0] == tiles[1]:
                self.assertAlmostEqual(float(f["physics/now"][0, 0]), 37.0)    # latest available within 3 days
                self.assertAlmostEqual(float(f["physics/30d"][0, 0]), np.mean(np.arange(10, 38)), places=4)
                self.assertAlmostEqual(float(f["physics/all"][0, 4]), np.log(100.0), places=4)   # 30-day max MLD


if __name__ == "__main__":
    unittest.main()
