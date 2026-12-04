"""Stage 2 data on the v3 tiles: physics cube and PISCES target workers on catalog_v1 region tiles
(synthetic fields with a known gradient), coarse 4 x 4 target cells, physics normalisation."""

import os
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import numpy as np

try:
    import xarray as xr

    from oefm.config import load_config
except ImportError:  # pragma: no cover
    xr = None


@unittest.skipIf(xr is None, "xarray not installed")
class TestStage2Data(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = Path(cls.tmp.name)
        cls.env = mock.patch.dict(os.environ, {"OEFM_TILE_STORE": "v3", "OEFM_DATA_ROOT": str(cls.d / "data")})
        cls.env.start()
        cls.cfg = load_config()
        cls.cfg.raw["processing"]["v3_root"] = str(cls.d / "v3")
        from oefm.loader import v3_region_tiles

        tiles = v3_region_tiles(cls.cfg)
        cls.ids = [tiles[0], tiles[len(tiles) // 2], tiles[-1]]
        lat = np.arange(22.0, 31.0, 0.05)
        lon = np.arange(-94.0, -77.0, 0.05)
        LA = lat[:, None] * np.ones((1, lon.size))
        LO = np.ones((lat.size, 1)) * lon[None, :]
        t = np.array(["2024-06-01", "2024-06-02"], dtype="datetime64[ns]")
        cls.phys = cls.d / "mur.nc"
        xr.Dataset({"analysed_sst": (("time", "lat", "lon"), np.stack([LA, LA + 1.0]))},
                   coords={"time": t, "lat": lat, "lon": lon}).to_netcdf(cls.phys)
        cls.pis = cls.d / "pisces.nc"
        xr.Dataset({"po4": (("time", "depth", "latitude", "longitude"), np.stack([LA, LA])[:, None]),
                    "no3": (("time", "depth", "latitude", "longitude"), np.stack([LO, LO])[:, None]),
                    "si": (("time", "depth", "latitude", "longitude"), np.ones((2, 1) + LA.shape))},
                   coords={"time": t, "depth": [0.5], "latitude": lat, "longitude": lon}).to_netcdf(cls.pis)

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()
        cls.tmp.cleanup()

    def test_paths_follow_store(self):
        from oefm.physics import physics_path
        from oefm.targets import targets_path

        self.assertIn(str(self.d / "v3"), str(physics_path(self.cfg)))
        self.assertIn("/physics/" + self.cfg.raw["phase"] + "/", str(physics_path(self.cfg)))
        self.assertIn("/targets/" + self.cfg.raw["phase"] + "/", str(targets_path(self.cfg)))

    def test_physics_worker_on_v3_tiles(self):
        from oefm.physics import coarse_targets, frames_from_ids, physics_file

        res = physics_file((str(self.cfg.path), "mur_sst", str(self.phys), [(0, "sst", ["analysed_sst"], False)],
                            "2024-06-01", self.ids))
        self.assertEqual(res["status"], "done", res.get("error"))
        a = res["days"]["2024-06-01"][0]
        _, _, c_lon, c_lat = coarse_targets(self.cfg, frames_from_ids(self.ids))
        self.assertEqual(a.shape, c_lat.shape)
        np.testing.assert_allclose(a, c_lat, atol=0.02)                       # field = latitude
        np.testing.assert_allclose(res["days"]["2024-06-02"][0], c_lat + 1.0, atol=0.02)
        self.assertTrue((np.diff(c_lat, axis=1) > 0).all())                   # row 0 = south

    def test_pisces_coarse_cells(self):
        from oefm.physics import frames_from_ids
        from oefm.targets import _cell_points, pisces_file

        res = pisces_file((str(self.cfg.path), str(self.pis), self.ids))
        self.assertEqual(res["status"], "done", res.get("error"))
        v, cov, src, cv, cc = res["days"]["2024-06-01"]
        self.assertEqual(v.shape, (3, 3))
        self.assertEqual(cv.shape, (3, 3, 4, 4))
        self.assertTrue((cc == 1).all() and (cov == 1).all())
        lon, lat = _cell_points(self.cfg, frames_from_ids(self.ids))
        blk = lat.reshape(3, 4, 8, 4, 8).mean(axis=(2, 4))
        np.testing.assert_allclose(cv[:, 0], blk, atol=1e-3)                  # po4 = latitude, per 8 x 8 block
        np.testing.assert_allclose(cv[:, 0].mean(axis=(1, 2)), v[:, 0], atol=1e-3)
        self.assertTrue((np.diff(cv[:, 0], axis=1) > 0).all())                # coarse row 0 = south
        self.assertTrue((np.diff(cv[:, 1], axis=2) > 0).all())                # no3 = longitude, col 0 = west

    def test_norm_and_transforms(self):
        from oefm.physics import physics_norm, transform_values

        np.testing.assert_allclose(transform_values(np.array([0.0, np.e - 1]), "log1p"), [0, 1])
        self.assertTrue(np.isfinite(transform_values(np.array([0.0, 10.0]), "log")).all())
        from oefm.loader import v3_region_tiles

        ids = v3_region_tiles(self.cfg)

        class G:
            pass

        g = G()
        g.ids = ids
        nd = 400
        rng = np.random.default_rng(0)
        vals = rng.normal(5.0, 2.0, (nd, len(ids), 2, 4, 4)).astype("f4")
        vals[..., 1, :, :] = np.abs(vals[..., 1, :, :]) * 10
        n = physics_norm(self.cfg, g, vals, [{"name": "sst"}, {"name": "mld", "transform": "log"}], date(2019, 1, 1))
        self.assertAlmostEqual(n["sst"]["mean"], 5.0, delta=0.05)
        self.assertAlmostEqual(n["sst"]["std"], 2.0, delta=0.05)
        self.assertEqual(n["mld"]["transform"], "log")


class TestCmemsUnknownDataset(unittest.TestCase):
    def test_unknown_dataset_is_skipped(self):
        from oefm.sources import cmems

        def fake(d):
            if "bad" in d:
                raise RuntimeError("DatasetNotFound")
            return {"dataset_id": d}

        logs = []
        with mock.patch.object(cmems, "dataset_info", side_effect=fake):
            r = cmems._known_infos({"key": "x", "datasets": ["good1", "bad2", "good3"]}, logs.append)
        self.assertEqual([i["dataset_id"] for i in r], ["good1", "good3"])
        self.assertIn("bad2", logs[0])


if __name__ == "__main__":
    unittest.main()
