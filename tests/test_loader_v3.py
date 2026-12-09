"""The v3 loader: catalog_v1 stores (written by the real tiler from synthetic L2 granules) read into the
v2 sample format with v2's training-mask reflectance; OLCI 1.2 km built from 300 m; point lookup; the
tile-store switch for statistics and runs."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

try:
    import netCDF4  # noqa: F401
    import pandas as pd
    import zarr  # noqa: F401

    from oefm import catalog as C
    from oefm import tiling3
    from oefm.config import load_config
    from test_tiling3 import make_l2
except ImportError:  # pragma: no cover
    pd = None


@unittest.skipIf(pd is None, "netCDF4 / zarr / pandas not installed")
class TestLoaderV3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = Path(cls.tmp.name)
        cls.env = mock.patch.dict(os.environ, {"OEFM_DATA_ROOT": str(cls.d / "data")})
        cls.env.start()
        os.environ.pop("OEFM_TILE_STORE", None)
        cls.cfg = load_config()
        cls.root = cls.d / "v3"
        cls.cfg.raw["processing"]["v3_root"] = str(cls.root)
        cls.cfg.raw["training"]["tile_store"] = "v3"
        rows = []
        for k, (kind, product, t) in enumerate((("modis", "modisa_oc", "2024-06-10T17:00:00Z"),
                                                 ("modis", "olcia_efr_oc", "2024-06-11T16:00:00Z"))):
            src = cls.d / f"g{k}.nc"
            make_l2(src, kind)
            row = {"granule_key": f"g{k}", "product": product, "filename": src.name, "time_start": t, "sha256": "x"}
            res = tiling3.tile_granule((str(cls.cfg.path), row, str(src), str(cls.root), {"git": "test"}))
            assert res["error"] is None, res["error"]
            for z in res["zones"]:
                for tt in z["tiles"]:
                    rows.append({**tt, "output_path": str(Path(z["dest"]).relative_to(cls.root))})
        idx = pd.DataFrame(rows)
        (cls.root / "index").mkdir(parents=True, exist_ok=True)
        idx.to_parquet(cls.root / "index" / f"tile_observations_{cls.cfg.raw['phase']}.parquet", index=False)
        cls.idx = idx

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()
        os.environ.pop("OEFM_TILE_STORE", None)
        cls.tmp.cleanup()

    def seq(self, **kw):
        from oefm.loader import TileSequences

        kw = {"split": "all", "mode": "retro", "length": 16, "physics": False, "tiles": "all", **kw}
        return TileSequences(self.cfg, **kw)

    def test_modis_matches_training_mask_mean(self):
        s = self.seq(sensors=["modisa_oc"])
        self.assertGreater(len(s.obs), 0)
        self.assertTrue((s.obs["valid_fraction"] <= s.obs["any_valid_fraction"] + 1e-9).all())
        hz_seen = 0
        for i in range(len(s.obs)):
            o = s._read_obs(i, float(s.obs["t"].iloc[i]))
            self.assertEqual(o["reflectance"].shape[1:], (32, 32))
            v = o["valid"]
            self.assertTrue(np.isfinite(o["reflectance"][:, v]).all())
            self.assertFalse(np.isfinite(o["reflectance"][:, ~v]).any())
            zk, ix, iy = C.parse_tile_id(s.obs["tile_id"].iloc[i])
            lon, lat = C.tile_lonlat(C.zone_map()[zk], ix, iy)
            field = 0.004 + 1e-3 * (lat - 30.0)
            # HISATZEN pixels (+0.002) are outside MODIS's training mask: the clean mean has no offset
            err = np.abs(o["reflectance"][0][v] - field[v])
            self.assertLess(float(np.median(err)), 2e-4)
            self.assertLess(float(err.max()), 8e-4)
            g = s.stores.get(s.obs["output_path"].iloc[i])
            hz = tiling3.flag_share_of(g, "HISATZEN")[int(s.obs["row"].iloc[i])] > 0
            hz_seen += int((hz & v).sum())
            q = o["flags"]
            self.assertEqual(q.dtype, np.uint32)
            self.assertTrue(np.isfinite(o["senz"][v]).all())
        self.assertGreater(hz_seen, 0)

    def test_olci_300m_and_1200m(self):
        s = self.seq(sensors=["olcia_efr_oc"], include_300m=True)
        self.assertGreater(len(s.obs), 0)
        i = int(np.argmax(s.obs["valid_fraction"].to_numpy()))
        o = s._read_obs(i, float(s.obs["t"].iloc[i]))
        self.assertEqual(o["reflectance_300m"].shape[1:], (128, 128))
        self.assertEqual(o["reflectance"].shape[1:], (32, 32))
        self.assertEqual(o["flags"].shape, (32, 32))
        # a 1.2 km cell is valid iff one of its 300 m sub-cells is, and its value lies within theirs
        sub = o["valid_300m"].reshape(32, 4, 32, 4).any(axis=(1, 3))
        np.testing.assert_array_equal(o["valid"], sub)
        r3 = o["reflectance_300m"][0].reshape(32, 4, 32, 4).transpose(0, 2, 1, 3).reshape(32, 32, 16)
        with np.errstate(invalid="ignore"):
            lo, hi = np.nanmin(r3, axis=2), np.nanmax(r3, axis=2)
        v = o["valid"]
        self.assertTrue(((o["reflectance"][0][v] >= lo[v] - 1e-7) & (o["reflectance"][0][v] <= hi[v] + 1e-7)).all())
        # flags at 1.2 km = OR of the sub-cells
        g = s.stores.get(s.obs["output_path"].iloc[i])
        f3 = np.asarray(g["flags_or"][int(s.obs["row"].iloc[i])])
        self.assertEqual(int(o["flags"].sum() > 0), int(f3.sum() > 0))
        s2 = self.seq(sensors=["olcia_efr_oc"], include_300m=False)
        o2 = s2._read_obs(i, float(s2.obs["t"].iloc[i]))
        self.assertNotIn("reflectance_300m", o2)

    def test_point_sequence_and_regions(self):
        s = self.seq(mode="retro")
        tid = s.obs["tile_id"].iloc[0]
        zk, ix, iy = C.parse_tile_id(tid)
        lon, lat = C.tile_lonlat(C.zone_map()[zk], ix, iy)
        pt = C.point_tile(float(lat[10, 12]), float(lon[10, 12]))
        if pt[0] == tid:   # the point's own zone owns this tile (always, unless a border tile)
            q = s.sequence_for_point(float(lat[10, 12]), float(lon[10, 12]), "2024-06-10T18:00:00Z")
            self.assertEqual(q["tile_id"], tid)
            self.assertEqual(q["cell"], (10, 12))
            self.assertGreater(len(q["obs"]), 0)
            self.assertIsNone(q["physics"])
            self.assertTrue(np.isnan(q["static"]["depth_m"]).all())
        # default tile set = config regions: these granules (29.4-30.6 N, 88-86.6 W) lie outside them
        from oefm.loader import TileSequences, v3_region_tiles

        reg = v3_region_tiles(self.cfg)
        self.assertGreater(len(reg), 100)
        self.assertEqual(len(reg), len(set(reg)))
        s3 = TileSequences(self.cfg, split="all", mode="retro", physics=False)
        self.assertTrue(set(s3.obs["tile_id"]) <= set(reg))
        # every region tile is owned by the zone of its centre
        for t in reg[:50]:
            zk, ix, iy = C.parse_tile_id(t)
            clon, clat = C.tile_lonlat(C.zone_map()[zk], ix, iy, n=1)
            self.assertEqual(C.zone_of(clat.ravel(), clon.ravel())[0], zk)

    def test_pointset_reads_only_point_tiles(self):
        """Evaluation points on v3: only the region tiles holding a point are read, same sequences as all."""
        import pandas as pd
        from unittest import mock as m

        from oefm.loader import TileSequences
        from oefm.model import evaluate as E

        tiles = sorted(self.idx["tile_id"].unique())
        extra = ["Z+15_05:X+007Y+005"]                     # a region tile without a point
        tid = self.seq(mode="retro").obs["tile_id"].iloc[0]   # a tile with usable observations
        zk, ix, iy = C.parse_tile_id(tid)
        lon, lat = C.tile_lonlat(C.zone_map()[zk], ix, iy)
        pts = pd.DataFrame({"lat": [float(lat[10, 12])], "lon": [float(lon[10, 12])],
                            "time_utc": ["2024-06-10T18:00:00Z"]})
        if C.point_tile(float(pts.lat[0]), float(pts.lon[0]))[0] != tid:
            self.skipTest("border tile")
        with m.patch.object(E, "v3_region_tiles", return_value=tiles + extra), \
             m.patch("oefm.loader.v3_region_tiles", return_value=tiles + extra), \
             m.patch.object(E, "_obs_maker", return_value=None):
            ps = E.PointSet(self.cfg, pts, "retro", "visible", 16, None)
            self.assertEqual(sorted(ps.seq._by_tile), [tid])   # obs here = PACE anchors only
            full = TileSequences(self.cfg, split="all", mode="retro", length=16, anchors="pace", sensors=None,
                                 pace="visible", selection="recent", include_300m=True, physics=False,
                                 window_days=E.WINDOWS["retro"]["days"])
            a = ps.seq.sequence_for_point(float(pts.lat[0]), float(pts.lon[0]), "2024-06-10T18:00:00Z")
            b = full.sequence_for_point(float(pts.lat[0]), float(pts.lon[0]), "2024-06-10T18:00:00Z")
            self.assertEqual(len(a["obs"]), len(b["obs"]))
            self.assertGreater(len(a["obs"]), 0)
            self.assertEqual([o["granule_key"] for o in a["obs"]], [o["granule_key"] for o in b["obs"]])

    def test_stale_rows_pruned_and_guarded(self):
        db = tiling3.v3_db(self.cfg)
        with db:
            db.execute("DELETE FROM v3_tiles")
            db.execute("DELETE FROM v3_overpasses")
            for tid, stored in (("A:X+000Y+000", 1), ("A:X+001Y+000", 0), ("A:X+002Y+000", 1)):
                db.execute("INSERT INTO v3_tiles (tile_id, granule_key, row) VALUES (?, 'g', 0)", (tid,))
                if tid != "A:X+002Y+000":
                    db.execute("INSERT INTO v3_overpasses (tile_id, granule_key, stored) VALUES (?, 'g', ?)", (tid, stored))
        self.assertEqual(tiling3.prune_stale(self.cfg, log=lambda *a: None), 2)
        self.assertEqual([r[0] for r in db.execute("SELECT tile_id FROM v3_tiles")], ["A:X+000Y+000"])
        db.close()
        # the loader refuses an index row that points at another tile
        bad = self.idx[self.idx["product"] == "modisa_oc"].copy()
        bad["row"] = (bad["row"] + 1) % bad.groupby("output_path")["row"].transform("max").add(2)
        s = self.seq(sensors=["modisa_oc"], index=bad.reset_index(drop=True))
        with self.assertRaises(RuntimeError):
            for i in range(len(s.obs)):
                s._read_obs(i, float(s.obs["t"].iloc[i]))

    def test_domain_column(self):
        """Regions with a `domain` (J5) give every observation its domain; without, no column."""
        self.assertNotIn("domain", self.seq().obs.columns)
        regs = self.cfg.raw["regions"]
        try:
            for k in regs:
                regs[k]["domain"] = "florida"
            from oefm.loader import tile_domains

            s = self.seq()
            self.assertGreater(len(s.obs), 0)
            want = s.obs["tile_id"].map(tile_domains(self.cfg)).fillna("")
            self.assertTrue((s.obs["domain"] == want).all())
            self.assertTrue(set(s.obs["domain"]) <= {"florida", ""})
            self.assertEqual(sum(s.summary()["anchors_by_domain"].values()), len(s))
        finally:
            for k in regs:
                regs[k].pop("domain", None)

    def test_store_switch(self):
        from oefm.loader import set_tile_store, tile_store
        from oefm.normstats import stats_dir

        cfg = load_config()
        cfg.raw["processing"]["v3_root"] = str(self.root)
        os.environ.pop("OEFM_TILE_STORE", None)
        self.assertEqual(tile_store(cfg), "v2")
        v2 = stats_dir(cfg)
        set_tile_store(cfg, "v3")
        self.assertEqual(tile_store(cfg), "v3")
        self.assertEqual(stats_dir(cfg), self.root / "train_stats" / cfg.raw["phase"])
        self.assertNotEqual(stats_dir(cfg), v2)
        with self.assertRaises(ValueError):
            set_tile_store(cfg, "v9")
        os.environ.pop("OEFM_TILE_STORE", None)


class TestStatsDirPerStore(unittest.TestCase):
    def test_mapping_per_tile_store(self):
        import os
        from types import SimpleNamespace

        from oefm import normstats
        from oefm.config import REPO_ROOT

        cfg = SimpleNamespace(raw={"processing": {"stats_dir": {"v2": "a/v2", "v3": "b/v3"}}})
        old = os.environ.get("OEFM_TILE_STORE")
        try:
            for store, want in (("v2", "a/v2"), ("v3", "b/v3")):
                os.environ["OEFM_TILE_STORE"] = store
                self.assertEqual(normstats.stats_dir(cfg), REPO_ROOT / want)
            cfg.raw["processing"]["stats_dir"] = "c/any"
            self.assertEqual(normstats.stats_dir(cfg), REPO_ROOT / "c/any")
        finally:
            if old is None:
                os.environ.pop("OEFM_TILE_STORE", None)
            else:
                os.environ["OEFM_TILE_STORE"] = old


if __name__ == "__main__":
    unittest.main()
