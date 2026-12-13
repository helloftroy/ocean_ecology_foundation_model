"""J5 (Florida + Bio-GO-SHIP training): domains per region, geographic blocks drawn per domain (Florida's
held-out blocks unchanged), sampling share per domain, and each run's own normalisation statistics."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]

try:
    import pandas as pd

    from oefm.config import load_config
except ImportError:  # pragma: no cover
    pd = None


def _j5_config(tmp: Path, share: float = 0.5):
    import importlib.util

    spec = importlib.util.spec_from_file_location("make_j5_config", REPO / "scripts" / "make_j5_config.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = REPO / "config" / f"_test_j5_{os.getpid()}.yaml"      # beside pilot.yaml, which it extends
    mod.main(["--share-biogoship", str(share), "--out", str(out)])
    try:
        return load_config(out)
    finally:
        out.unlink()


@unittest.skipIf(pd is None, "pandas not installed")
class TestDomains(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = mock.patch.dict(os.environ, {})
        cls.env.start()
        os.environ.pop("OEFM_TILE_STORE", None)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.j5 = _j5_config(Path(cls.tmp.name))
        cls.pilot = load_config(REPO / "config" / "pilot.yaml")
        cls.pilot.raw["training"]["tile_store"] = "v3"

    @classmethod
    def tearDownClass(cls):
        cls.env.stop()
        cls.tmp.cleanup()

    def test_config(self):
        regs = self.j5.regions
        self.assertEqual({r.domain for r in regs.values()}, {"florida", "biogoship"})
        self.assertEqual(self.j5.raw["training"]["v3_phases"], ["pilot_florida_gulf", "biogoship_global"])
        self.assertEqual(self.j5.raw["training"]["domain_share"], {"florida": 0.5, "biogoship": 0.5})
        self.assertNotIn("stats_dir", self.j5.raw["processing"])     # its own statistics, not Florida's
        from oefm.normstats import stats_dir

        self.assertEqual(stats_dir(self.j5).name, "j5_florida_biogoship")
        self.assertIsNone(self.pilot.regions["swfl_shelf"].domain)

    def test_florida_geo_labels_unchanged(self):
        from oefm.loader import geographic_labels, label_grids, tile_domains, v3_region_tiles

        flo = set(v3_region_tiles(self.pilot))
        dom = tile_domains(self.j5)
        self.assertEqual({t for t, d in dom.items() if d == "florida"}, flo)
        self.assertEqual(set(dom), set(v3_region_tiles(self.j5)))
        old = geographic_labels(self.pilot, label_grids(self.pilot))
        new = geographic_labels(self.j5, label_grids(self.j5))
        self.assertEqual({t: new[t] for t in flo}, old)
        bgs = [t for t, d in dom.items() if d == "biogoship"]
        self.assertGreater(len(bgs), 1000)
        lab = pd.Series([new[t] for t in bgs]).value_counts(normalize=True)
        self.assertGreater(lab.get("geo_test", 0), 0.05)       # corridors get their own held-out blocks


class _Seq:
    def __init__(self, obs):
        self.obs, self.anchors = obs, obs.index.to_numpy()


@unittest.skipIf(pd is None, "pandas not installed")
class TestDomainShare(unittest.TestCase):
    def data(self, n_f=900, n_b=100, share=None):
        from oefm.model.data import TrainData

        rng = np.random.default_rng(0)
        t = pd.Timestamp("2023-01-01", tz="UTC").timestamp() + rng.uniform(0, 3 * 365 * 86400, n_f + n_b)
        obs = pd.DataFrame({"t": t, "domain": ["florida"] * n_f + ["biogoship"] * n_b,
                            "tile_id": [f"z:{k % 50}:0" for k in range(n_f + n_b)]})
        td = TrainData.__new__(TrainData)
        td.cfg = load_config(REPO / "config" / "pilot.yaml")
        td.seq = _Seq(obs)
        d = {"pace_era_share": 0.3, **({"domain_share": share} if share else {})}
        return td, obs, td._weights(d)

    def test_shares(self):
        _, obs, w = self.data(share={"florida": 0.5, "biogoship": 0.5})
        self.assertAlmostEqual(w.sum(), 1.0)
        self.assertAlmostEqual(w[obs["domain"].to_numpy() == "biogoship"].sum(), 0.5)

    def test_partial_share_and_within_domain_balance(self):
        td, obs, w = self.data(share={"biogoship": 0.2})
        m = obs["domain"].to_numpy() == "biogoship"
        self.assertAlmostEqual(w[m].sum(), 0.2)
        self.assertAlmostEqual(w[~m].sum(), 0.8)
        alone = td._weights_one(obs[~m], {"pace_era_share": 0.3})
        np.testing.assert_allclose(w[~m] / w[~m].sum(), alone, rtol=1e-9)

    def test_no_share_is_unchanged(self):
        td, obs, w = self.data()
        np.testing.assert_allclose(w, td._weights_one(obs, {"pace_era_share": 0.3}))

    def test_unknown_domain(self):
        with self.assertRaises(RuntimeError):
            self.data(share={"atlantis": 0.5})


@unittest.skipIf(pd is None, "pandas not installed")
class TestRunStats(unittest.TestCase):
    def setUp(self):
        try:
            from oefm.model import evaluate  # noqa: F401
        except ImportError:  # pragma: no cover
            self.skipTest("torch not installed")
        os.environ.pop("OEFM_TILE_STORE", None)

    def test_recorded_and_fallback(self):
        from oefm.config import REPO_ROOT
        from oefm.model.evaluate import run_stats_dir
        from oefm.normstats import stats_dir

        cfg = load_config(REPO / "config" / "pilot.yaml")
        rel = "data/processed/global/tiles/v3/train_stats/j5_florida_biogoship"
        self.assertEqual(run_stats_dir(cfg, {"data": {"stats_dir": rel}}), REPO_ROOT / rel)
        self.assertEqual(run_stats_dir(cfg, {"data": {"stats_dir": "/abs/x"}}), Path("/abs/x"))
        self.assertEqual(run_stats_dir(cfg, {"data": {}}), stats_dir(cfg))
        self.assertEqual(run_stats_dir(cfg, None), stats_dir(cfg))

    def test_follow(self):
        from oefm.model.evaluate import follow_run_stats
        from oefm.normstats import stats_dir

        class M:
            def __init__(self, sd):
                self.train_config = {"data": {"stats_dir": sd} if sd else {}}

        cfg = load_config(REPO / "config" / "pilot.yaml")
        self.assertFalse(follow_run_stats(cfg, [(M("/a"), {}), (M(None), {})]))
        self.assertTrue(follow_run_stats(cfg, [(M("/a"), {}), (M("/a"), {})]))
        self.assertEqual(stats_dir(cfg), Path("/a"))


if __name__ == "__main__":
    unittest.main()


@unittest.skipIf(pd is None, "pandas not installed")
class TestBenchmarkTemperatureAndSplit(unittest.TestCase):
    def test_with_temperature_fold(self):
        import types

        from oefm.model.biogoship import plus_temperature, with_temperature

        def features_fold(x, tr, te, pcs):
            return x[tr] * 0 + 1, x[te] * 0 + 1

        be = types.SimpleNamespace(features_fold=features_fold)
        rng = np.random.default_rng(0)
        f = pd.DataFrame(rng.normal(size=(40, 5)), index=[f"t{k}" for k in range(40)])
        x = plus_temperature(f, pd.Series(rng.uniform(0, 30, 40), index=f.index)).to_numpy()
        tr, te = np.arange(30), np.arange(30, 40)
        with with_temperature(be):
            a, b = be.features_fold(x, tr, te, 32)
            ta, tb = be.features_fold(x[:, -1:], tr, te, 32)      # temperature alone
        self.assertIs(be.features_fold, features_fold)          # restored
        self.assertEqual(a.shape, (30, 5 + 10))                  # embedding part + 10 spline columns
        np.testing.assert_array_equal(a[:, :5], 1)              # the embedding went through the original fold
        self.assertEqual(ta.shape, (30, 10))
        np.testing.assert_allclose(ta.sum(1), 1)                # B-spline partition of unity

    def test_subset_scores_add_up(self):
        from oefm.model.biogoship import subset_scores

        rng = np.random.default_rng(1)
        o = rng.normal(size=(50, 3))
        q = o + rng.normal(scale=0.5, size=o.shape)
        keys = np.array([f"x{k}" for k in range(50)])
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "p.npz"
            np.savez(f, observed=o, predicted=q, tile_key=keys)
            g = pd.Series(np.where(np.arange(50) < 20, "a", "b"), index=keys)
            parts = {r["group"]: r for r in subset_scores(f, g)}
            whole = subset_scores(f, pd.Series("all", index=keys))[0]["explained"]
        oc = o - o.mean(0)
        ss = {k: (oc[g.to_numpy() == k] ** 2).sum() for k in "ab"}
        pooled = sum(parts[k]["explained"] * ss[k] for k in "ab") / sum(ss.values())
        self.assertAlmostEqual(pooled, whole, places=10)
        self.assertEqual(parts["a"]["tiles"], 20)
