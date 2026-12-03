"""--concat feature sets and the MODIS-only transfer step (robust --robust transfer)."""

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


@unittest.skipIf(pd is None, "pandas not installed")
class TestTransfer(unittest.TestCase):
    def test_concat_and_transfer(self):
        from test_pressure import _world

        from oefm.config import load_config
        from oefm.model import evaluate as ev
        from oefm.model import robust

        spec = importlib.util.spec_from_file_location("transfer_test", ROOT / "scripts" / "transfer_test.py")
        tt = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tt)
        old = os.environ.get("OEFM_DATA_ROOT")
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            try:
                os.environ["OEFM_DATA_ROOT"] = str(d)
                cfg = load_config()
                rng = np.random.default_rng(2)
                df, emb = _world(rng)
                md = ev.eval_dir(cfg) / "matched"
                md.mkdir(parents=True)
                df.to_csv(md / "edna_16S.csv.gz", index=False)
                (d / "emb").mkdir()
                np.savez(d / "emb" / "embeddings_causal_visible.npz", **emb)
                # MODIS-only: 'good' keeps its information but every column is shifted (a sensor offset);
                # 'stable' is unchanged; a few samples have no MODIS-only embedding at all
                emb["stable__e1"] = emb["good__e1"].copy()
                np.savez(d / "emb" / "embeddings_causal_visible.npz", **emb)
                mod = dict(emb)
                mod["good__e1"] = emb["good__e1"] + 3.0
                mod["good__e1"][:5] = np.nan
                np.savez(d / "emb" / "embeddings_causal_modis.npz", **mod)
                ev.EMB_DIR, ev.EXTRA_FEATURES[:], ev.CONCAT[:] = d / "emb", [], ["good/e1+siteid/e1"]
                od = d / "out"
                od.mkdir()
                robust.robustness(cfg, od, ["causal"], steps=("rotate", "transfer"), log=lambda *a: None)
                r = pd.read_csv(od / "robust_rotate.csv")
                self.assertIn("good/e1+siteid/e1", set(r["features"]))
                t = pd.read_csv(od / "robust_transfer.csv", dtype={"test_period": str})
                self.assertEqual(set(t["setting"]), {"all_all", "all_modis", "modis_modis"})
                self.assertEqual(set(t["split"]), {"rotate", "siteout"})
                v = t[t["family"] == "pc"].groupby(["features", "setting"])["r2_median"].mean()
                # shifted embedding: the all-sensor probe fails on MODIS-only input, a MODIS-only probe does not
                self.assertLess(v[("good/e1", "all_modis")], v[("good/e1", "modis_modis")] - 0.5)
                self.assertGreater(v[("good/e1", "modis_modis")], 0.5)
                # unchanged embedding: no shift cost
                self.assertAlmostEqual(v[("stable/e1", "all_modis")], v[("stable/e1", "all_all")], places=6)
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    tt.main([str(od), "--a", "stable/e1", "--b", "good/e1", "--n-boot", "200"])
                out = buf.getvalue()
                self.assertIn("shift cost", out)
                self.assertIn("== siteout / edna", out)
            finally:
                ev.EMB_DIR, ev.CONCAT[:] = None, []
                if old is None:
                    os.environ.pop("OEFM_DATA_ROOT", None)
                else:
                    os.environ["OEFM_DATA_ROOT"] = old


if __name__ == "__main__":
    unittest.main()
