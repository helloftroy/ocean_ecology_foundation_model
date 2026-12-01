"""Sensor-identity leakage step (oefm/model/sensor_id.py) on the synthetic evaluation root."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import pandas as pd
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch not installed")
class TestSensorIdentity(unittest.TestCase):
    def test_matched_pairs(self):
        from oefm.model.sensor_id import matched_pairs

        day = 86400.0
        obs = pd.DataFrame({"tile_id": ["a", "a", "a", "a", "b", "b"],
                            "product": ["viirsn_oc", "pace_oci_aop", "viirsn_oc", "pace_oci_sfrefl", "viirsn_oc", "pace_oci_aop"],
                            "t": [10 * day + 3600, 10 * day + 7200, 10 * day + 1800, 10 * day + 7200, 11 * day, 11 * day + 6 * 3600],
                            "valid_fraction": [0.9, 0.8, 0.5, 0.9, 0.9, 0.9]})
        m = matched_pairs(obs, max_dt_hours=4)
        self.assertEqual(len(m), 1)                       # tile b: 6 h apart; sfrefl excluded
        r = m.iloc[0]
        self.assertEqual((r["product_p"], r["product_q"]), ("pace_oci_aop", "viirsn_oc"))
        self.assertEqual(int(r["i_q"]), 0)                # the better VIIRS observation of that day
        self.assertAlmostEqual(r["dt_hours"], 1.0)

    def test_end_to_end(self):
        from test_evaluate import build_root
        from test_model import TINY

        from oefm.model import evaluate as ev
        from oefm.model.net import Model
        from oefm.model.sensor_id import sensor_identity

        old = os.environ.get("OEFM_DATA_ROOT")
        with tempfile.TemporaryDirectory() as d:
            try:
                cfg = build_root(Path(d))
                for arm in ("A", "D"):
                    torch.manual_seed(0)
                    c = {**TINY, "arm": arm, "data": {"length": 8, "sensors": ["viirsn_oc", "pace_oci_aop"]}}
                    run = cfg.data_root / "runs" / f"stage1_{arm}"
                    run.mkdir(parents=True)
                    torch.save({"model": Model(c).state_dict(), "step": 5, "config": c}, run / "weights_final.pt")
                models = [ev.load_run(cfg, r, "final", torch.device("cpu")) for r in ("stage1_A", "stage1_D")]
                out = Path(d) / "out"
                out.mkdir()
                logs = []
                sensor_identity(cfg, models, out, n_per_pair=40, cells_per=4, min_pairs=10, log=logs.append)
                r = pd.read_csv(out / "sensor_identity.csv")
                self.assertEqual(set(r["features"]), {"raw", "stage1_A/e1", "stage1_D/e1"})
                self.assertEqual(set(zip(r["product_p"], r["product_q"])), {("pace_oci_aop", "viirsn_oc")})
                self.assertTrue(r["auc"].between(0, 1).all() and r["paired_2afc"].between(0, 1).all())
                self.assertTrue((r["n_pairs"] >= 10).all())
                self.assertTrue((r["median_dt_hours"] <= 4).all())
                self.assertTrue((r["dist_ratio"] > 0).all())
                # PACE vs VIIRS raw on MODIS bands: different band sets and noise -> separable input
                self.assertGreater(float(r.loc[r["features"] == "raw", "auc"].iloc[0]), 0.6)
                p = pd.read_csv(out / "sensor_identity_pairs.csv")
                self.assertTrue((p["product_p"] < p["product_q"]).all())
                self.assertIn("paired_2afc / auc / dist_ratio", "\n".join(logs))
            finally:
                if old is None:
                    os.environ.pop("OEFM_DATA_ROOT", None)
                else:
                    os.environ["OEFM_DATA_ROOT"] = old


if __name__ == "__main__":
    unittest.main()
