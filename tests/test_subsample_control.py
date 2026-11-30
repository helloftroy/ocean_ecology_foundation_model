"""scripts/subsample_control.py: random subsets keep the strict set's per-year counts, and restricting
the rotation through the noise column gives exactly the rows the Granite-strict restriction gives."""

import importlib.util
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


def _script():
    spec = importlib.util.spec_from_file_location("subsample_control", ROOT / "scripts" / "subsample_control.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _world(d: Path, rng):
    """400 eDNA events over 2020-2024 (8 cruises a year), two feature sets, a strict mask (~half)."""
    rows, n = [], 400
    for i in range(n):
        y = 2020 + i // 80
        t = pd.Timestamp(f"{y}-01-05T15:00Z") + pd.Timedelta(days=int((i % 80) * 4.3))
        rows.append({"sample_id": f"WS{y % 100:02d}{(i % 80) // 10:03d}_{i}", "dataset": "edna_16S",
                     "lat": 24 + rng.random(), "lon": -82 + rng.random(), "time_utc": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                     "label_split": "test" if y == 2024 else "train",
                     "seq_element_frac": float(y >= 2022), "seq_log10_input_reads": 5 + rng.normal(0, 0.1)})
    df = pd.DataFrame(rows)
    key = (df["lat"].round(5).astype(str) + "|" + df["lon"].round(5).astype(str) + "|" + df["time_utc"]).to_numpy().astype(str)
    z = rng.normal(size=(n, 3))
    for k in range(3):
        df[f"nmf_k5_{k + 1}"] = z[:, k] + rng.normal(0, 0.5, n)
        df[f"pc_{k + 1}"] = z[:, k] ** 2 + rng.normal(0, 0.5, n)
    emb = {"key": key, "raw": rng.normal(size=(n, 4)), "n_pace": np.zeros(n),
           "stage1_A__e1": np.c_[z, rng.normal(size=(n, 5))], "stage1_D3__e1": np.c_[z[:, :2], rng.normal(size=(n, 6))]}
    strict = rng.random(n) < 0.5
    g = rng.normal(size=(n, 4))
    g[~strict] = np.nan
    return df, emb, key, strict, g


@unittest.skipIf(pd is None, "pandas not installed")
class TestSubsampleControl(unittest.TestCase):
    def test_draw_keeps_year_counts(self):
        sc = _script()
        rng = np.random.default_rng(1)
        keys = np.array([f"1|2|{2020 + i % 5}-03-01T00:00:00Z" for i in range(500)])
        ok = rng.random(500) < 0.4
        for s in range(3):
            m = sc.draw(keys, ok, s)
            for y in range(2020, 2025):
                sel = sc.year_of(keys) == str(y)
                self.assertEqual(m[sel].sum(), ok[sel].sum())
        self.assertFalse(np.array_equal(sc.draw(keys, ok, 0), sc.draw(keys, ok, 1)))

    def test_noise_restriction_matches_strict_run(self):
        from oefm.config import load_config
        from oefm.model import evaluate as ev
        from oefm.model import robust

        sc = _script()
        old = os.environ.get("OEFM_DATA_ROOT")
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            try:
                os.environ["OEFM_DATA_ROOT"] = str(d)
                cfg = load_config()
                df, emb, key, strict, g = _world(d, np.random.default_rng(0))
                md = ev.eval_dir(cfg) / "matched"
                md.mkdir(parents=True)
                df.to_csv(md / "edna_16S.csv.gz", index=False)
                (d / "emb").mkdir()
                np.savez(d / "emb" / "embeddings_causal_visible.npz", **emb)
                np.savez(d / "granite_strict.npz", key=key, datasets=np.array(["edna_16S"]), **{"granite/strict": g})
                sc.main(["make", str(d / "granite_strict.npz"), str(d / "sub"), "--n", "2"])
                ev.EMB_DIR = d / "emb"
                out = {}
                for tag, f in (("eval_granite_strict", d / "granite_strict.npz"),
                               ("eval_subsample_strict", d / "sub" / "rand_strict.npz"),
                               ("eval_subsample_00", d / "sub" / "rand_00.npz"),
                               ("eval_subsample_01", d / "sub" / "rand_01.npz")):
                    ev.EXTRA_FEATURES[:] = [f]
                    od = d / "runs" / tag
                    od.mkdir(parents=True)
                    robust.robustness(cfg, od, ["causal"], steps=("rotate",), log=lambda *a: None)
                    r = pd.read_csv(od / "robust_rotate.csv", dtype={"test_period": str})
                    out[tag] = r[r["features"].isin(["stage1_A/e1", "stage1_D3/e1"])].reset_index(drop=True)
                a, b = out["eval_granite_strict"], out["eval_subsample_strict"]
                self.assertGreater(len(a), 0)
                self.assertTrue((a["n_train"] + a["n_test"] <= strict.sum()).all())
                pd.testing.assert_frame_equal(a, b)
                # random subsets: same fold sizes as the strict run, different samples
                c = out["eval_subsample_00"]
                key_cols = ["family", "features", "test_period"]
                m = a.merge(c, on=key_cols, suffixes=("_s", "_r"))
                self.assertTrue((m["n_train_s"] == m["n_train_r"]).all() and (m["n_test_s"] == m["n_test_r"]).all())
                self.assertFalse(np.allclose(m["r2_median_s"], m["r2_median_r"]))
                logs = []
                import contextlib
                import io
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    sc.main(["summarise", str(d / "runs"), "--n", "2", "--n-boot", "200",
                             "--strict", str(d / "runs" / "eval_granite_strict" / "robust_rotate.csv")])
                logs = buf.getvalue()
                self.assertIn("random subsets, mean of seeds", logs)
                self.assertIn("OK", logs)
            finally:
                ev.EMB_DIR, ev.EXTRA_FEATURES[:] = None, []
                if old is None:
                    os.environ.pop("OEFM_DATA_ROOT", None)
                else:
                    os.environ["OEFM_DATA_ROOT"] = old


if __name__ == "__main__":
    unittest.main()
