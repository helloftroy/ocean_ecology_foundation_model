"""Tile cache (oefm/tilecache.py): records read back bit-identical to the granule-store path, for coded (32-cell)
and OLCI (300 m -> 1.2 km) products; the refactored v3 decoding matches the original inline implementation.
Uses in-memory fake stores (no zarr needed); test_loader_v3 covers real stores on the cluster."""

import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from oefm import loader as L
from oefm.config import load_config
from oefm.tilecache import TileCache, build

FILL = -32768


class FakeArr:
    def __init__(self, a):
        self.a = a

    def __getitem__(self, k):
        return self.a[k]

    @property
    def oindex(self):
        return self.a


class FakeStore(dict):
    def __init__(self, product, n, nb, tiles, seed, clean=True):
        rng = np.random.default_rng(seed)
        T = len(tiles)
        refl = rng.integers(-2000, 20000, (T, nb, n, n)).astype("i2")
        refl[rng.random(refl.shape) < 0.1] = FILL
        arrays = {"refl": refl, "w_clean": (rng.random((T, n, n)) * 3 * (rng.random((T, n, n)) > 0.3)).astype("f4"),
                  "senz": rng.integers(0, 7000, (T, n, n)).astype("i2"),
                  "flags_or": rng.integers(0, 2 ** 31, (T, n, n)).astype("u4"),
                  "wavelength": np.linspace(400, 700, nb).astype("f4")}
        arrays["senz"][rng.random((T, n, n)) < 0.05] = FILL
        if clean:
            rc = np.full_like(refl, FILL)
            m = rng.random(refl.shape) < 0.2
            rc[m] = rng.integers(0, 20000, int(m.sum()))
            arrays["refl_clean"] = rc
        super().__init__({k: FakeArr(v) for k, v in arrays.items()})
        self.attrs = {"product": product, "variables": {"refl": {"scale": 2e-6, "offset": 0.05}},
                      "cells_per_side": n, "fill_int16": FILL, "angle_scale_deg": 0.01,
                      "flag_meanings": ["LAND", "CLDICE", "HIGLINT"], "flag_masks": [2, 512, 8],
                      "tile_ids": list(tiles)}


def old_read(z, j, cfg, product):
    """The pre-2026-12-29 inline _read_obs_v3 arithmetic (reference)."""
    at = z.attrs
    a = {"scale": 2e-6, "offset": 0.05, "n": at["cells_per_side"], "fill": FILL, "angle": 0.01}
    n, fill = a["n"], a["fill"]

    def dec(x):
        return np.where(x == fill, np.nan, x.astype("f4") * np.float32(a["scale"]) + np.float32(a["offset"]))

    refl = dec(np.asarray(z["refl"][j]))
    if "refl_clean" in z:
        rc = dec(np.asarray(z["refl_clean"][j]))
        refl = np.where(np.isfinite(rc), rc, refl)
    wc = np.asarray(z["w_clean"][j], dtype="f4")
    refl[:, wc <= 0] = np.nan
    sz = np.asarray(z["senz"][j])
    senz = np.where(sz == fill, np.nan, sz.astype("f4") * np.float32(a["angle"]))
    flags = np.asarray(z["flags_or"][j], dtype=np.uint32)
    if n != 32:
        k = n // 32
        refl12, _ = L._block_mean(refl, wc, k)
        wv = wc.reshape(32, k, 32, k).sum(axis=(1, 3))
        fl = flags.reshape(32, k, 32, k)
        flags = np.bitwise_or.reduce(np.bitwise_or.reduce(fl, axis=3), axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            senz = np.nanmean(senz.reshape(32, k, 32, k), axis=(1, 3)).astype("f4")
        refl, wc = refl12, wv
    return refl, wc, senz, flags


def same(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return x.dtype == y.dtype and x.shape == y.shape and np.array_equal(x, y, equal_nan=x.dtype.kind == "f")


class TestTileCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()
        cls.stores = {"a/modis.zip": FakeStore("modisa_oc", 32, 10, ["T1", "T2", "T3"], 1),
                      "b/olci.zip": FakeStore("olcia_efr_oc", 128, 11, ["T1", "T4"], 2),
                      "c/modis2.zip": FakeStore("modisa_oc", 32, 10, ["T2", "T5"], 3, clean=False)}
        cls.obs = pd.DataFrame({"output_path": ["a/modis.zip", "a/modis.zip", "b/olci.zip", "b/olci.zip", "c/modis2.zip"],
                                "row": [0, 2, 0, 1, 1], "tile_id": ["T1", "T3", "T1", "T4", "T5"],
                                "product": ["modisa_oc", "modisa_oc", "olcia_efr_oc", "olcia_efr_oc", "modisa_oc"],
                                "family": ["MODIS", "MODIS", "OLCI", "OLCI", "MODIS"], "t": [1e9, 1e9 + 1, 1e9 + 2, 1e9 + 3, 1e9 + 4],
                                "granule_key": ["ga", "ga", "gb", "gb", "gc"]})

    def test_refactor_matches_original(self):
        for rel, z in self.stores.items():
            a = L.v3_store_attrs(z)
            for j in range(len(z.attrs["tile_ids"])):
                code, wc, sz, fl = L.v3_raw(z, a, j)
                refl, senz = L.v3_decode(a, code, sz)
                got = L.v3_to_1200m(a, refl, wc, senz, fl)
                ref = old_read(z, j, self.cfg, a["product"])
                for g, r in zip(got, ref):
                    self.assertTrue(same(g, r), rel)
            rows = np.arange(len(z.attrs["tile_ids"]))
            batch = L.v3_raw(z, a, rows)
            for j in rows:
                for b, s in zip(batch, L.v3_raw(z, a, int(j))):
                    self.assertTrue(same(b[j], s))

    def test_build_attach_read(self):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(L._Stores, "get", lambda self, rel: self_stores[rel]):
            self_stores = self.stores
            for k in range(2):
                build(self.cfg, Path(d), k, 2, obs=self.obs, log=lambda m: None)
            self.assertTrue(build(self.cfg, Path(d), 0, 2, obs=self.obs, log=lambda m: None).exists())   # resumable
            tc = TileCache(Path(d), self.cfg)
            self.assertEqual(len(tc), 5)
            extra = pd.concat([self.obs, self.obs.iloc[[0]].assign(row=1, tile_id="T2")], ignore_index=True)
            ob = tc.attach(extra, log=lambda m: None)
            self.assertEqual((ob["cache_file"] >= 0).tolist(), [True] * 5 + [False])
            seq = L.TileSequences.__new__(L.TileSequences)
            seq.cfg, seq.include_300m, seq.obs, seq._attrs = self.cfg, False, ob, {}
            seq.stores = L._Stores(Path(d))
            for i in range(len(ob)):
                seq.cache = tc
                o1 = seq._read_obs_v3(i, 1e9)
                seq.cache = None
                o2 = seq._read_obs_v3(i, 1e9)
                for k in ("reflectance", "valid", "valid_weight", "senz", "flags", "strict", "band_weight",
                          "wavelength", "patch_hidden"):
                    self.assertTrue(same(o1[k], o2[k]), (i, k))
                for k in ("product", "time", "dt_hours", "flag_meanings", "flag_masks", "output_path"):
                    self.assertEqual(o1[k], o2[k])
                self.assertEqual(o1["reflectance"].shape[-1], 32)
            seq.include_300m = True               # training / evaluation: OLCI 300 m from the stores, the rest cached
            seq.cache = tc
            o = seq._read_obs_v3(2, 1e9)
            self.assertEqual(o["reflectance_300m"].shape, (11, 128, 128))
            with mock.patch.object(L._Stores, "get", side_effect=AssertionError("store read")):
                o = seq._read_obs_v3(0, 1e9)              # MODIS: served by the cache, no store access
                self.assertNotIn("reflectance_300m", o)
                with self.assertRaises(AssertionError):
                    seq._read_obs_v3(3, 1e9)               # OLCI: needs the store
            for f in Path(d).glob("shard_*/olcia_*_f.bin"):   # OLCI .bin deleted: OLCI not cached, rest still is
                f.unlink()
            ob2 = TileCache(Path(d), self.cfg).attach(self.obs, log=lambda m: None)
            self.assertEqual((ob2["cache_file"] >= 0).tolist(), [True, True, False, False, True])


if __name__ == "__main__":
    unittest.main()
