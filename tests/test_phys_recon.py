"""Granite-style SST (stage2.phys_recon: masked, reconstructed physics channel), SST as target only
(physics_input = false), and the per-domain reconstruction balance ('modality_domain')."""

import unittest

import numpy as np

try:
    import torch

    from oefm.model.data import TrainData, collate, phys_summaries, physics_item, sample_mask
    from oefm.model.net import Model
    from test_model import TINY, fake_obs
    from test_stage2_model import D_DAYS, V, loader_physics
except ImportError:
    torch = None


def cfg(phys_recon=True, physics_input=True):
    return {**TINY, "arm": "A", "stage2": {"physics": True, "n_physics_vars": V, "physics_days": D_DAYS, "n_static": 1,
                                           "fusion_depth": 2, "phys_recon": phys_recon, "physics_input": physics_input,
                                           "phys_recon_vars": [0]}}


def bare_data(physics_input=True, dropout=0.0, lo=0.25, hi=1.0):
    d = TrainData.__new__(TrainData)
    d.phys_recon, d.phys_input, d.phys_recon_vars = True, physics_input, [0]
    d.physics_dropout, d.phys_mask = dropout, (lo, hi)
    return d


def items(rng, data, domains=("florida", "biogoship")):
    out = []
    for dom in domains:
        obs = [fake_obs("viirsn_oc", [410, 443, 486, 551, 671], dt=float(t), rng=rng) for t in range(-2, 2)]
        obs.append(fake_obs("olcia_efr_oc", [400, 443, 560], olci=True, dt=0.5, rng=rng))
        sample_mask(obs, rng)
        it = {"obs": obs, "mode": "x", "domain": dom}
        it.update(data._phys_recon(loader_physics(rng), rng))
        out.append(it)
    return out


def to_batch(its):
    return {**collate(its), "device": torch.device("cpu"), "dtype": torch.float32}


@unittest.skipIf(torch is None, "PyTorch not installed")
class TestPhysRecon(unittest.TestCase):
    def test_hidden_cells_are_the_targets_and_do_not_leak(self):
        rng = np.random.default_rng(0)
        ph = loader_physics(rng)
        full = physics_item(ph)
        for seed in range(20):
            out = bare_data()._phys_recon(ph, np.random.default_rng(seed))
            hid = ~out["physics"]["mask"].any(axis=(0, 2))                # cells with no input left
            self.assertTrue(hid.any())
            np.testing.assert_array_equal(out["phys_tgt"]["mask"][0], hid & full["mask"][0, :, -1])
            self.assertTrue((out["physics"]["values"][:, hid, :] == 0).all())
            np.testing.assert_allclose(out["phys_tgt"]["values"][0][hid], full["values"][0, hid, -1].astype("f4"))
            vis = ~hid
            np.testing.assert_array_equal(out["physics"]["mask"][:, vis, :], full["mask"][:, vis, :])

    def test_dropped_input_or_target_only_predicts_every_cell(self):
        rng = np.random.default_rng(1)
        ph = loader_physics(rng)
        full = physics_item(ph)
        for d in (bare_data(dropout=1.0), bare_data(physics_input=False)):
            out = d._phys_recon(ph, np.random.default_rng(3))
            self.assertNotIn("physics", out)
            np.testing.assert_array_equal(out["phys_tgt"]["mask"][0], full["mask"][0, :, -1])
        self.assertEqual(bare_data()._phys_recon(None, rng), {})

    def test_model_loss_and_gradient(self):
        torch.manual_seed(0)
        rng = np.random.default_rng(2)
        b = to_batch(items(rng, bare_data()))
        m = Model(cfg())
        out0 = m(b, phys_w=0.0)
        out = m(b, phys_w=0.5)
        self.assertIn("phys_rec", out)
        self.assertTrue(torch.isfinite(out["loss"]))
        self.assertAlmostEqual(float(out["loss"]), float(out0["loss"]) + 0.5 * float(out["phys_rec"]), places=4)
        out["loss"].backward()
        self.assertGreater(float(m.phys_head.weight.grad.abs().sum()), 0)
        # target-only: no physics input in the batch, the head still trains
        b2 = to_batch(items(np.random.default_rng(4), bare_data(physics_input=False)))
        self.assertNotIn("phys", b2)
        m2 = Model(cfg(physics_input=False))
        o2 = m2(b2, phys_w=1.0)
        o2["loss"].backward()
        self.assertGreater(float(m2.phys_head.weight.grad.abs().sum()), 0)

    def test_history_summaries(self):
        d = 40
        vals = np.tile(np.arange(d, dtype="f4"), (1, 2, 1))           # [1 var, 2 cells, 40 days]: value = day index
        mask = np.ones_like(vals, bool)
        mask[0, 1, -20:] = False                                        # cell 1: last 20 days missing
        v, m = phys_summaries(vals, mask, ["anchor", "mean7", "mean30", "trend30"])
        self.assertEqual(v.shape, (4, 2))
        np.testing.assert_allclose(v[:, 0], [39, 36, 24.5, 36 - 6])      # last 7 mean 36; days 3..9 mean 6
        np.testing.assert_array_equal(m[:, 1], [False, False, False, False])   # mean30: 10 of 30 valid < 15
        self.assertTrue(m[:, 0].all())
        self.assertFalse(phys_summaries(vals[..., :20], mask[..., :20], ["trend30"])[1].any())   # history too short
        with self.assertRaises(ValueError):
            phys_summaries(vals, mask, ["median"])
        # data + model: 3 summaries -> 3 targets per cell, hidden cells only, head of 3 outputs
        rng = np.random.default_rng(5)
        ph = loader_physics(rng)
        data = bare_data()
        data.phys_summaries = ["anchor", "mean7", "trend30"]
        out = data._phys_recon(ph, np.random.default_rng(1))
        self.assertEqual(out["phys_tgt"]["values"].shape, (3, 16))
        hid = ~out["physics"]["mask"].any(axis=(0, 2))
        self.assertFalse((out["phys_tgt"]["mask"] & ~hid[None]).any())
        self.assertFalse(out["phys_tgt"]["mask"][2].any())              # 10 test days < 37: no trend target
        c = cfg()
        c["stage2"]["phys_recon_summaries"] = ["anchor", "mean7", "trend30"]
        m = Model(c)
        self.assertEqual(m.phys_head.out_features, 3)
        its = items(rng, data)
        o = m(to_batch(its), phys_w=1.0)
        self.assertTrue(torch.isfinite(o["phys_rec"]))
        o["loss"].backward()

    def test_modality_domain_balance(self):
        torch.manual_seed(0)
        rng = np.random.default_rng(5)
        b = to_batch(items(rng, bare_data()))
        self.assertEqual(b["domains"], ["florida", "biogoship"])
        m = Model(cfg())
        o = m(b, balance="modality_domain")
        keys = [k for k in o if k.startswith("recon_")]
        self.assertTrue(any("|florida" in k for k in keys) and any("|biogoship" in k for k in keys), keys)
        self.assertTrue(torch.isfinite(o["loss"]))
        # one domain only: identical to the plain modality balance
        b1 = to_batch(items(np.random.default_rng(6), bare_data(), domains=("biogoship", "biogoship")))
        torch.manual_seed(1)
        a = float(m(b1, balance="modality")["recon"])
        torch.manual_seed(1)
        c = float(m(b1, balance="modality_domain")["recon"])
        self.assertAlmostEqual(a, c, places=5)


if __name__ == "__main__":
    unittest.main()
