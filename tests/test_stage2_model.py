"""Stage 2 on arm A: physics input (fusion), nutrient head on coarse-pooled E1, data items."""

import unittest

import numpy as np

try:
    import torch

    from oefm.model.data import collate, nutrient_item, physics_item, sample_mask
    from oefm.model.net import Model
    from test_model import TINY, fake_obs
except ImportError:
    torch = None

V, D_DAYS = 3, 10


def s2cfg(physics=False, nutrients=False):
    return {**TINY, "arm": "A", "stage2": {"physics": physics, "nutrients": nutrients, "n_physics_vars": V,
                                           "physics_days": D_DAYS, "n_static": 1, "fusion_depth": 2, "n_nutrients": 2}}


def loader_physics(rng):
    vals = rng.normal(20, 2, (D_DAYS, V, 4, 4))
    vals[:, 2] = np.abs(vals[:, 2]) * 5              # mld-like, log transform
    vals[3:5, 1] = np.nan                            # missing days
    return {"values": vals, "variables": ["sst", "wind", "mld"], "static": rng.uniform(5, 50, (1, 4, 4)),
            "norm": {"sst": {"mean": 20.0, "std": 2.0}, "wind": {"mean": 20.0, "std": 2.0},
                     "mld": {"transform": "log", "mean": 4.0, "std": 0.5}}}


def batch(rng, phys=(True, False), nut=(True, True)):
    items = []
    for b in range(2):
        obs = [fake_obs("viirsn_oc", [410, 443, 486, 551, 671], dt=float(t), rng=rng) for t in range(-2, 2)]
        obs.append(fake_obs("olcia_efr_oc", [400, 443, 560], olci=True, dt=0.5, rng=rng))
        sample_mask(obs, rng)
        it = {"obs": obs, "mode": "x"}
        if phys[b]:
            it["physics"] = physics_item(loader_physics(rng))
        if nut[b]:
            cov = np.ones((4, 4))
            cov[0, 0] = 0.2
            it["nutrients"] = nutrient_item({"pisces": {"coarse_normalized": rng.normal(size=(3, 4, 4)),
                                                        "coarse_coverage": cov}})
        items.append(it)
    return {**collate(items), "device": torch.device("cpu"), "dtype": torch.float32}


def _ddp_worker(rank, world, port, out_dir):
    """PN under DDP where only rank 0 has physics and nutrients in its batches (the others drop them)."""
    import contextlib
    import datetime
    import os

    import torch.distributed as dist

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world, timeout=datetime.timedelta(seconds=60))
    torch.manual_seed(0)
    m = Model(s2cfg(physics=True, nutrients=True))
    ddp = torch.nn.parallel.DistributedDataParallel(m, find_unused_parameters=True)
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    for step in range(2):
        opt.zero_grad()
        for micro in range(2):
            rng = np.random.default_rng(100 * rank + 10 * step + micro)
            has = rank == 0
            b = batch(rng, phys=(has, has), nut=(has, has))
            with ddp.no_sync() if micro == 0 else contextlib.nullcontext():
                (ddp(b, nut_w=0.2)["loss"] / 2).backward()
        opt.step()
    torch.save(torch.cat([p.detach().flatten() for p in m.parameters()]), os.path.join(out_dir, f"pn_{rank}.pt"))
    dist.destroy_process_group()


@unittest.skipIf(torch is None, "PyTorch not installed")
class TestStage2Model(unittest.TestCase):
    @unittest.skipIf(torch is None or not torch.distributed.is_available(), "PyTorch distributed not available")
    def test_ddp_ranks_with_and_without_physics_stay_in_sync(self):
        import tempfile

        from test_ddp import _port

        with tempfile.TemporaryDirectory() as d:
            torch.multiprocessing.spawn(_ddp_worker, args=(2, _port(), d), nprocs=2)
            w0, w1 = torch.load(f"{d}/pn_0.pt"), torch.load(f"{d}/pn_1.pt")
            self.assertTrue(torch.isfinite(w0).all())
            self.assertTrue(torch.equal(w0, w1))

    def test_items(self):
        rng = np.random.default_rng(0)
        p = physics_item(loader_physics(rng))
        self.assertEqual(p["values"].shape, (V, 16, D_DAYS))
        self.assertFalse(p["mask"][1, :, 3:5].any())
        self.assertTrue(p["mask"][0].all())
        self.assertLess(abs(float(p["values"][0].astype("f4").mean())), 0.5)       # z-scored
        self.assertEqual(p["static"].shape, (1, 16))
        n = nutrient_item({"pisces": {"coarse_normalized": np.ones((3, 4, 4)), "coarse_coverage": np.full((4, 4), 0.3)}})
        self.assertEqual(n["values"].shape, (2, 16))
        self.assertFalse(n["mask"].any())                                        # coverage < 0.5
        self.assertIsNone(nutrient_item(None))
        self.assertIsNone(physics_item(None))

    def test_physics_fusion(self):
        torch.manual_seed(0)
        rng = np.random.default_rng(1)
        b = batch(rng)
        self.assertIn("phys", b)
        self.assertFalse(b["phys"]["mask"][1].any())                             # dropped sequence: zeros
        m = Model(s2cfg(physics=True)).eval()
        nb = {k: v for k, v in b.items() if k != "phys"}
        with torch.no_grad():
            z1, _, _ = m.encode_context(b)
            z0, _, _ = m.encode_context(nb)
        torch.testing.assert_close(z1, z0)                                        # zero-init: identity at start
        for blk in m.fusion:
            torch.nn.init.normal_(blk.proj.weight, std=0.05)
        with torch.no_grad():
            z1, gm, _ = m.encode_context(b)
            z0, _, _ = m.encode_context(nb)
        self.assertGreater(float((z1[0] - z0[0]).abs().max()), 1e-4)              # physics changes sequence 0
        torch.testing.assert_close(z1[1], z0[1])                                  # not sequence 1 (no physics)
        m.train()
        out = m(b)
        self.assertTrue(torch.isfinite(out["loss"]))
        out["loss"].backward()
        self.assertIsNotNone(m.phys_tok.series[0].weight.grad)
        with self.assertRaises(ValueError):
            Model({**s2cfg(physics=True), "arm": "B"})

    def test_nutrient_head(self):
        torch.manual_seed(0)
        rng = np.random.default_rng(2)
        b = batch(rng, phys=(False, False))
        m = Model(s2cfg(nutrients=True))
        self.assertIsInstance(m.nut_head, torch.nn.Linear)
        z, gm, _ = m.encode_context(b)
        e, ok = m.coarse_e1(z, gm)
        e1, v1 = m.embed_e1(b, z.detach(), gm)
        blk = (e1 * v1[..., None]).reshape(2, 4, 8, 4, 8, -1).sum((2, 4)) / v1.reshape(2, 4, 8, 4, 8).sum((2, 4)).clamp(min=1)[..., None]
        torch.testing.assert_close(e.detach(), blk.reshape(2, 16, -1), atol=1e-5, rtol=1e-5)
        out0 = m(b, nut_w=0.0)
        torch.testing.assert_close(out0["loss"], out0["recon"])
        self.assertIn("nut", out0)
        out = m(b, nut_w=0.5)
        torch.testing.assert_close(out["loss"].detach(), out["recon"] + 0.5 * out["nut"])
        out["loss"].backward()
        self.assertGreater(float(m.nut_head.weight.grad.abs().sum()), 0)
        self.assertGreater(float(m.spatial.blocks[0].qkv.weight.grad.abs().sum()), 0)

    def test_pn_bf16(self):
        torch.manual_seed(0)
        b = batch(np.random.default_rng(3))
        m = Model(s2cfg(physics=True, nutrients=True))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = m(b, nut_w=0.3)
        self.assertTrue(torch.isfinite(out["loss"]))
        out["loss"].backward()


if __name__ == "__main__":
    unittest.main()
