"""Focused HIP-backend regression tests (run with FLASHSFM_BACKEND=hip)."""
import os, subprocess, unittest
from pathlib import Path
import numpy as np
import torch

from flashsfm import lib, frontend, backend
from flashsfm.backend import Tracks

DEV = "cuda"


class FakeImages:
    def __init__(self, imgs):
        # imgs: uint8 [N,H,W] CPU tensor
        self.imgs = imgs
        self.names = [f"img{i}.png" for i in range(len(imgs))]
        self.H, self.W = imgs.shape[1:]
        self.size = np.full((len(imgs), 2), [self.W, self.H], dtype=np.int32)

    def gray(self, a, b):
        return self.imgs[a:b].to(DEV)


class HipTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert os.environ.get("FLASHSFM_BACKEND") == "hip", "run with FLASHSFM_BACKEND=hip"
        assert torch.cuda.is_available()
        torch.cuda.synchronize()

    def test_frontend_extract_vote_match_twoview(self):
        g = torch.Generator().manual_seed(7)
        base = (torch.rand((1, 160, 160), generator=g) * 255).to(torch.uint8)
        imgs = torch.cat([base, base], 0)
        images = FakeImages(imgs)
        kp, de, cnt = frontend.extract(images, K=256, B=2)
        torch.cuda.synchronize()
        self.assertEqual(tuple(kp.shape), (2, 256, 4))
        self.assertEqual(tuple(de.shape), (2, 256, 128))
        self.assertEqual(tuple(cnt.shape), (2,))
        self.assertTrue(bool((cnt > 0).all()))
        self.assertTrue(bool(torch.isfinite(kp).all()))
        V = frontend.vote(de, cnt, k=64)
        self.assertTrue(bool((V == V.t()).all()))
        self.assertGreater(int(V[0, 1].item()), 0)
        pairs = torch.tensor([[0, 1]], dtype=torch.int32, device=DEV)
        m, nm = frontend.match(de, cnt, pairs, K=256, M=64)
        torch.cuda.synchronize()
        self.assertEqual(tuple(m.shape), (1, 64, 2))
        self.assertGreater(int(nm[0].item()), 0)
        self.assertTrue(bool((m[0, :int(nm[0])] >= 0).all()))
        self.assertTrue(bool((m[0, :int(nm[0])] < 256).all()))
        # row order from the parallel emit kernel may vary; the match set must not
        seen = sorted(map(tuple, m[0, :int(nm[0])].cpu().tolist()))
        m2, nm2 = frontend.match(de, cnt, pairs, K=256, M=64)
        self.assertEqual(int(nm2[0].item()), int(nm[0].item()))
        self.assertEqual(sorted(map(tuple, m2[0, :int(nm2[0])].cpu().tolist())), seen)
        R, t, ni, ang, sc, inl = frontend.two_view(kp, torch.full((2,), 160.0, device=DEV),
                                                    torch.zeros(2, 2, device=DEV), pairs, m, nm)
        torch.cuda.synchronize()
        self.assertTrue(bool(torch.isfinite(R).all() and torch.isfinite(t).all()))
        self.assertTrue(bool(torch.isfinite(ang).all() and torch.isfinite(sc).all()))
        self.assertGreaterEqual(int(ni.item()), 0)

    def test_tracks_from_matches(self):
        N, K, P, M = 3, 8, 2, 8
        kp = torch.rand(N, K, 4, device=DEV)
        pairs = torch.tensor([[0, 1], [1, 2]], dtype=torch.int32, device=DEV)
        m = torch.zeros(P, M, 2, dtype=torch.int32, device=DEV)
        m[:, 0, :] = torch.tensor([0, 0], dtype=torch.int32, device=DEV)
        m[:, 1, :] = torch.tensor([1, 1], dtype=torch.int32, device=DEV)
        nm = torch.tensor([2, 2], dtype=torch.int32, device=DEV)
        inl = torch.ones(P, M, dtype=torch.uint8, device=DEV)
        use = torch.ones(P, dtype=torch.uint8, device=DEV)
        tr = backend.build_tracks(kp, pairs, m, nm, inl, use)
        torch.cuda.synchronize()
        self.assertIsInstance(tr, Tracks)
        self.assertGreaterEqual(tr.nt, 2)
        self.assertTrue(bool((tr.len >= 2).all()))
        self.assertTrue(bool((tr.img >= 0).all() and (tr.img < N).all()))
        for t in range(tr.nt):
            im = tr.img[tr.ptr[t]:tr.ptr[t + 1]].cpu().tolist()
            self.assertEqual(len(im), len(set(im)), "a track may not observe one image twice")

    def test_tracks_drop_duplicate_image_observation(self):
        N, K, P, M = 3, 4, 3, 4
        kp = torch.rand(N, K, 4, device=DEV)
        pairs = torch.tensor([[0, 1], [1, 2], [0, 2]], dtype=torch.int32, device=DEV)
        m = torch.zeros(P, M, 2, dtype=torch.int32, device=DEV)
        m[0, 0] = torch.tensor([0, 0], dtype=torch.int32, device=DEV)
        m[1, 0] = torch.tensor([0, 0], dtype=torch.int32, device=DEV)
        m[2, 0] = torch.tensor([1, 0], dtype=torch.int32, device=DEV)  # closes a duplicate-image cycle
        nm = torch.ones(P, dtype=torch.int32, device=DEV)
        inl = torch.ones(P, M, dtype=torch.uint8, device=DEV)
        use = torch.ones(P, dtype=torch.uint8, device=DEV)
        tr = backend.build_tracks(kp, pairs, m, nm, inl, use)
        torch.cuda.synchronize()
        self.assertEqual(tr.nt, 1)
        self.assertEqual(tr.len.cpu().tolist(), [2])
        self.assertEqual(tr.img.cpu().tolist(), [1, 2])

    def test_global_positioning_and_bundle_adjust_small(self):
        N, T = 4, 12
        intr = torch.tensor([[500.0, 0.0]] * N, device=DEV)
        ci = torch.zeros(N, dtype=torch.int32, device=DEV)
        pp = torch.zeros(N, 2, device=DEV)
        R = torch.eye(3, device=DEV).repeat(N, 1, 1)
        gt_c = torch.tensor([[-1.2, 0.0, 0.0], [-0.4, 0.0, 0.0], [0.4, 0.0, 0.0], [1.2, 0.0, 0.0]], device=DEV)
        g = torch.Generator().manual_seed(0)
        X = torch.stack([(torch.rand(T, generator=g) * 2 - 1) * 1.2,
                         (torch.rand(T, generator=g) * 2 - 1) * 0.6,
                         4.0 + torch.rand(T, generator=g)], 1).to(DEV)
        img, xy, lens = [], [], []
        for j in range(T):
            pts = (X[j][None, :] + torch.tensor([0.0, 0.0, 0.0], device=DEV) - gt_c)  # world-to-camera translation for R=I
            uv = pts[:, :2] / pts[:, 2:3] * 500.0
            for i in range(N):
                img.append(i); xy.append(uv[i]); lens.append(N)
        img = torch.tensor(img, dtype=torch.int32, device=DEV)
        xy = torch.stack(xy).to(DEV)
        ln = torch.tensor([N] * T, dtype=torch.int32, device=DEV)
        tr = Tracks(img, xy, ln, None)
        v = backend.bearings(tr, R, intr, ci, pp)
        c, Xg = backend.global_positioning(tr, N, v, iters=25, seed=0)
        torch.cuda.synchronize()
        self.assertEqual(tuple(c.shape), (N, 3))
        self.assertEqual(tuple(Xg.shape), (T, 3))
        self.assertTrue(bool(torch.isfinite(c).all() and torch.isfinite(Xg).all()))
        # camera centers are collinear here; recover their spacing up to a global scale
        c0 = c - c.mean(0)
        g0 = gt_c - gt_c.mean(0)
        scale = (c0 * g0).sum() / (c0 * c0).sum()
        rel = (c0 * scale - g0).norm() / g0.norm()
        self.assertLess(float(rel), 0.05)
        Rba, cba, intrba, Xba = backend.bundle_adjust(
            tr, R, c, intr, ci, pp, Xg, iters=3, scale=2.0, fix_k=True, fix_f=False,
            tol=1e-3, lam=1e-4)
        torch.cuda.synchronize()
        self.assertEqual(tuple(Rba.shape), (N, 3, 3))
        self.assertEqual(tuple(cba.shape), (N, 3))
        self.assertEqual(tuple(intrba.shape), (N, 2))
        self.assertEqual(tuple(Xba.shape), (T, 3))
        self.assertTrue(bool(torch.isfinite(Rba).all() and torch.isfinite(cba).all()))
        self.assertTrue(bool(torch.isfinite(intrba).all() and torch.isfinite(Xba).all()))

    def test_rotation_averaging_consistent(self):
        N = 5
        g = torch.Generator().manual_seed(11)
        axis = torch.nn.functional.normalize(torch.randn(N, 3, generator=g), dim=1)
        ang = torch.rand(N, generator=g) * 1.2
        # Rodrigues rotations around local axes, as rotation vectors -> matrices
        w = axis * ang[:, None]
        th = w.norm(dim=1)
        K = torch.zeros(N, 3, 3)
        K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -w[:, 2], w[:, 1], -w[:, 0]
        K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = w[:, 2], -w[:, 1], w[:, 0]
        I = torch.eye(3).expand(N, 3, 3)
        Rg = I + torch.sin(th)[:, None, None] / th[:, None, None] * K + (1 - torch.cos(th))[:, None, None] / (th * th)[:, None, None] * (K @ K)
        edges = [(i, (i + 1) % N) for i in range(N)] + [(0, 2), (1, 3), (0, 3)]
        pairs = np.array(edges, np.int32)
        Rrel = np.stack([(Rg[b] @ Rg[a].T).numpy() for a, b in edges]).astype(np.float32)
        wts = np.ones(len(edges), np.float32)
        R, reg, err, n = backend.rotation_averaging(N, pairs, Rrel, wts)
        self.assertEqual(n, N)
        self.assertTrue(bool(reg.all()))
        self.assertLess(float(np.max(err[np.isfinite(err)])), 1.0)
        self.assertTrue(np.isfinite(R).all())
        # GPU refinement uses float64 Cholesky; it must stay finite and remain accurate
        Rgpu, reg2, err2, n2 = backend.rotation_averaging_gpu(N, pairs, Rrel, wts)
        self.assertEqual(n2, N)
        self.assertTrue(np.isfinite(Rgpu).all())
        self.assertTrue(bool(reg2.all()))
        self.assertLess(float(np.max(err2[np.isfinite(err2)])), 2.0)

    def test_build_rejects_non_wave32(self):
        r = subprocess.run(["bash", str(Path(__file__).resolve().parents[1] / "build_hip.sh")], env={**os.environ, "HIP_ARCH": "gfx942"},
                           capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("wave32", r.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
