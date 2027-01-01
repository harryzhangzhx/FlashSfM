"""Boundary and kernel regression tests for the GPU SfM backends."""
import os
import unittest

import numpy as np
import torch

from flashsfm import backend, frontend, lib

DEV = "cuda"


class FakeImages:
    def __init__(self, imgs):
        self.imgs = imgs
        self.names = [f"img{i}.png" for i in range(len(imgs))]
        self.H, self.W = imgs.shape[1:] if len(imgs) else (8, 8)
        self.size = np.full((len(imgs), 2), [self.W, self.H], dtype=np.int32)

    def gray(self, a, b):
        return self.imgs[a:b].to(DEV)


class BoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert os.environ.get("FLASHSFM_BACKEND") == "hip", "run with FLASHSFM_BACKEND=hip"
        assert lib._BACKEND == "hip"
        assert torch.cuda.is_available()
        torch.cuda.synchronize()

    def test_empty_inputs_do_not_launch_zero_grid_kernels(self):
        kp, de, cnt = frontend.extract(FakeImages(torch.empty(0, 8, 8, dtype=torch.uint8)), K=8)
        self.assertEqual(tuple(kp.shape), (0, 8, 4))
        self.assertEqual(tuple(de.shape), (0, 8, 128))
        self.assertEqual(tuple(cnt.shape), (0,))
        V = frontend.vote(torch.empty(2, 8, 128, dtype=torch.half, device=DEV),
                          torch.zeros(2, dtype=torch.int32, device=DEV), k=8)
        self.assertEqual(tuple(V.shape), (2, 2))
        pairs0 = torch.empty(0, 2, dtype=torch.int32, device=DEV)
        m, nm = frontend.match(torch.zeros(2, 8, 128, dtype=torch.half, device=DEV),
                               torch.zeros(2, dtype=torch.int32, device=DEV), pairs0, K=8, M=4)
        self.assertEqual(tuple(m.shape), (0, 4, 2))
        self.assertEqual(tuple(nm.shape), (0,))
        R, t, n, a, s, inl = frontend.two_view(
            torch.zeros(2, 8, 4, device=DEV), torch.ones(2, device=DEV),
            torch.zeros(2, 2, device=DEV), pairs0,
            torch.zeros(0, 4, 2, dtype=torch.int32, device=DEV),
            torch.zeros(0, dtype=torch.int32, device=DEV), want_inl=True)
        self.assertEqual(tuple(R.shape), (0, 3, 3))
        self.assertEqual(tuple(t.shape), (0, 3))
        self.assertEqual(tuple(n.shape), (0,))
        self.assertEqual(tuple(inl.shape), (0, 4))
        tr = backend.build_tracks(
            torch.zeros(2, 4, 4, device=DEV), pairs0,
            torch.zeros(0, 4, 2, dtype=torch.int32, device=DEV),
            torch.zeros(0, dtype=torch.int32, device=DEV),
            torch.zeros(0, 4, dtype=torch.uint8, device=DEV),
            torch.zeros(0, dtype=torch.uint8, device=DEV))
        self.assertEqual(tr.nt, 0)
        log = []
        c, Xg = backend.global_positioning(tr, 2, torch.empty(0, 3, device=DEV), log=log)
        self.assertEqual(tuple(c.shape), (2, 3))
        self.assertEqual(tuple(Xg.shape), (0, 3))
        R0 = torch.eye(3, device=DEV).repeat(2, 1, 1)
        intr = torch.ones(2, 2, device=DEV)
        ci = torch.zeros(2, dtype=torch.int32, device=DEV)
        pp = torch.zeros(2, 2, device=DEV)
        got = backend.bundle_adjust(tr, R0, c, intr, ci, pp, Xg, log=log)
        self.assertTrue(all(bool(torch.isfinite(x).all()) for x in got))
        self.assertEqual(len(log), 2)
        Rr, reg, err, nn = backend.rotation_averaging(
            0, np.empty((0, 2), np.int32), np.empty((0, 3, 3), np.float32), np.empty((0,), np.float32))
        self.assertEqual(nn, 0)
        self.assertEqual(Rr.shape, (0, 3, 3))
        self.assertEqual(reg.shape, (0,))
        self.assertEqual(err.shape, (0,))
        torch.cuda.synchronize()

    def test_select_pairs_topk_edges(self):
        self.assertEqual(tuple(frontend.select_pairs(torch.zeros(0, 0, device=DEV)).shape), (0, 2))
        self.assertEqual(tuple(frontend.select_pairs(torch.zeros(1, 1, device=DEV)).shape), (0, 2))
        V = torch.zeros(3, 3, dtype=torch.int32, device=DEV)
        pairs = frontend.select_pairs(V, k=24, always=10)
        self.assertEqual(tuple(pairs.shape), (0, 2))
        self.assertEqual(pairs.dtype, torch.int32)

    def test_invalid_focal_and_topk_rejected(self):
        desc = torch.zeros(2, 8, 128, dtype=torch.half, device=DEV)
        cnt = torch.zeros(2, dtype=torch.int32, device=DEV)
        pairs = torch.tensor([[0, 1]], dtype=torch.int32, device=DEV)
        with self.assertRaises(ValueError):
            frontend.vote(desc, cnt, k=0)
        with self.assertRaises(ValueError):
            frontend.vote(desc, cnt, k=9)
        with self.assertRaises(ValueError):
            frontend.match(desc, cnt, pairs, K=0)
        with self.assertRaises(ValueError):
            frontend.match(desc, cnt, pairs, K=9)
        m, nm = frontend.match(desc, cnt, pairs, K=8, M=4)
        kp = torch.zeros(2, 8, 4, device=DEV)
        pp = torch.zeros(2, 2, device=DEV)
        for foc in (torch.zeros(2, device=DEV), torch.full((2,), -1.0, device=DEV)):
            with self.assertRaises(ValueError):
                frontend.two_view(kp, foc, pp, pairs, m, nm)
        with self.assertRaises(ValueError):
            frontend.two_view(kp, torch.ones(2, device=DEV), pp, pairs, m, nm, fscale=0.0)
        with self.assertRaises(ValueError):
            frontend.two_view(kp, torch.ones(2, device=DEV), pp, pairs, m, nm, fsv=torch.zeros(2, device=DEV))

    def test_two_view_empty_pairs_needs_no_focal(self):
        kp = torch.zeros(2, 8, 4, device=DEV)
        pp = torch.zeros(2, 2, device=DEV)
        pairs = torch.empty(0, 2, dtype=torch.int32, device=DEV)
        m = torch.empty(0, 4, 2, dtype=torch.int32, device=DEV)
        nm = torch.empty(0, dtype=torch.int32, device=DEV)
        R, t, n, a, s, inl = frontend.two_view(
            kp, torch.empty(0, device=DEV), pp, pairs, m, nm, want_inl=True)
        self.assertEqual(tuple(R.shape), (0, 3, 3))
        self.assertEqual(tuple(t.shape), (0, 3))
        self.assertEqual(tuple(n.shape), (0,))
        self.assertEqual(tuple(inl.shape), (0, 4))

    def test_twoview_short_and_degenerate_write_zero_translation(self):
        # Exercise the kernel directly so the test covers the kernel, not only Python prefill.
        for n in (0, 16):
            K, M = 16, 16
            kp = torch.zeros(1, K, 4, device=DEV) if n == 16 else torch.rand(1, K, 4, device=DEV)
            foc = torch.ones(1, device=DEV)
            pp = torch.zeros(1, 2, device=DEV)
            pairs = torch.tensor([[0, 0]], dtype=torch.int32, device=DEV)
            match = torch.zeros(1, M, 2, dtype=torch.int32, device=DEV)
            nm = torch.tensor([n], dtype=torch.int32, device=DEV)
            R = torch.full((1, 3, 3), 7.0, device=DEV)
            t = torch.full((1, 3), 9.0, device=DEV)
            ninl = torch.full((1,), 4, dtype=torch.int32, device=DEV)
            ang = torch.ones(1, device=DEV)
            score = torch.ones(1, device=DEV)
            inl = torch.ones(1, M, dtype=torch.uint8, device=DEV)
            lib.call("fs_twoview", kp, foc, pp, pairs, match, nm, 1, K, M, 2.0, 2,
                     R, t, ninl, ang, score, inl, None, 1.0, None)
            torch.cuda.synchronize()
            np.testing.assert_array_equal(t.cpu().numpy(), np.zeros((1, 3), np.float32))
            np.testing.assert_array_equal(R.cpu().numpy(), np.eye(3, dtype=np.float32)[None])
            self.assertEqual(int(ninl.item()), 0)
            self.assertEqual(float(ang.item()), 0.0)
            self.assertEqual(float(score.item()), 0.0)
            self.assertEqual(int(inl.sum().item()), 0)

    def test_vote_tile_tail_and_arbitrary_k(self):
        # na=2 images (6 rows), k=3; the launch has 8 warps, two of which are a tail
        # that must not vote for a third image outside the A tile.
        k, na, nb, ia, ib, N = 3, 2, 4, 0, 4, 10
        stride = nb * k
        S = torch.zeros(na * k, stride, dtype=torch.half, device=DEV)
        S[:, 0] = 1.0
        cnt = torch.full((N,), k, dtype=torch.int32, device=DEV)
        V = torch.full((N, N), -100, dtype=torch.int32, device=DEV)
        lib.call("fs_vote", S, k, stride, na, nb, ia, ib, N, cnt, V, 0.8, 0.7)
        torch.cuda.synchronize()
        got = V.cpu()
        self.assertEqual(int(got[0, 4]), -100 + k)
        self.assertEqual(int(got[1, 4]), -100 + k)
        for i in range(N):
            for j in range(N):
                if (i, j) not in ((0, 4), (1, 4)):
                    self.assertEqual(int(got[i, j]), -100)

    def test_match_tail_and_capacity_canary(self):
        # K=3 exercises the non-multiple-of-four reduction tail.
        desc = torch.zeros(2, 3, 128, dtype=torch.half, device=DEV)
        desc[0, 0, 0] = 1.0
        desc[1, 0, 0] = 1.0
        cnt = torch.tensor([3, 3], dtype=torch.int32, device=DEV)
        pairs = torch.tensor([[0, 1]], dtype=torch.int32, device=DEV)
        m, nm = frontend.match(desc, cnt, pairs, K=3, M=2)
        torch.cuda.synchronize()
        self.assertEqual(int(nm[0]), 1)
        self.assertEqual(m[0, 0].cpu().tolist(), [0, 0])
        # Force capacity overflow with a direct kernel launch and a canary row.
        S = torch.zeros(1, 3, 3, dtype=torch.half, device=DEV)
        S[0, 0, 0] = 1.0
        best = torch.empty(3, dtype=torch.int32, device=DEV)
        col = torch.empty(3, dtype=torch.int32, device=DEV)
        backing = torch.full((2, 1, 2), -7, dtype=torch.int32, device=DEV)
        nm1 = torch.zeros(1, dtype=torch.int32, device=DEV)
        lib.call("fs_match", S, 3, 1, 0, pairs, cnt, best, col, backing[:1], nm1, 1, 0.8, 0.7)
        torch.cuda.synchronize()
        self.assertEqual(int(nm1[0]), 1)
        self.assertEqual(backing.reshape(-1)[2:].cpu().tolist(), [-7, -7])
        m0, nm0 = frontend.match(desc, cnt, pairs, K=3, M=0)
        self.assertEqual(int(nm0[0]), 0)
        self.assertEqual(tuple(m0.shape), (1, 0, 2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
