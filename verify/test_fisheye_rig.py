"""GPU verification for OPENCV_FISHEYE + rigid multi-camera rig bundle adjustment and COLMAP export.

Usage:
    python verify/test_fisheye_rig.py
"""

from __future__ import annotations

import math
import struct
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flashsfm import backend as B
from flashsfm.export import write_colmap
from flashsfm.fisheye import (
    BACK_TO_BACK_REL,
    bundle_adjust_fisheye,
    stats_fisheye,
    triangulate_fisheye,
)


def _synth_rig_tracks(num_frames: int, num_cams: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    R_rig_gt = np.zeros((num_frames, 3, 3), dtype=np.float32)
    c_rig_gt = np.zeros((num_frames, 3), dtype=np.float32)
    for f in range(num_frames):
        th = 2.0 * math.pi * f / num_frames
        c_rig_gt[f] = [2.5 * math.cos(th), 0.15 * math.sin(2.0 * th), 2.5 * math.sin(th)]
        yaw = th + 0.3
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(0.1 * math.sin(th)), math.sin(0.1 * math.sin(th))
        Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float32)
        R_rig_gt[f] = Rx @ Ry

    if num_cams == 2:
        ang = math.radians(1.8)
        dR = np.array(
            [[1.0, 0.0, 0.0], [0.0, math.cos(ang), -math.sin(ang)], [0.0, math.sin(ang), math.cos(ang)]],
            dtype=np.float32,
        )
        R_rel_gt = np.stack([np.eye(3, dtype=np.float32), dR @ BACK_TO_BACK_REL], axis=0)
        t_rel_gt = np.array([[0.0, 0.0, 0.0], [0.01, -0.005, 0.02]], dtype=np.float32)
        intr_gt = np.array(
            [
                [560.0, 560.5, 962.0, 958.0, 0.05, -0.02, 0.004, -0.001],
                [558.0, 558.5, 956.0, 963.0, 0.04, -0.018, 0.003, -0.001],
            ],
            dtype=np.float32,
        )
    else:
        R_rel_gt = np.eye(3, dtype=np.float32)[None]
        t_rel_gt = np.zeros((1, 3), dtype=np.float32)
        intr_gt = np.array([[560.0, 560.5, 962.0, 958.0, 0.05, -0.02, 0.004, -0.001]], dtype=np.float32)

    dirs = rng.normal(size=(320, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    X_gt = (dirs * rng.uniform(6.0, 12.0, size=(320, 1))).astype(np.float32)

    rig_frame = np.tile(np.arange(num_frames, dtype=np.int32), num_cams)
    rig_cam = np.repeat(np.arange(num_cams, dtype=np.int32), num_frames)
    ci = rig_cam.copy()
    num_imgs = num_frames * num_cams

    obs_img, obs_xy, obs_len = [], [], []
    for X in X_gt:
        t_imgs, t_xys = [], []
        for im in range(num_imgs):
            rf, rc = rig_frame[im], rig_cam[im]
            p = R_rel_gt[rc] @ (R_rig_gt[rf] @ (X - c_rig_gt[rf])) + t_rel_gt[rc]
            r = math.hypot(p[0], p[1])
            th = math.atan2(r, p[2])
            if th > math.radians(92.0) or r < 1e-6:
                continue
            fx, fy, cx, cy, k1, k2, k3, k4 = intr_gt[rc]
            t2 = th * th
            th_d = th * (1.0 + k1 * t2 + k2 * t2**2 + k3 * t2**3 + k4 * t2**4)
            u = fx * (th_d / r) * p[0] + cx
            v = fy * (th_d / r) * p[1] + cy
            if 0.0 <= u < 1920.0 and 0.0 <= v < 1920.0:
                t_imgs.append(im)
                t_xys.append([u, v])
        if len(t_imgs) >= 4:
            obs_img.extend(t_imgs)
            obs_xy.extend(t_xys)
            obs_len.append(len(t_imgs))

    tr = B.Tracks(
        torch.tensor(obs_img, device="cuda", dtype=torch.int32),
        torch.tensor(obs_xy, device="cuda", dtype=torch.float32),
        torch.tensor(obs_len, device="cuda", dtype=torch.int32),
    )
    return tr, R_rig_gt, c_rig_gt, R_rel_gt, t_rel_gt, intr_gt, rig_frame, rig_cam, ci, rng


def test_dual_fisheye_rig_ba() -> None:
    tr, R_rig_gt, c_rig_gt, R_rel_gt, _, intr_gt, rf, rc, ci, rng = _synth_rig_tracks(16, 2)
    rf_t = torch.from_numpy(rf).cuda()
    rc_t = torch.from_numpy(rc).cuda()
    ci_t = torch.from_numpy(ci).cuda()

    R_rig_p = torch.from_numpy(R_rig_gt.copy()).cuda()
    c_rig_p = torch.from_numpy(c_rig_gt + rng.normal(0.0, 0.05, c_rig_gt.shape).astype(np.float32)).cuda()
    R_rel_p = torch.from_numpy(np.stack([np.eye(3, dtype=np.float32), BACK_TO_BACK_REL], axis=0)).cuda()
    t_rel_p = torch.zeros(2, 3, device="cuda")
    intr_p = torch.tensor(
        [
            [520.0, 520.0, 960.0, 960.0, 0.0, 0.0, 0.0, 0.0],
            [520.0, 520.0, 960.0, 960.0, 0.0, 0.0, 0.0, 0.0],
        ],
        device="cuda",
    )

    X_tri = triangulate_fisheye(tr, R_rig_p, c_rig_p, R_rel_p, t_rel_p, intr_p, rf_t, rc_t, ci_t, scale=8.0)
    R_rig_o, c_rig_o, R_rel_o, t_rel_o, intr_o, X_o = bundle_adjust_fisheye(
        tr, R_rig_p, c_rig_p, R_rel_p, t_rel_p, intr_p, rf_t, rc_t, ci_t, X_tri,
        iters=20, scale=4.0, tol=1e-6, lam=1e-5,
        fix_rel_R=False, fix_rel_t=False, fix_pp=False, fix_k12=False, fix_k34=False,
        k34_prior=0.0, rel_t_prior=0.0, aspect_prior=0.0,
    )
    _, _, _, err = stats_fisheye(tr, R_rig_o, c_rig_o, R_rel_o, t_rel_o, intr_o, rf_t, rc_t, ci_t, X_o, 10.0)
    mean_err = float(err.mean().item())
    rel_ang_err = math.degrees(
        math.acos(np.clip((np.trace(R_rel_o[1].cpu().numpy().T @ R_rel_gt[1]) - 1.0) * 0.5, -1.0, 1.0))
    )
    intr_diff = np.abs(intr_o[0].cpu().numpy() - intr_gt[0])
    assert mean_err < 0.01, f"dual-rig BA mean_err too high: {mean_err}"
    assert rel_ang_err < 0.1, f"dual-rig R_rel error too high: {rel_ang_err} deg"
    assert intr_diff[0] < 0.1 and intr_diff[4] < 1e-3, f"intrinsics mismatch: {intr_diff}"

    # Verify COLMAP OPENCV_FISHEYE (model ID 5) export round-trip.
    R_im = torch.bmm(R_rel_o[rc_t.long()], R_rig_o[rf_t.long()])
    c_im = c_rig_o[rf_t.long()] - torch.einsum("nji,nj->ni", R_im, t_rel_o[rc_t.long()])
    N = len(rf)
    res = NS(
        camera_model="OPENCV_FISHEYE",
        R=R_im,
        c=c_im,
        intr=intr_o,
        fxy=intr_o[:, :2].contiguous(),
        ci=ci_t,
        pp=intr_o[ci_t.long(), 2:4].contiguous(),
        X=X_o,
        tracks=tr,
        reg=np.ones(N, dtype=bool),
        names=[f"cam{rc[i]}/f_{rf[i]:05d}.jpg" for i in range(N)],
        size=np.full((N, 2), 1920, dtype=np.int32),
    )
    with tempfile.TemporaryDirectory() as td:
        write_colmap(res, td)
        with open(Path(td) / "cameras.bin", "rb") as f:
            (nc,) = struct.unpack("<Q", f.read(8))
            assert nc == 2
            for _ in range(nc):
                _, mid, w, h = struct.unpack("<iiQQ", f.read(24))
                assert mid == 5 and w == 1920 and h == 1920
                params = struct.unpack("<8d", f.read(64))
                assert all(math.isfinite(v) for v in params)
        with open(Path(td) / "images.bin", "rb") as f:
            (ni,) = struct.unpack("<Q", f.read(8))
            assert ni == N
    print(f"PASS dual_fisheye_rig_ba: err={mean_err:.5f} px, rel_R={rel_ang_err:.4f} deg, fx={intr_o[0, 0].item():.3f}")


def test_single_fisheye_ba() -> None:
    tr, R_rig_gt, c_rig_gt, R_rel_gt, _, intr_gt, rf, rc, ci, rng = _synth_rig_tracks(24, 1, seed=7)
    rf_t = torch.from_numpy(rf).cuda()
    rc_t = torch.from_numpy(rc).cuda()
    ci_t = torch.from_numpy(ci).cuda()

    R_rig_p = torch.from_numpy(R_rig_gt.copy()).cuda()
    c_rig_p = torch.from_numpy(c_rig_gt + rng.normal(0.0, 0.05, c_rig_gt.shape).astype(np.float32)).cuda()
    R_rel_p = torch.from_numpy(R_rel_gt.copy()).cuda()
    t_rel_p = torch.zeros(1, 3, device="cuda")
    intr_p = torch.tensor([[520.0, 520.0, 960.0, 960.0, 0.0, 0.0, 0.0, 0.0]], device="cuda")

    X_tri = triangulate_fisheye(tr, R_rig_p, c_rig_p, R_rel_p, t_rel_p, intr_p, rf_t, rc_t, ci_t, scale=8.0)
    R_rig_o, c_rig_o, R_rel_o, t_rel_o, intr_o, X_o = bundle_adjust_fisheye(
        tr, R_rig_p, c_rig_p, R_rel_p, t_rel_p, intr_p, rf_t, rc_t, ci_t, X_tri,
        iters=30, scale=4.0, tol=1e-7, lam=1e-4,
        fix_rel_R=True, fix_rel_t=True, fix_pp=False, fix_k12=False, fix_k34=False,
        k34_prior=0.0, rel_t_prior=0.0, aspect_prior=0.0,
    )
    _, _, _, err = stats_fisheye(tr, R_rig_o, c_rig_o, R_rel_o, t_rel_o, intr_o, rf_t, rc_t, ci_t, X_o, 10.0)
    valid = err < 1e6
    assert int(valid.sum().item()) == tr.nt, f"dropped tracks: {tr.nt - int(valid.sum().item())}"
    mean_err = float(err[valid].mean().item())
    med_err = float(err[valid].median().item())
    intr_diff = np.abs(intr_o[0].cpu().numpy() - intr_gt[0])
    assert med_err < 0.005 and mean_err < 0.01, f"single-fisheye BA err too high: med={med_err} mean={mean_err}"
    assert intr_diff[0] < 0.2 and intr_diff[4] < 2e-3, f"single-fisheye intrinsics mismatch: {intr_diff}"
    print(f"PASS single_fisheye_ba: med={med_err:.5f} px, mean={mean_err:.5f} px, fx={intr_o[0, 0].item():.3f}")


if __name__ == "__main__":
    test_dual_fisheye_rig_ba()
    test_single_fisheye_ba()
