"""OpenCV fisheye (OPENCV_FISHEYE) and rigid multi-camera rig SfM pipeline.

Extends FlashSfM to wide-FoV (>180 deg) fisheye lenses and synchronized rigid
multi-lens rigs (e.g. dual-fisheye 360 cameras) while reusing the GPU SIFT,
matching, rotation averaging, LUD, and global positioning backend:

    RigImages (+ optional masks) -> GPU SIFT -> mask filter -> vote + temporal pairs
      -> spherical 5-point RANSAC on unit rays (fs_twoview_rays)
      -> automatic focal + rigid relative extrinsic (R_rel) discovery
      -> rig-frame rotation averaging + LUD + baseline ratios + global positioning
      -> chunked Tensor-Core OPENCV_FISHEYE + rigid rig bundle adjustment
      -> standard COLMAP OPENCV_FISHEYE (model ID 5) export
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace as NS

import numpy as np
import torch

from . import backend as B
from . import frontend as F
from .frontend import Timer
from .io import _dims, _read, list_images
from .lib import call

DEV = "cuda"

FISHEYE_INTR_DIM = 8
FISHEYE_W_STRIDE = 60
FISHEYE_VI_STRIDE = 15
DEFAULT_CHUNK_TRACKS = 4096
MASK_KEEP_THRESHOLD = 128

# Default focal length search span (f / width) for equidistant fisheye (~140..220 deg FoV).
FOCAL_RATIO_MIN = 0.22
FOCAL_RATIO_MAX = 0.44
FOCAL_GRID_COARSE = 18
FOCAL_GRID_FINE = 9

# Standard back-to-back dual-fisheye initial relative rotation (180 deg around Y:
# cam0 looks +Z, cam1 looks -Z, both share +Y down).
BACK_TO_BACK_REL = np.diag([-1.0, 1.0, -1.0]).astype(np.float32)
UP_DOWN_REL = np.diag([1.0, -1.0, -1.0]).astype(np.float32)

FISHEYE_CFG = dict(
    K=8192,
    KM=3072,
    KW=4096,
    nbr=24,
    always=12,
    temporal_offsets=(1, 2, 3, 5),
    cross_offsets=(-2, -1, 0, 1, 2),
    world=4.0,
    minv=6,
    thr=2.5,
    hyps=2,
    min_inl=18,
    gp_q=100,
    gp_iters=30,
    scales=(32.0, 8.0, 2.0),
    peak=0.004,
    it0=10,
    it1=10,
    itf=12,
    tol0=1e-2,
    tol1=3e-3,
    tolf=1e-3,
    lam=1e-6,
    fixr=2,
    ba_scale=2.0,
    lud=True,
    ratio=True,
    focal=None,
    rel_init=None,
    opt_rel_t=True,
    opt_pp=True,
    k34_prior=1e-2,
    rel_t_prior=1e-1,
    aspect_prior=1e3,
    verbose=0,
    sync=True,
)


def _svd_so3(M: np.ndarray) -> np.ndarray:
    """Project a 3x3 matrix onto SO(3) via SVD."""
    u, _, vt = np.linalg.svd(M.astype(np.float64))
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, 2] *= -1.0
        r = u @ vt
    return r.astype(np.float32)


def _rot_axis_angle(R: np.ndarray) -> tuple[np.ndarray, float]:
    """Axis-angle vector (radians) and magnitude of a 3x3 rotation matrix."""
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    s = float(np.linalg.norm(v)) * 0.5
    c = float(np.trace(R) - 1.0) * 0.5
    ang = math.atan2(s, c)
    if s < 1e-8:
        return np.zeros(3, dtype=np.float64), 0.0
    return (v / (2.0 * s)) * ang, ang


class RigImages:
    """Multi-lens rig image loader (cam0/, cam1/, ...) with optional binary masks.

    Decodes JPEGs at half size when longest side >= ``limit`` (default 2500 ->
    3840px dual-fisheye decodes at 1920px via fast DCT scaling) and stores
    ``orig_size`` so exported intrinsics and 2D observations are rescaled back
    to original full-resolution pixel coordinates.
    """

    def __init__(
        self,
        images_dir: str,
        *,
        lenses: tuple[str, ...] | None = None,
        masks_dir: str | None = None,
        limit: int = 2500,
    ) -> None:
        if lenses is None:
            found = sorted(
                d for d in os.listdir(images_dir) if os.path.isdir(os.path.join(images_dir, d))
            )
            lenses = tuple(found) if found else ("",)
        self.lenses = lenses
        self.num_cams = len(lenses)

        names: list[str] = []
        paths: list[str] = []
        mask_paths: list[str | None] = []
        rig_frame: list[int] = []
        rig_cam: list[int] = []

        if lenses == ("",):
            files = list_images(images_dir)
            for idx, fname in enumerate(files):
                names.append(fname)
                paths.append(os.path.join(images_dir, fname))
                stem = os.path.splitext(fname)[0]
                mp = os.path.join(masks_dir, f"{stem}.png") if masks_dir else None
                mask_paths.append(mp if (mp and os.path.exists(mp)) else None)
                rig_frame.append(idx)
                rig_cam.append(0)
            self.num_frames = len(files)
        else:
            per_lens = [
                {os.path.splitext(f)[0]: f for f in list_images(os.path.join(images_dir, lens))}
                for lens in lenses
            ]
            common_stems = sorted(set.intersection(*(set(d.keys()) for d in per_lens)))
            self.num_frames = len(common_stems)
            for cam_idx, lens in enumerate(lenses):
                for f_idx, stem in enumerate(common_stems):
                    fname = per_lens[cam_idx][stem]
                    names.append(f"{lens}/{fname}")
                    paths.append(os.path.join(images_dir, lens, fname))
                    mp = os.path.join(masks_dir, lens, f"{stem}.png") if masks_dir else None
                    mask_paths.append(mp if (mp and os.path.exists(mp)) else None)
                    rig_frame.append(f_idx)
                    rig_cam.append(cam_idx)

        self.names = names
        self.paths = paths
        self.mask_paths = mask_paths
        self.rig_frame = np.asarray(rig_frame, dtype=np.int32)
        self.rig_cam = np.asarray(rig_cam, dtype=np.int32)
        self.ci = self.rig_cam.copy()

        pool = ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 8))
        self.orig_size = np.array(list(pool.map(_dims, paths)), dtype=np.int32)
        self.half = bool(
            self.orig_size.max() >= limit
            and all(p.lower().endswith((".jpg", ".jpeg")) for p in paths)
        )
        self.size = ((self.orig_size + 1) // 2) if self.half else self.orig_size.copy()
        self.W = int(self.size[:, 0].max())
        self.H = int(self.size[:, 1].max())
        self.buf = torch.empty(len(names), self.H, self.W, dtype=torch.uint8, pin_memory=True)
        arr = self.buf.numpy()

        def _load_gray(i: int) -> None:
            w, h = self.size[i]
            arr[i, :h, :w] = _read(paths[i], True, self.size[i] if self.half else None)[..., 0]

        self._pool = pool
        self.fut = [pool.submit(_load_gray, i) for i in range(len(names))]

        self.masks: torch.Tensor | None = None
        if any(mp is not None for mp in mask_paths):
            import cv2

            m_buf = np.full((len(names), self.H, self.W), 255, dtype=np.uint8)

            def _load_mask(i: int) -> None:
                mp = mask_paths[i]
                if mp is None:
                    return
                m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
                if m is None:
                    return
                w, h = int(self.size[i, 0]), int(self.size[i, 1])
                if m.shape[1] != w or m.shape[0] != h:
                    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                m_buf[i, :h, :w] = m

            list(pool.map(_load_mask, range(len(names))))
            self.masks = torch.from_numpy(m_buf)

    def gray(self, a: int, b: int) -> torch.Tensor:
        for f in self.fut[:b]:
            f.result()
        return self.buf[a:b].to(DEV, non_blocking=True)

    def wait(self, i: int | None = None) -> "RigImages":
        for f in self.fut if i is None else self.fut[:i]:
            f.result()
        if i is None and self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None
        return self

    def rgb(self, i: int) -> np.ndarray:
        """Read full-resolution HxWx3 uint8 RGB for image ``i`` (for export.point_colors)."""
        return _read(self.paths[i], False)


def filter_masked_keypoints(
    kp: torch.Tensor,
    desc: torch.Tensor,
    cnt: torch.Tensor,
    masks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Drop SIFT keypoints falling on masked-out pixels (mask < 128) and compact."""
    N, K, _ = kp.shape
    m_gpu = masks.to(DEV, non_blocking=True)
    hm, wm = m_gpu.shape[1], m_gpu.shape[2]
    xs = kp[..., 0].long().clamp(0, wm - 1)
    ys = kp[..., 1].long().clamp(0, hm - 1)
    im_idx = torch.arange(N, device=DEV)[:, None].expand(N, K)
    valid = (torch.arange(K, device=DEV)[None, :] < cnt[:, None]) & (
        m_gpu[im_idx, ys, xs] >= MASK_KEEP_THRESHOLD
    )
    # Sort valid keypoints to front while keeping original coarse-to-fine order.
    order = torch.argsort(valid.int(), dim=1, descending=True, stable=True)
    kp_out = torch.gather(kp, 1, order[..., None].expand(-1, -1, 4)).contiguous()
    desc_out = torch.gather(desc, 1, order[..., None].expand(-1, -1, 128)).contiguous()
    new_cnt = valid.sum(dim=1).int().contiguous()
    kp_out = kp_out * (torch.arange(K, device=DEV)[None, :, None] < new_cnt[:, None, None])
    return kp_out, desc_out, new_cnt


def unproject_fisheye(kp: torch.Tensor, intr: torch.Tensor, ci: torch.Tensor) -> torch.Tensor:
    """Batch-unproject SIFT keypoints [N, K, 4] into unit bearing rays [N, K, 4]."""
    N, K = kp.shape[0], kp.shape[1]
    rays = torch.empty(N, K, 4, device=DEV, dtype=torch.float32)
    call("fs_fisheye_unproject", kp, intr.contiguous(), ci.contiguous(), N, K, rays)
    return rays


def two_view_rays(
    rays: torch.Tensor,
    pairs: torch.Tensor,
    m: torch.Tensor,
    nm: torch.Tensor,
    ang_thr: float,
    hyps: int = 2,
    sel: torch.Tensor | None = None,
    want_inl: bool = True,
):
    """Spherical 5-point RANSAC + GN on pre-unprojected 3D unit rays."""
    P = pairs.shape[0] if sel is None else sel.shape[0]
    K, M = rays.shape[1], m.shape[1]
    R = torch.empty(P, 3, 3, device=DEV)
    t = torch.empty(P, 3, device=DEV)
    n = torch.empty(P, dtype=torch.int32, device=DEV)
    a = torch.empty(P, device=DEV)
    s = torch.empty(P, device=DEV)
    inl = torch.empty(P, M, dtype=torch.uint8, device=DEV) if want_inl else None
    call("fs_twoview_rays", rays, pairs, m, nm, P, K, M, float(ang_thr), hyps, R, t, n, a, s, inl, sel)
    return R, t, n, a, s, inl


def select_rig_pairs(
    V: torch.Tensor,
    rig_frame: np.ndarray,
    rig_cam: np.ndarray,
    *,
    nbr: int,
    minv: int,
    always: int,
    temporal_offsets: tuple[int, ...],
    cross_offsets: tuple[int, ...],
) -> torch.Tensor:
    """Combine visual-vocab loop pairs with temporal same-lens and cross-lens neighbors."""
    N = V.shape[0]
    base = F.select_pairs(V, nbr, minv, always)
    adj = torch.zeros(N, N, dtype=torch.bool, device=DEV)
    adj[base[:, 0].long(), base[:, 1].long()] = True

    # Build (cam, frame) -> image index lookup.
    lookup: dict[tuple[int, int], int] = {
        (int(rig_cam[i]), int(rig_frame[i])): i for i in range(N)
    }
    n_cams = int(rig_cam.max()) + 1
    n_frames = int(rig_frame.max()) + 1
    extra_a: list[int] = []
    extra_b: list[int] = []
    for c in range(n_cams):
        for f in range(n_frames):
            i = lookup.get((c, f))
            if i is None:
                continue
            for dt in temporal_offsets:
                j = lookup.get((c, f + dt))
                if j is not None:
                    extra_a.append(min(i, j))
                    extra_b.append(max(i, j))
    if n_cams > 1:
        for f in range(n_frames):
            i0 = lookup.get((0, f))
            if i0 is None:
                continue
            for c in range(1, n_cams):
                for dt in cross_offsets:
                    j = lookup.get((c, f + dt))
                    if j is not None:
                        extra_a.append(min(i0, j))
                        extra_b.append(max(i0, j))
    if extra_a:
        ea = torch.tensor(extra_a, device=DEV, dtype=torch.long)
        eb = torch.tensor(extra_b, device=DEV, dtype=torch.long)
        adj[ea, eb] = True
    return torch.triu(adj | adj.t(), 1).nonzero().int().contiguous()


def estimate_fisheye_focal(
    kp: torch.Tensor,
    size: np.ndarray,
    ci: torch.Tensor,
    rig_frame: np.ndarray,
    rig_cam: np.ndarray,
    pairs: torch.Tensor,
    m: torch.Tensor,
    nm: torch.Tensor,
    thr_px: float,
) -> float:
    """1-D equidistant fisheye focal search via batched spherical 5-point RANSAC."""
    w_base = float(size[:, 0].max())
    h_base = float(size[:, 1].max())
    p_np = pairs.cpu().numpy()
    same_cam = rig_cam[p_np[:, 0]] == rig_cam[p_np[:, 1]]
    df = np.abs(rig_frame[p_np[:, 0]] - rig_frame[p_np[:, 1]])
    wide_mask = torch.from_numpy(same_cam & (df >= 2)).to(DEV)
    if int((torch.where(wide_mask, nm, torch.zeros_like(nm)) >= 30).sum().item()) >= 16:
        cand_mask = wide_mask
    else:
        cand_mask = torch.from_numpy(same_cam).to(DEV)
    nm_same = torch.where(cand_mask, nm, torch.zeros_like(nm))
    order = torch.argsort(nm_same, descending=True)
    top = min(256, int((nm_same >= 30).sum().item()))
    if top < 8:
        top = min(64, len(pairs))
    q = order[torch.linspace(0, top - 1, min(96, top), device=DEV).long()].int().contiguous()
    G = int(ci.max().item()) + 1

    def _score(f_val: float) -> float:
        intr = torch.zeros(G, FISHEYE_INTR_DIM, device=DEV)
        intr[:, 0] = f_val
        intr[:, 1] = f_val
        intr[:, 2] = w_base * 0.5
        intr[:, 3] = h_base * 0.5
        rays = unproject_fisheye(kp, intr, ci)
        sc = two_view_rays(rays, pairs, m, nm, thr_px / f_val, hyps=1, sel=q, want_inl=False)[4]
        return float((sc / nm[q].clamp(min=1)).sum().item())

    grid = np.geomspace(w_base * FOCAL_RATIO_MIN, w_base * FOCAL_RATIO_MAX, FOCAL_GRID_COARSE)
    scores = [_score(float(f)) for f in grid]
    best_i = int(np.argmax(scores))
    lo = grid[max(0, best_i - 1)]
    hi = grid[min(len(grid) - 1, best_i + 1)]
    fine = np.geomspace(lo, hi, FOCAL_GRID_FINE)
    fine_scores = [_score(float(f)) for f in fine]
    return float(fine[int(np.argmax(fine_scores))])


def estimate_rel_rotations(
    n_cams: int,
    rig_frame: np.ndarray,
    rig_cam: np.ndarray,
    pairs: np.ndarray,
    Rr: np.ndarray,
    ok: np.ndarray,
    ninl: np.ndarray,
    rel_init: np.ndarray | None = None,
) -> np.ndarray:
    """Discover rigid sensor-to-reference rotations R_rel[s] (cam0 -> cam_s).

    Combines cross-lens/same-lens triangles (exact whenever cam0 and cam_s share
    loop-closure matches) with hand-eye rotation axes (R_rel R0_ij = R1_ij R_rel),
    falling back to ``rel_init`` or standard back-to-back 180-deg geometry.
    """
    R_rel = np.repeat(np.eye(3, dtype=np.float32)[None], n_cams, axis=0)
    if n_cams <= 1:
        return R_rel
    if rel_init is not None:
        R_rel[:] = np.asarray(rel_init, dtype=np.float32)

    # Index verified same-lens pairs by (cam, f_a, f_b) -> (R_ba, weight).
    same_map: dict[tuple[int, int, int], tuple[np.ndarray, float]] = {}
    cross_edges: list[tuple[int, int, int, int, np.ndarray, float]] = []
    for idx in np.flatnonzero(ok):
        a, b = int(pairs[idx, 0]), int(pairs[idx, 1])
        ca, cb = int(rig_cam[a]), int(rig_cam[b])
        fa, fb = int(rig_frame[a]), int(rig_frame[b])
        w = float(min(ninl[idx], 300))
        R_ba = Rr[idx]
        if ca == cb:
            same_map[(ca, fa, fb)] = (R_ba, w)
            same_map[(ca, fb, fa)] = (R_ba.T, w)
        else:
            cross_edges.append((ca, fa, cb, fb, R_ba, w))

    for s in range(1, n_cams):
        # 1. Cross-lens triangles: (cam0[fa], cam_s[fb]) + (cam0[fa], cam0[fb]) -> R_rel[s].
        cands: list[tuple[np.ndarray, float]] = []
        for ca, fa, cb, fb, R_ba, w_cross in cross_edges:
            if ca == 0 and cb == s:
                if fa == fb:
                    cands.append((R_ba, w_cross))
                elif (0, fa, fb) in same_map:
                    R0_ba, w0 = same_map[(0, fa, fb)]
                    cands.append((R_ba @ R0_ba.T, min(w_cross, w0)))
            elif ca == s and cb == 0:
                if fa == fb:
                    cands.append((R_ba.T, w_cross))
                elif (0, fa, fb) in same_map:
                    R0_ba, w0 = same_map[(0, fa, fb)]
                    cands.append((R_ba.T @ R0_ba, min(w_cross, w0)))

        if len(cands) >= 3:
            # Robust consensus over triangle votes (pick candidate with highest inlier weight within 8 deg).
            Rs = np.stack([c[0] for c in cands], axis=0)
            ws = np.array([c[1] for c in cands], dtype=np.float64)
            best_score = -1.0
            best_R = Rs[0]
            cos_thr = math.cos(math.radians(8.0))
            for k in range(len(Rs)):
                tr = np.einsum("ij,nij->n", Rs[k], Rs)
                agree = (tr - 1.0) * 0.5 > cos_thr
                score = float(ws[agree].sum())
                if score > best_score:
                    best_score = score
                    best_R = _svd_so3(np.einsum("n,nij->ij", ws[agree], Rs[agree]))
            R_rel[s] = best_R
            continue

        if rel_init is not None:
            continue

        # 2. Hand-eye SVD from simultaneous same-lens rotations: w_s = R_rel @ w_0.
        H = np.zeros((3, 3), dtype=np.float64)
        n_he = 0
        for (c, fa, fb), (R0, w0) in same_map.items():
            if c != 0 or fa >= fb:
                continue
            hit = same_map.get((s, fa, fb))
            if hit is None:
                continue
            R1, w1 = hit
            ax0, ang0 = _rot_axis_angle(R0)
            ax1, ang1 = _rot_axis_angle(R1)
            if ang0 > math.radians(3.0) and abs(ang0 - ang1) < math.radians(3.0):
                H += min(w0, w1) * np.outer(ax1, ax0)
                n_he += 1
        if n_he >= 5 and np.linalg.matrix_rank(H, tol=1e-2) >= 2:
            R_rel[s] = _svd_so3(H)
        else:
            R_rel[s] = BACK_TO_BACK_REL.copy()
    return R_rel


def refine_rel_rotations(
    R_rig: np.ndarray,
    R_rel: np.ndarray,
    rig_frame: np.ndarray,
    rig_cam: np.ndarray,
    pairs: np.ndarray,
    Rr: np.ndarray,
    ok: np.ndarray,
    ninl: np.ndarray,
) -> np.ndarray:
    """Refine R_rel[s] from all cross-lens verified pairs given global R_rig."""
    n_cams = R_rel.shape[0]
    if n_cams <= 1:
        return R_rel
    out = R_rel.copy()
    cos_thr = math.cos(math.radians(8.0))
    for s in range(1, n_cams):
        acc = np.zeros((3, 3), dtype=np.float64)
        cnt = 0
        for idx in np.flatnonzero(ok):
            a, b = int(pairs[idx, 0]), int(pairs[idx, 1])
            ca, cb = int(rig_cam[a]), int(rig_cam[b])
            fa, fb = int(rig_frame[a]), int(rig_frame[b])
            w = float(min(ninl[idx], 300))
            cand = None
            if ca == 0 and cb == s:
                cand = Rr[idx] @ R_rig[fa] @ R_rig[fb].T
            elif ca == s and cb == 0:
                cand = Rr[idx].T @ R_rig[fb] @ R_rig[fa].T
            if cand is None:
                continue
            if (float(np.trace(cand.T @ out[s])) - 1.0) * 0.5 > cos_thr:
                acc += w * cand
                cnt += 1
        if cnt >= 3:
            out[s] = _svd_so3(acc)
    return out


def baseline_ratios_rays(
    rays: torch.Tensor,
    pairs: torch.Tensor,
    m: torch.Tensor,
    inl: torch.Tensor,
    R: torch.Tensor,
    t: torch.Tensor,
    w: torch.Tensor,
    x0: torch.Tensor,
    per: int = 64,
    irls: int = 2,
    cg: int = 10,
    sig: float = 0.05,
    w3: float = 0.1,
    anchor: float = 1e-6,
):
    """Exact spherical-ray equivalent of backend.baseline_ratios (no pinhole division)."""
    N, K = rays.shape[:2]
    P = m.shape[0]
    ok = inl.bool() & (w > 0)[:, None]
    ok &= ok.cumsum(1) <= per
    e, q = ok.nonzero(as_tuple=True)
    if e.numel() == 0:
        return x0.clone(), torch.zeros(P, device=DEV, dtype=torch.long)
    a = m[e, q].long()
    i, j = pairs[e, 0].long(), pairs[e, 1].long()
    ri = rays[i, a[:, 0], :3]
    rj = rays[j, a[:, 1], :3]
    di = torch.einsum("nab,nb->na", R[e], ri)
    dj = rj
    v = t[e]
    g, vi, vj = (di * dj).sum(1), (v * di).sum(1), (v * dj).sum(1)
    s2 = (torch.linalg.cross(di, dj) ** 2).sum(1).clamp(min=1e-9)
    zj, zi = (vj - g * vi) / s2, (g * vj - vi) / s2
    k = (zj > 0) & (zi > 0) & (s2 > 0.01**2)
    if not k.any():
        return x0.clone(), torch.zeros(P, device=DEV, dtype=torch.long)
    e, s2, a, i, j = e[k], s2[k], a[k], i[k], j[k]
    E = torch.cat([e, e])
    n = torch.cat([i * K + a[:, 0], j * K + a[:, 1]])
    l = torch.cat([zi[k], zj[k]]).log()
    b = (s2 / w3**2).clamp(max=1).repeat(2)
    _, n = torch.unique(n, return_inverse=True)
    nn = int(n.max()) + 1
    add = lambda size, idx, val: torch.zeros(size, device=DEV).index_add_(0, idx, val)
    x = x0.clone()
    r = None
    pi, pj = pairs[:, 0].long(), pairs[:, 1].long()
    for it in range(irls):
        h = b if it == 0 else b / torch.sqrt(r * r + sig**2)
        d = add(nn, n, h).clamp(min=1e-12)
        he = add(P, E, h)
        mu = anchor * (he + he.mean()) + 1e-6
        prec = he + mu
        A = lambda y: prec * y - add(P, E, h * (add(nn, n, h * y[E]) / d)[n])
        res = add(P, E, h * ((add(nn, n, h * (x[E] + l)) / d)[n] - l)) - he * x - mu * (x - x0)
        if it < 2:
            q_w = h / d[n].sqrt() / 2.0
            G_sp = torch.sparse_coo_tensor(
                torch.stack([torch.cat([pi[E], pj[E]]), torch.cat([n, n])]),
                torch.cat([q_w, q_w]),
                (N, nn),
            ).coalesce()
            Q_mat = (G_sp @ G_sp.t()).to_dense() if N > 700 else B._gram(G_sp, N, nn)
            S_mat = (
                torch.zeros(N * N, device=DEV)
                .index_add_(
                    0,
                    torch.cat([pi * N + pi, pj * N + pj, pi * N + pj, pj * N + pi]),
                    (prec / 4.0).repeat(4),
                )
                .view(N, N)
                - Q_mat
            )
            S_mat.diagonal().add_(1e-5 * S_mat.diagonal().mean() + 1e-9)
            Li, bad = torch.linalg.cholesky_ex(S_mat)
            Li = None if int(bad) else torch.cholesky_inverse(Li)

        def _precond(y):
            z_out = y / prec
            if Li is not None:
                u = Li @ (add(N, pi, y) + add(N, pj, y)) / 4.0
                z_out = z_out + u[pi] + u[pj]
            return z_out

        z = _precond(res)
        p_ = z
        rz = (res * z).sum()
        stop = 1e-8 * rz + 1e-12
        for _ in range(cg):
            Ap = A(p_)
            al = torch.where(rz > stop, rz / (p_ * Ap).sum().clamp(min=1e-20), 0.0)
            x = x + al * p_
            res = res - al * Ap
            z = _precond(res)
            rn = (res * z).sum()
            p_ = z + torch.where(rz > stop, rn / rz.clamp(min=1e-20), 0.0) * p_
            rz = rn
        D = add(nn, n, h * (x[E] + l)) / d
        r = x[E] + l - D[n]
    return torch.where(x.isfinite(), x, x0).clamp(x0 - 5, x0 + 5), torch.bincount(e, minlength=P)


def triangulate_fisheye(
    tr,
    R_rig: torch.Tensor,
    c_rig: torch.Tensor,
    R_rel: torch.Tensor,
    t_rel: torch.Tensor,
    intr: torch.Tensor,
    rig_frame: torch.Tensor,
    rig_cam: torch.Tensor,
    ci: torch.Tensor,
    *,
    scale: float = 2.0,
    iters: int = 6,
    X: torch.Tensor | None = None,
) -> torch.Tensor:
    init = X is None
    X_out = torch.zeros(tr.nt, 3, device=DEV) if init else X.clone()
    M, S_cnt, G = R_rig.shape[0], R_rel.shape[0], intr.shape[0]
    call(
        "fs_triangulate_fisheye",
        tr.ptr, tr.img, tr.xy,
        R_rig, c_rig, R_rel, t_rel, intr,
        rig_frame, rig_cam, ci,
        tr.nt, M, S_cnt, G, float(scale), iters, int(init), X_out,
    )
    return X_out


def stats_fisheye(
    tr,
    R_rig: torch.Tensor,
    c_rig: torch.Tensor,
    R_rel: torch.Tensor,
    t_rel: torch.Tensor,
    intr: torch.Tensor,
    rig_frame: torch.Tensor,
    rig_cam: torch.Tensor,
    ci: torch.Tensor,
    X: torch.Tensor,
    thr: float,
):
    k = torch.empty(tr.no, dtype=torch.uint8, device=DEV)
    ln = torch.empty(tr.nt, dtype=torch.int32, device=DEV)
    a = torch.empty(tr.nt, device=DEV)
    e = torch.empty(tr.nt, device=DEV)
    M, S_cnt, G = R_rig.shape[0], R_rel.shape[0], intr.shape[0]
    call(
        "fs_stats_fisheye",
        tr.ptr, tr.img, tr.xy,
        R_rig, c_rig, R_rel, t_rel, intr,
        rig_frame, rig_cam, ci,
        X, tr.nt, M, S_cnt, G, float(thr), k, ln, a, e,
    )
    return k, ln, a, e


def bundle_adjust_fisheye(
    tr,
    R_rig: torch.Tensor,
    c_rig: torch.Tensor,
    R_rel: torch.Tensor,
    t_rel: torch.Tensor,
    intr: torch.Tensor,
    rig_frame: torch.Tensor,
    rig_cam: torch.Tensor,
    ci: torch.Tensor,
    X: torch.Tensor,
    *,
    iters: int = 10,
    scale: float = 2.0,
    tol: float = 1e-3,
    lam: float = 1e-5,
    fix_R: bool = False,
    fix_rel_R: bool = False,
    fix_rel_t: bool = True,
    fix_f: bool = False,
    fix_pp: bool = True,
    fix_k12: bool = False,
    fix_k34: bool = True,
    k34_prior: float = 1e-2,
    rel_t_prior: float = 1e-1,
    aspect_prior: float = 1e3,
    chunk_tracks: int = DEFAULT_CHUNK_TRACKS,
    log: list | None = None,
):
    """Chunked Tensor-Core Schur-complement LM BA for OPENCV_FISHEYE + rigid rig."""
    M, S_cnt, G = R_rig.shape[0], R_rel.shape[0], intr.shape[0]
    rel_base = 6 * M
    intr_base = rel_base + 6 * (S_cnt - 1)
    n = intr_base + FISHEYE_INTR_DIM * G
    nt = tr.nt

    bufs = [
        [
            torch.empty(n, n, device=DEV),
            torch.empty(n, device=DEV),
            torch.empty(n, device=DEV),
            torch.empty(tr.no, FISHEYE_W_STRIDE, device=DEV),
            torch.empty(nt, FISHEYE_VI_STRIDE, device=DEV),
        ]
        for _ in range(2)
    ]
    c_sz = min(chunk_tracks, max(1, nt))
    Z_buf = torch.empty(n * 3 * c_sz, device=DEV)
    cost = torch.zeros(1, dtype=torch.float64, device=DEV)

    fixed_list: list[int] = []
    if fix_R:
        fixed_list.extend((torch.arange(M, device=DEV)[:, None] * 6 + torch.arange(3, device=DEV)).reshape(-1).tolist())
    for s in range(1, S_cnt):
        base = rel_base + (s - 1) * 6
        if fix_rel_R:
            fixed_list.extend([base + 0, base + 1, base + 2])
        if fix_rel_t:
            fixed_list.extend([base + 3, base + 4, base + 5])
    for g in range(G):
        base = intr_base + g * FISHEYE_INTR_DIM
        if fix_f:
            fixed_list.extend([base + 0, base + 1])
        if fix_pp:
            fixed_list.extend([base + 2, base + 3])
        if fix_k12:
            fixed_list.extend([base + 4, base + 5])
        if fix_k34:
            fixed_list.extend([base + 6, base + 7])
    fixed = torch.tensor(fixed_list, device=DEV, dtype=torch.long) if fixed_list else None

    st = (R_rig, c_rig, R_rel, t_rel, intr, X)
    best, acc, cur, hist = None, st, 0, []

    for it in range(iters + 1):
        S_mat, rhs, diag, Wo, Vi = bufs[1 - cur]
        call(
            "fs_ba_fisheye_u",
            tr.ptr, tr.img, tr.xy,
            st[0], st[1], st[2], st[3], st[4],
            rig_frame, rig_cam, ci,
            st[5], nt, M, S_cnt, G, n, float(lam), float(scale),
            S_mat, rhs, diag, Wo, Vi, cost,
        )
        for t0 in range(0, nt, c_sz):
            clen = min(c_sz, nt - t0)
            Zv = Z_buf[: n * 3 * clen].view(n, 3 * clen)
            call(
                "fs_ba_fisheye_z",
                tr.ptr, tr.img, rig_frame, rig_cam, ci, Wo, Vi,
                M, S_cnt, n, t0, clen, Zv,
            )
            S_mat.addmm_(Zv, Zv.t(), alpha=-1.0)

        e = float(cost.item())

        # Weak regularization on aspect (log fx == log fy), k3/k4, and rel translation.
        for g in range(G):
            b = intr_base + g * FISHEYE_INTR_DIM
            if aspect_prior > 0 and not fix_f:
                diff = float((st[4][g, 0] / st[4][g, 1]).log().item())
                w_a = float(aspect_prior)
                e += w_a * diff * diff
                S_mat[b, b] += w_a
                S_mat[b + 1, b + 1] += w_a
                S_mat[b + 1, b] -= w_a
                diag[b] += w_a
                diag[b + 1] += w_a
                rhs[b] -= w_a * diff
                rhs[b + 1] += w_a * diff
            if k34_prior > 0 and not fix_k34:
                for off in (6, 7):
                    kv = float(st[4][g, off].item())
                    e += k34_prior * kv * kv
                    S_mat[b + off, b + off] += k34_prior
                    diag[b + off] += k34_prior
                    rhs[b + off] -= k34_prior * kv
        if rel_t_prior > 0 and not fix_rel_t:
            for s in range(1, S_cnt):
                b = rel_base + (s - 1) * 6 + 3
                for k_i in range(3):
                    tv = float(st[3][s, k_i].item())
                    e += rel_t_prior * tv * tv
                    S_mat[b + k_i, b + k_i] += rel_t_prior
                    diag[b + k_i] += rel_t_prior
                    rhs[b + k_i] -= rel_t_prior * tv

        if best is None or e < best:
            done = best is not None and (best - e) < tol * best
            hist.append(e)
            best, acc, cur = e, st, 1 - cur
            lam = max(lam / 5.0, 1e-8)
            if done:
                break
        else:
            lam = min(lam * 10.0, 1e3)
        if it == iters:
            break

        S_mat, rhs, diag, Wo, Vi = bufs[cur]
        if fixed is not None:
            S_mat[fixed, :] = 0.0
            S_mat[:, fixed] = 0.0
            S_mat[fixed, fixed] = 1.0
            rhs[fixed] = 0.0
            diag[fixed] = 1.0

        dx, info = B.solve(S_mat, rhs, diag, lam)
        if int(info) != 0 or not bool(torch.isfinite(dx).all().item()):
            lam = min(lam * 10.0, 1e3)
            continue
        dx = dx.contiguous()
        s2 = [torch.empty_like(a) for a in acc]
        call(
            "fs_ba_fisheye_update",
            tr.ptr, tr.img, rig_frame, rig_cam, ci,
            nt, M, S_cnt, G, dx, Wo, Vi,
            *acc, *s2,
        )
        if not all(bool(torch.isfinite(t).all().item()) for t in s2):
            lam = min(lam * 10.0, 1e3)
            continue
        st = tuple(s2)

    if log is not None:
        log.append((it, (best / max(1, tr.no)) ** 0.5, [round(x / max(1, tr.no), 3) for x in hist]))
    return acc


def run_fisheye(images: RigImages, **kw):
    """Run full GPU fisheye / rigid multi-camera rig SfM and return standard NS result."""
    C = NS(**{**FISHEYE_CFG, **kw})
    T = Timer(C.sync)
    T.start()
    log: dict = {}

    N = len(images.names)
    M = int(images.num_frames)
    S_cnt = int(images.num_cams)
    rig_frame_np = images.rig_frame
    rig_cam_np = images.rig_cam
    ci_np = images.ci
    G = int(ci_np.max()) + 1

    rig_frame = torch.from_numpy(rig_frame_np).to(DEV)
    rig_cam = torch.from_numpy(rig_cam_np).to(DEV)
    ci = torch.from_numpy(ci_np).to(DEV)

    # 1. GPU SIFT + binary mask filtering.
    kp, desc, cnt = F.extract(images, C.K, peak=C.peak)
    if images.masks is not None:
        kp, desc, cnt = filter_masked_keypoints(kp, desc, cnt, images.masks)
    T.lap("sift")

    # 2. Preemptive vocabulary voting + temporal/cross-lens pairs + matching.
    V = F.vote(desc, cnt)
    pairs = select_rig_pairs(
        V, rig_frame_np, rig_cam_np,
        nbr=C.nbr, minv=C.minv, always=C.always,
        temporal_offsets=C.temporal_offsets,
        cross_offsets=C.cross_offsets,
    )
    T.lap("vote")
    m, nm = F.match(desc, cnt, pairs, C.KM)
    T.lap("match")

    # 3. Initial equidistant fisheye focal length f0.
    work_scale = 0.5 if images.half else 1.0
    thr_work = C.thr * work_scale
    f0 = float(C.focal) * work_scale if C.focal is not None else estimate_fisheye_focal(
        kp, images.size, ci, rig_frame_np, rig_cam_np, pairs, m, nm, thr_work
    )
    intr = torch.zeros(G, FISHEYE_INTR_DIM, device=DEV)
    for g in range(G):
        mask_g = ci_np == g
        w_g = float(np.median(images.size[mask_g, 0]))
        h_g = float(np.median(images.size[mask_g, 1]))
        intr[g, 0] = f0
        intr[g, 1] = f0
        intr[g, 2] = w_g * 0.5
        intr[g, 3] = h_g * 0.5
    T.lap("focal")

    # 4. Spherical two-view geometry on unit rays.
    rays = unproject_fisheye(kp, intr, ci)
    Rr, tr_, ni, ang, sc, inl = two_view_rays(rays, pairs, m, nm, thr_work / f0, C.hyps)
    T.lap("twoview")

    p_np = pairs.cpu().numpy()
    ni_np = ni.cpu().numpy()
    nm_np = nm.clamp(min=1).cpu().numpy()
    ok = (ni_np >= C.min_inl) & (ni_np / nm_np > 0.20)
    Rr_np = Rr.cpu().numpy()

    # 5. Discover rigid sensor extrinsics R_rel[0..S-1] and run rig-frame rotation averaging.
    R_rel_np = estimate_rel_rotations(S_cnt, rig_frame_np, rig_cam_np, p_np, Rr_np, ok, ni_np, C.rel_init)

    fa = rig_frame_np[p_np[:, 0]]
    fb = rig_frame_np[p_np[:, 1]]
    ca = rig_cam_np[p_np[:, 0]]
    cb = rig_cam_np[p_np[:, 1]]
    inter_frame = fa != fb
    rig_pairs_np = np.stack([fa[inter_frame], fb[inter_frame]], axis=1).astype(np.int32)
    RA = B.rotation_averaging_gpu if M > 400 else B.rotation_averaging

    def _lift_and_rotavg(rel_mat: np.ndarray):
        # R_rig_ba = R_rel[cb]^T @ R_ba @ R_rel[ca]
        R_lifted = np.einsum(
            "nji,njk,nkl->nil", rel_mat[cb[inter_frame]], Rr_np[inter_frame], rel_mat[ca[inter_frame]]
        ).astype(np.float32)
        wr = np.where(ok[inter_frame], np.minimum(ni_np[inter_frame], 1000) / 1000.0, 0.0).astype(np.float32)
        R_m, reg_m, err_m, nreg_m = RA(M, rig_pairs_np, R_lifted, wr)
        wr2 = np.where(err_m <= 5.0, wr, 0.0).astype(np.float32)
        R_m, reg_m, err_m, nreg_m = RA(M, rig_pairs_np, R_lifted, wr2)
        return R_m, reg_m, err_m, nreg_m

    R_rig_np, reg_rig, err_rig, nreg_rig = _lift_and_rotavg(R_rel_np)
    if S_cnt > 1:
        R_rel_np = refine_rel_rotations(R_rig_np, R_rel_np, rig_frame_np, rig_cam_np, p_np, Rr_np, ok, ni_np)
        R_rig_np, reg_rig, err_rig, nreg_rig = _lift_and_rotavg(R_rel_np)
    T.lap("rotavg")

    # Mark inlier pairs consistent with global rig rotations (both inter-frame and same-frame cross-lens).
    use_pair = np.zeros(len(p_np), dtype=bool)
    use_pair[inter_frame] = ok[inter_frame] & (err_rig < 5.0)
    if S_cnt > 1:
        same_f = (~inter_frame) & ok
        for idx in np.flatnonzero(same_f):
            a, b = int(p_np[idx, 0]), int(p_np[idx, 1])
            expected = R_rel_np[rig_cam_np[b]] @ R_rel_np[rig_cam_np[a]].T
            cos_err = (float(np.trace(expected.T @ Rr_np[idx])) - 1.0) * 0.5
            if cos_err > math.cos(math.radians(8.0)):
                use_pair[idx] = True

    R_rig = torch.from_numpy(R_rig_np).to(DEV)
    R_rel = torch.from_numpy(R_rel_np).to(DEV)
    t_rel = torch.zeros(S_cnt, 3, device=DEV)
    rg_rig = torch.from_numpy(reg_rig).to(DEV)

    # 6. Build image-level tracks across all lenses (cross-lens tracks naturally tie cam0 & cam1!).
    tr = B.build_tracks(kp, pairs, m, nm, inl, torch.from_numpy(use_pair.astype(np.uint8)).to(DEV))
    T.lap("tracks")
    t3 = B.subset(tr, tr.len >= 3)
    sparse_burst = t3.nt < 3000 and tr.nt > t3.nt
    min_tr_len = 2 if sparse_burst else 3
    ba_seed_tr = tr if sparse_burst else t3
    sub = B.subset(ba_seed_tr, B.pick_subset(ba_seed_tr, N, C.gp_q))

    def _norm(c_t, *xs):
        mu = c_t[rg_rig].median(0)[0]
        s_val = (c_t[rg_rig] - mu).norm(dim=1).median().clamp(min=1e-6)
        return [(a - mu) / s_val for a in (c_t, *xs)]

    # 7. Rig-level LUD + baseline ratios + global positioning.
    inter_t = torch.from_numpy(inter_frame).to(DEV)
    rig_pairs_t = torch.from_numpy(rig_pairs_np).to(DEV)
    cb_inter = rig_cam[pairs[inter_t, 1].long()].long()
    t_rig_lifted = torch.einsum("nji,nj->ni", R_rel[cb_inter], tr_[inter_t])
    w_inter = (
        torch.from_numpy((use_pair[inter_frame] * np.minimum(ni_np[inter_frame], 300) / 300.0).astype(np.float32)).to(DEV)
        * (ang[inter_t] / 0.05).clamp(0.02, 1.0)
    )
    c_rig = B.lud_positions(M, rig_pairs_t, R_rig, t_rig_lifted, w_inter, rg_rig)
    if C.ratio:
        u_rig = c_rig[rig_pairs_t[:, 0].long()] - c_rig[rig_pairs_t[:, 1].long()]
        x0 = u_rig.norm(dim=1).clamp(min=1e-6).log()
        x_full = torch.zeros(len(pairs), device=DEV)
        x_full[inter_t] = x0
        w_full = torch.zeros(len(pairs), device=DEV)
        w_full[inter_t] = w_inter
        x_br, nb = baseline_ratios_rays(rays, pairs, m, inl, Rr, tr_, w_full, x_full)
        c_rig = B.scaled_positions(
            M, rig_pairs_t, R_rig, t_rig_lifted,
            w_inter * torch.where(nb[inter_t] >= 8, 1.0, 1e-3), rg_rig, x_br[inter_t].exp()
        )
    (c_rig,) = _norm(c_rig)
    c_rig = c_rig.contiguous()
    T.lap("lud")

    if C.gp_iters:
        sub_im = sub.img.long()
        sub_rf = rig_frame[sub_im]
        sub_rc = rig_cam[sub_im]
        # Unproject sub track pixels using current intr -> world-frame rays.
        sub_kp = torch.cat([sub.xy, torch.ones(sub.no, 2, device=DEV)], dim=1)[:, None, :]
        sub_rays = unproject_fisheye(sub_kp, intr, ci[sub_im])[:, 0, :3]
        R_tot_sub = torch.bmm(R_rel[sub_rc], R_rig[sub_rf])
        v_world = torch.einsum("nji,nj->ni", R_tot_sub, sub_rays)
        sub_rig_tr = B.Tracks(sub_rf.int(), sub.xy, sub.len)
        X_init = triangulate_fisheye(sub, R_rig, c_rig, R_rel, t_rel, intr, rig_frame, rig_cam, ci, scale=32.0)
        c_rig, _ = B.global_positioning(sub_rig_tr, M, v_world, C.gp_iters, c0=c_rig, X0=X_init)
        (c_rig,) = _norm(c_rig)
        c_rig = c_rig.contiguous()
    T.lap("gp")

    # 8. Coarse-to-fine OPENCV_FISHEYE + rigid rig bundle adjustment.
    bl: list = []
    X = triangulate_fisheye(sub, R_rig, c_rig, R_rel, t_rel, intr, rig_frame, rig_cam, ci, scale=C.scales[0])
    for i, sc_ in enumerate(C.scales):
        R_rig, c_rig, R_rel, t_rel, intr, X = bundle_adjust_fisheye(
            sub, R_rig, c_rig, R_rel, t_rel, intr, rig_frame, rig_cam, ci, X,
            iters=C.it0, scale=sc_, tol=C.tol0, lam=1e-4,
            fix_R=(i < C.fixr),
            fix_rel_R=(i == 0),
            fix_rel_t=True,
            fix_pp=True,
            fix_k12=(i == 0),
            fix_k34=True,
            aspect_prior=C.aspect_prior,
            log=bl,
        )
    T.lap("ba0")

    # Full-track BA pass 1: unlock cx, cy, k1..k4, and rigid (R_rel, t_rel).
    min_ang_deg = 2.0 if sparse_burst else 1.0
    X = triangulate_fisheye(ba_seed_tr, R_rig, c_rig, R_rel, t_rel, intr, rig_frame, rig_cam, ci, scale=4.0 * work_scale)
    k_keep, _ln, ca, _e = stats_fisheye(
        ba_seed_tr, R_rig, c_rig, R_rel, t_rel, intr, rig_frame, rig_cam, ci, X, 6.0 * work_scale
    )
    full, X = ba_seed_tr.filter(k_keep, ca < math.cos(math.radians(min_ang_deg)), min_tr_len, X)
    X = X.contiguous()
    R_rig, c_rig, R_rel, t_rel, intr, X = bundle_adjust_fisheye(
        full, R_rig, c_rig, R_rel, t_rel, intr, rig_frame, rig_cam, ci, X,
        iters=C.it1, scale=C.ba_scale * work_scale, tol=C.tol1, lam=C.lam,
        fix_rel_R=False, fix_rel_t=(not C.opt_rel_t),
        fix_pp=(not C.opt_pp), fix_k12=False, fix_k34=False,
        k34_prior=C.k34_prior, rel_t_prior=C.rel_t_prior, aspect_prior=C.aspect_prior,
        log=bl,
    )
    T.lap("ba1")

    # Full-track BA pass 2: tighter 3 px (full-res) filter + 1 px (full-res) Cauchy polish.
    k_keep, _ln, ca, e_px = stats_fisheye(
        full, R_rig, c_rig, R_rel, t_rel, intr, rig_frame, rig_cam, ci, X, 3.0 * work_scale
    )
    full, X = full.filter(k_keep, ca < math.cos(math.radians(min_ang_deg)), min_tr_len, X)
    X = X.contiguous()
    R_rig, c_rig, R_rel, t_rel, intr, X = bundle_adjust_fisheye(
        full, R_rig, c_rig, R_rel, t_rel, intr, rig_frame, rig_cam, ci, X,
        iters=C.itf, scale=1.0 * work_scale, tol=C.tolf, lam=C.lam,
        fix_rel_R=False, fix_rel_t=(not C.opt_rel_t),
        fix_pp=(not C.opt_pp), fix_k12=False, fix_k34=False,
        k34_prior=C.k34_prior, rel_t_prior=C.rel_t_prior, aspect_prior=C.aspect_prior,
        log=bl,
    )
    T.lap("ba2")

    # Final stats & world scale.
    _, _, _, final_err = stats_fisheye(
        full, R_rig, c_rig, R_rel, t_rel, intr, rig_frame, rig_cam, ci, X, 3.0 * work_scale
    )
    mean_err_work = float(final_err[final_err < 1e8].mean().item()) if full.nt else 999.0

    c_rig = c_rig * C.world
    t_rel = t_rel * C.world
    X = X * C.world

    # Expand rigid rig poses to per-image (R_im, c_im):
    #   R_im = R_rel[s] @ R_rig[f]
    #   c_im = c_rig[f] - R_im^T @ t_rel[s]
    R_im = torch.bmm(R_rel[rig_cam.long()], R_rig[rig_frame.long()])
    c_im = c_rig[rig_frame.long()] - torch.einsum("nji,nj->ni", R_im, t_rel[rig_cam.long()])

    # Rescale intrinsics and 2D track pixels back to full orig_size if decoded at half resolution.
    intr_export = intr.clone()
    tracks_export = full
    scale_factor = 1.0
    if images.half:
        sx = images.orig_size[:, 0].astype(np.float64) / np.maximum(images.size[:, 0], 1)
        sy = images.orig_size[:, 1].astype(np.float64) / np.maximum(images.size[:, 1], 1)
        for g in range(G):
            mg = ci_np == g
            rx = float(np.median(sx[mg]))
            ry = float(np.median(sy[mg]))
            intr_export[g, 0] *= rx
            intr_export[g, 1] *= ry
            intr_export[g, 2] *= rx
            intr_export[g, 3] *= ry
        scale_xy = torch.tensor(np.stack([sx, sy], axis=1), device=DEV, dtype=torch.float32)
        tracks_export = B.Tracks(full.img, full.xy * scale_xy[full.img.long()], full.len, full.node)
        scale_factor = float(np.median(sx))

    nobs = torch.bincount(full.img.long(), minlength=N).cpu().numpy()
    reg_im = reg_rig[rig_frame_np] & (nobs >= 10)
    log.update(
        pairs=len(p_np),
        used=int(use_pair.sum()),
        tracks=tr.nt,
        full=(full.nt, full.no),
        nreg_rig=int(reg_rig.sum()),
        nreg_im=int(reg_im.sum()),
        mean_err_px=round(mean_err_work * scale_factor, 3),
        f0=round(f0 * scale_factor, 1),
        ba=bl,
    )

    return NS(
        camera_model="OPENCV_FISHEYE",
        R=R_im,
        c=c_im,
        intr=intr_export,
        fxy=intr_export[:, :2].contiguous(),
        ci=ci,
        pp=intr_export[ci.long(), 2:4].contiguous(),
        X=X,
        tracks=tracks_export,
        reg=reg_im,
        names=images.names,
        T=T.t,
        log=log,
        size=images.orig_size,
        rig_R=R_rig,
        rig_c=c_rig,
        rel_R=R_rel,
        rel_t=t_rel,
        rig_frame=rig_frame,
        rig_cam=rig_cam,
    )
