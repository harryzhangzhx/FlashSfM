"""Write a reconstruction as a COLMAP sparse model (cameras/images/points3D .bin + points3D.ply)."""

import os, struct, numpy as np


def rot2quat(R):
    R = R.astype(np.float64)
    K = np.empty((len(R), 4, 4))
    m = lambda i, j: R[:, i, j]
    K[:, 0, 0] = m(0, 0) - m(1, 1) - m(2, 2)
    K[:, 1, 1] = m(1, 1) - m(0, 0) - m(2, 2)
    K[:, 2, 2] = m(2, 2) - m(0, 0) - m(1, 1)
    K[:, 3, 3] = m(0, 0) + m(1, 1) + m(2, 2)
    K[:, 1, 0] = m(1, 0) + m(0, 1)
    K[:, 2, 0] = m(2, 0) + m(0, 2)
    K[:, 2, 1] = m(2, 1) + m(1, 2)
    K[:, 3, 0] = m(2, 1) - m(1, 2)
    K[:, 3, 1] = m(0, 2) - m(2, 0)
    K[:, 3, 2] = m(1, 0) - m(0, 1)
    w, v = np.linalg.eigh(K / 3)
    q = v[:, :, 3][:, [3, 0, 1, 2]]
    return q * np.where(q[:, :1] < 0, -1, 1)


def point_colors(res, rgb_of):
    """rgb_of(i) -> HxWx3 uint8. colour = the pixel in the first (any) observation"""
    tr = res.tracks
    first = tr.ptr[:-1].long()
    im = tr.img[first].cpu().numpy()
    xy = tr.xy[first].cpu().numpy()
    out = np.zeros((len(im), 3), np.uint8)
    for i in np.unique(im):
        a = rgb_of(i)
        k = im == i
        h, w = a.shape[:2]
        out[k] = a[np.clip(xy[k, 1].astype(int), 0, h - 1), np.clip(xy[k, 0].astype(int), 0, w - 1)]
    return out


def write_colmap(res, out, rgb=None):
    os.makedirs(out, exist_ok=True)
    R = res.R.cpu().numpy().astype(np.float64)
    c = res.c.cpu().numpy().astype(np.float64)
    t = -np.einsum("nij,nj->ni", R, c)
    q = rot2quat(R)
    X = res.X.cpu().numpy().astype(np.float64)
    pp = res.pp.cpu().numpy().astype(np.float64) if hasattr(res, "pp") else res.size / 2.0
    intr = res.fxy.cpu().numpy()
    ci = res.ci.cpu().numpy()
    reg = np.nonzero(res.reg)[0]
    rgb = np.full((len(X), 3), 128, np.uint8) if rgb is None else rgb
    # observations: which photo saw each point, and where; reprojection error from the same data
    tr = res.tracks
    oi = tr.img.cpu().numpy().astype(np.int64)
    oxy = tr.xy.cpu().numpy().astype(np.float64)
    ot = np.repeat(np.arange(len(X)), tr.len.cpu().numpy())
    k = np.asarray(res.reg)[oi]
    oi, oxy, ot = oi[k], oxy[k], ot[k]
    P = np.einsum("nij,nj->ni", R[oi], X[ot]) + t[oi]
    is_fisheye = getattr(res, "camera_model", None) == "OPENCV_FISHEYE"
    if is_fisheye:
        intr_fe = res.intr.cpu().numpy().astype(np.float64)
        gi = ci[oi]
        fx, fy = intr_fe[gi, 0], intr_fe[gi, 1]
        cx, cy = intr_fe[gi, 2], intr_fe[gi, 3]
        k1, k2, k3, k4 = intr_fe[gi, 4], intr_fe[gi, 5], intr_fe[gi, 6], intr_fe[gi, 7]
        rad = np.hypot(P[:, 0], P[:, 1])
        th = np.arctan2(rad, P[:, 2])
        t2 = th * th
        th_d = th * (1.0 + k1 * t2 + k2 * t2**2 + k3 * t2**3 + k4 * t2**4)
        scale = np.where(rad > 1e-8, th_d / np.maximum(rad, 1e-8), 1.0 / np.maximum(P[:, 2], 1e-8))
        proj = np.stack([fx * scale * P[:, 0] + cx, fy * scale * P[:, 1] + cy], axis=1)
        e = np.linalg.norm(proj - oxy, axis=1)
    else:
        p = P[:, :2] / P[:, 2:]
        dk = res.intr.cpu().numpy()[:, 1].astype(np.float64)
        e = np.linalg.norm(p * (1 + dk[ci[oi]] * (p * p).sum(1))[:, None] * intr[ci[oi]] + pp[oi] - oxy, axis=1)
    cnt = np.bincount(ot, minlength=len(X))
    err = np.bincount(ot, e, len(X)) / np.maximum(cnt, 1)
    o = np.argsort(oi, kind="stable")
    st = np.searchsorted(oi[o], np.arange(len(R) + 1))
    slot = np.empty(len(oi), np.int64)
    slot[o] = np.arange(len(oi)) - st[oi[o]]
    obs = np.zeros(len(oi), dtype=[("xy", "<f8", 2), ("p", "<i8")])
    obs["xy"] = oxy[o]
    obs["p"] = ot[o] + 1
    el = np.zeros(len(oi), dtype=[("i", "<i4"), ("s", "<i4")])
    el["i"] = oi + 1
    el["s"] = slot
    ep = np.r_[0, np.cumsum(cnt)]
    # one camera per distinct (size, intrinsics group): OPENCV_FISHEYE (5), SIMPLE_RADIAL (2), or PINHOLE (1)
    key = {}
    if is_fisheye:
        cam = [key.setdefault((*map(int, res.size[i]), int(ci[i])), len(key) + 1) for i in range(len(R))]
        with open(out + "/cameras.bin", "wb") as f:
            f.write(struct.pack("<Q", len(key)))
            for (w, h, g), k in key.items():
                f.write(struct.pack("<iiQQ8d", k, 5, w, h, *map(float, intr_fe[g, :8])))
    else:
        cam = [
            key.setdefault((*map(int, res.size[i]), int(ci[i]), *map(float, pp[i])), len(key) + 1) for i in range(len(R))
        ]
        with open(out + "/cameras.bin", "wb") as f:
            f.write(struct.pack("<Q", len(key)))
            for (w, h, g, px, py), k in key.items():
                f.write(
                    struct.pack("<iiQQ4d", k, 2, w, h, float(intr[g, 0]), px, py, float(dk[g]))
                    if dk[g]
                    else struct.pack("<iiQQ4d", k, 1, w, h, *map(float, intr[g]), px, py)
                )
    with open(out + "/images.bin", "wb") as f:
        f.write(struct.pack("<Q", len(reg)))
        for i in reg:
            p = obs[st[i] : st[i + 1]]
            f.write(struct.pack("<i7di", i + 1, *q[i], *t[i], cam[i]))
            f.write(res.names[i].encode() + b"\0")
            f.write(struct.pack("<Q", len(p)))
            f.write(p.tobytes())
    a = np.zeros(len(X), dtype=[("id", "<u8"), ("x", "<f8", 3), ("c", "u1", 3), ("e", "<f8"), ("n", "<u8")])
    a["id"] = np.arange(1, len(X) + 1)
    a["x"] = X
    a["c"] = rgb
    a["e"] = err
    a["n"] = cnt
    with open(out + "/points3D.bin", "wb") as f:
        f.write(struct.pack("<Q", len(X)))
        [f.write(a[j].tobytes() + el[ep[j] : ep[j + 1]].tobytes()) for j in range(len(X))]
    v = np.zeros(len(X), dtype=[("p", "<f4", 3), ("n", "<f4", 3), ("c", "u1", 3)])
    v["p"] = X
    v["c"] = rgb
    with open(out + "/points3D.ply", "wb") as f:
        f.write(
            (
                "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(X)
                + "".join("property float %s\n" % s for s in ("x", "y", "z", "nx", "ny", "nz"))
                + "".join("property uchar %s\n" % s for s in ("red", "green", "blue"))
                + "end_header\n"
            ).encode()
        )
        f.write(v.tobytes())
