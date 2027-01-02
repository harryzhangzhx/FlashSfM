// Finite-difference verification for OPENCV_FISHEYE + rigid rig math in csrc/fisheye.h.
// Compile with: g++ -O2 -std=c++17 -I/usr/local/cuda/include -Icsrc verify/test_fisheye_math.cpp -o /tmp/test_fe && /tmp/test_fe
#include <cmath>
#include <cstdio>
#include <cstdlib>

#ifdef FLASHSFM_CPU_TEST
#define __host__
#define __device__
#define __forceinline__ inline
struct float2 { float x, y; };
#endif
#include "mat.h"
#include "fisheye.h"

static bool check_close(const char *label, float got, float want, float atol = 2e-3f, float rtol = 2e-3f) {
  float err = std::fabs(got - want);
  float tol = atol + rtol * std::fabs(want);
  if (err > tol) {
    std::fprintf(stderr, "FAIL %s: got=%.6f want=%.6f err=%.6f tol=%.6f\n", label, got, want, err, tol);
    return false;
  }
  return true;
}

int main() {
  const M3 R_rig = orthonormal(rodrigues({0.3f, -0.5f, 0.2f}));
  const V3 c_rig = {1.2f, -0.7f, 0.4f};
  // Back-to-back tilted sensor extrinsic with non-zero translation offset.
  const M3 R_rel = orthonormal(mul(rodrigues({0.04f, -0.03f, 0.02f}), M3{{-1, 0, 0, 0, 1, 0, 0, 0, -1}}));
  const V3 t_rel = {0.015f, -0.008f, 0.022f};
  const float intr[8] = {1120.f, 1125.f, 1915.f, 1924.f, 0.06f, -0.025f, 0.008f, -0.002f};
  const float2 xy = {2100.f, 1750.f};

  // Test 4 regimes in camera frame: near optical axis, mid-angle, exact 90 deg (pz=0), past 180 deg (pz<0).
  const V3 cam_pts[4] = {
      {1e-5f, -2e-5f, 3.0f},
      {1.5f, -1.1f, 2.2f},
      {2.5f, -1.4f, 0.0f},
      {2.4f, 1.3f, -0.45f},
  };
  const char *names[4] = {"axis", "mid45", "exact90", "past180"};
  const M3 R_tot = mul(R_rel, R_rig);

  bool all_ok = true;
  for (int tc = 0; tc < 4; tc++) {
    // Invert p = R_rel * R_rig * (X - c_rig) + t_rel -> X = c_rig + R_tot^T * (p - t_rel)
    const V3 X = c_rig + tmul(R_tot, cam_pts[tc] - t_rel);
    FisheyeObs o0;
    fisheye_ba_obs(R_rig, c_rig, R_rel, t_rel, intr, xy, X, 4.f, o0);
    if (!o0.ok) {
      std::fprintf(stderr, "FAIL %s: expected ok=true\n", names[tc]);
      return 1;
    }

    // 1. Round-trip unproject(project(p)) == unit(p)
    const float u = o0.r[0] + xy.x, v = o0.r[1] + xy.y;
    V3 ray;
    if (!fisheye_unproject(u, v, intr, ray)) {
      std::fprintf(stderr, "FAIL %s: unproject failed\n", names[tc]);
      return 1;
    }
    const V3 want_ray = unit(cam_pts[tc]);
    all_ok &= check_close("unproj.x", ray.x, want_ray.x, 1e-5f, 1e-5f);
    all_ok &= check_close("unproj.y", ray.y, want_ray.y, 1e-5f, 1e-5f);
    all_ok &= check_close("unproj.z", ray.z, want_ray.z, 1e-5f, 1e-5f);

    // 2. Central finite differences on X (Jp)
    const float eps = 1e-3f;
    for (int j = 0; j < 3; j++) {
      V3 Xp = X, Xm = X;
      (&Xp.x)[j] += eps;
      (&Xm.x)[j] -= eps;
      FisheyeObs op, om;
      fisheye_ba_obs(R_rig, c_rig, R_rel, t_rel, intr, xy, Xp, 4.f, op);
      fisheye_ba_obs(R_rig, c_rig, R_rel, t_rel, intr, xy, Xm, 4.f, om);
      for (int i = 0; i < 2; i++) {
        all_ok &= check_close("Jp", o0.Jp[i][j], (op.r[i] - om.r[i]) / (2.f * eps), 2e-2f, 5e-3f);
      }
    }

    // 3. Central finite differences on R_rig and c_rig (Jrig)
    const float eps_r = 1e-3f;
    for (int j = 0; j < 3; j++) {
      V3 wp = {0, 0, 0}, wm = {0, 0, 0};
      (&wp.x)[j] = eps_r;
      (&wm.x)[j] = -eps_r;
      FisheyeObs op, om;
      fisheye_ba_obs(mul(rodrigues(wp), R_rig), c_rig, R_rel, t_rel, intr, xy, X, 4.f, op);
      fisheye_ba_obs(mul(rodrigues(wm), R_rig), c_rig, R_rel, t_rel, intr, xy, X, 4.f, om);
      for (int i = 0; i < 2; i++) {
        all_ok &= check_close("Jrig_w", o0.Jrig[i][j], (op.r[i] - om.r[i]) / (2.f * eps_r), 5e-2f, 5e-3f);
      }
      V3 cp = c_rig, cm = c_rig;
      (&cp.x)[j] += eps;
      (&cm.x)[j] -= eps;
      fisheye_ba_obs(R_rig, cp, R_rel, t_rel, intr, xy, X, 4.f, op);
      fisheye_ba_obs(R_rig, cm, R_rel, t_rel, intr, xy, X, 4.f, om);
      for (int i = 0; i < 2; i++) {
        all_ok &= check_close("Jrig_c", o0.Jrig[i][3 + j], (op.r[i] - om.r[i]) / (2.f * eps), 2e-2f, 5e-3f);
      }
    }

    // 4. Central finite differences on R_rel and t_rel (Jrel)
    for (int j = 0; j < 3; j++) {
      V3 wp = {0, 0, 0}, wm = {0, 0, 0};
      (&wp.x)[j] = eps_r;
      (&wm.x)[j] = -eps_r;
      FisheyeObs op, om;
      fisheye_ba_obs(R_rig, c_rig, mul(rodrigues(wp), R_rel), t_rel, intr, xy, X, 4.f, op);
      fisheye_ba_obs(R_rig, c_rig, mul(rodrigues(wm), R_rel), t_rel, intr, xy, X, 4.f, om);
      for (int i = 0; i < 2; i++) {
        all_ok &= check_close("Jrel_w", o0.Jrel[i][j], (op.r[i] - om.r[i]) / (2.f * eps_r), 5e-2f, 5e-3f);
      }
      V3 tp = t_rel, tm = t_rel;
      (&tp.x)[j] += eps;
      (&tm.x)[j] -= eps;
      fisheye_ba_obs(R_rig, c_rig, R_rel, tp, intr, xy, X, 4.f, op);
      fisheye_ba_obs(R_rig, c_rig, R_rel, tm, intr, xy, X, 4.f, om);
      for (int i = 0; i < 2; i++) {
        all_ok &= check_close("Jrel_t", o0.Jrel[i][3 + j], (op.r[i] - om.r[i]) / (2.f * eps), 2e-2f, 5e-3f);
      }
    }

    // 5. Central finite differences on intrinsics [log_fx, log_fy, cx, cy, k1, k2, k3, k4] (Ji)
    const float eps_i[8] = {1e-3f, 1e-3f, 1e-2f, 1e-2f, 1e-3f, 1e-3f, 5e-4f, 2e-4f};
    for (int j = 0; j < 8; j++) {
      float ip[8], im[8];
      for (int k = 0; k < 8; k++) {
        ip[k] = im[k] = intr[k];
      }
      if (j < 2) {
        ip[j] = intr[j] * std::exp(eps_i[j]);
        im[j] = intr[j] * std::exp(-eps_i[j]);
      } else {
        ip[j] += eps_i[j];
        im[j] -= eps_i[j];
      }
      FisheyeObs op, om;
      fisheye_ba_obs(R_rig, c_rig, R_rel, t_rel, ip, xy, X, 4.f, op);
      fisheye_ba_obs(R_rig, c_rig, R_rel, t_rel, im, xy, X, 4.f, om);
      if (!op.ok || !om.ok) {
        std::fprintf(stderr, "FAIL %s Ji[%d]: perturbed point invalid\n", names[tc], j);
        return 1;
      }
      for (int i = 0; i < 2; i++) {
        all_ok &= check_close("Ji", o0.Ji[i][j], (op.r[i] - om.r[i]) / (2.f * eps_i[j]), 5e-2f, 5e-3f);
      }
    }
    std::printf("PASS %s: proj=(%.2f, %.2f) ray_err=%.2e\n", names[tc], u, v,
                std::sqrt((ray.x - want_ray.x) * (ray.x - want_ray.x) + (ray.y - want_ray.y) * (ray.y - want_ray.y) +
                          (ray.z - want_ray.z) * (ray.z - want_ray.z)));
  }
  return all_ok ? 0 : 1;
}
