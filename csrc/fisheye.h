#pragma once
// OpenCV equidistant fisheye camera model (COLMAP model ID 5: OPENCV_FISHEYE)
// with optional rigid multi-camera rig extrinsics:
//
//   p_rig = R_rig * (X - c_rig)
//   p_cam = R_rel * p_rig + t_rel
//   theta = atan2(sqrt(px^2 + py^2), pz)
//   theta_d = theta * (1 + k1*theta^2 + k2*theta^4 + k3*theta^6 + k4*theta^8)
//   u = fx * (theta_d / r) * px + cx
//   v = fy * (theta_d / r) * py + cy
//
// Works cleanly past 180 deg FoV (up to ~212 deg) with no 1/z singularity.
#include "mat.h"

constexpr int kFisheyeIntrDim = 8; // fx, fy, cx, cy, k1, k2, k3, k4
constexpr float kFisheyeMaxTheta = 1.85f; // ~106 deg half-angle (~212 deg FoV)
constexpr float kFisheyeMinSlope = 0.05f;
constexpr float kFisheyeSmallR = 1e-4f;
constexpr float kFisheyeUnprojEps = 1e-7f;

struct FisheyeObs {
  float r[2];
  float Jrig[2][6]; // [dw_rig(3), dc_rig(3)]
  float Jrel[2][6]; // [dw_rel(3), dt_rel(3)]
  float Jp[2][3];   // d(u,v)/dX
  float Ji[2][kFisheyeIntrDim]; // [dlog_fx, dlog_fy, dcx, dcy, dk1, dk2, dk3, dk4]
  float w, rho;
  bool ok;
};

// Unproject pixel (u, v) to a unit 3D bearing ray in the camera frame.
// Returns false if the pixel lies outside the monotonic fisheye domain.
HD bool fisheye_unproject(float u, float v, const float *intr, V3 &ray) {
  const float fx = intr[0], fy = intr[1], cx = intr[2], cy = intr[3];
  const float k1 = intr[4], k2 = intr[5], k3 = intr[6], k4 = intr[7];
  const float xd = (u - cx) / fmaxf(fx, 1e-6f);
  const float yd = (v - cy) / fmaxf(fy, 1e-6f);
  const float rd = sqrtf(xd * xd + yd * yd);
  if (rd < 1e-8f) {
    ray = {0.f, 0.f, 1.f};
    return true;
  }
  float th = fminf(rd, 1.75f);
  for (int it = 0; it < 8; it++) {
    const float t2 = th * th;
    const float t4 = t2 * t2;
    const float t6 = t4 * t2;
    const float t8 = t4 * t4;
    const float f = th * (1.f + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8) - rd;
    const float df = 1.f + 3.f * k1 * t2 + 5.f * k2 * t4 + 7.f * k3 * t6 + 9.f * k4 * t8;
    if (df < kFisheyeMinSlope) {
      return false;
    }
    const float step = f / df;
    th -= step;
    if (th < 0.f) {
      th = 0.f;
    }
    if (th > kFisheyeMaxTheta) {
      return false;
    }
    if (fabsf(step) < kFisheyeUnprojEps) {
      break;
    }
  }
  if (th > kFisheyeMaxTheta) {
    return false;
  }
  const float st = sinf(th), ct = cosf(th), inv_rd = 1.f / rd;
  ray = {st * xd * inv_rd, st * yd * inv_rd, ct};
  return true;
}

HD void fisheye_zero_obs(FisheyeObs &o, float s2) {
  o.ok = false;
  o.w = 0.f;
  o.rho = 8.f * s2;
  for (int i = 0; i < 2; i++) {
    o.r[i] = 0.f;
    for (int j = 0; j < 6; j++) {
      o.Jrig[i][j] = 0.f;
      o.Jrel[i][j] = 0.f;
    }
    for (int j = 0; j < 3; j++) {
      o.Jp[i][j] = 0.f;
    }
    for (int j = 0; j < kFisheyeIntrDim; j++) {
      o.Ji[i][j] = 0.f;
    }
  }
}

// Evaluate OPENCV_FISHEYE residual, Cauchy weight, and all analytical Jacobians.
HD void fisheye_ba_obs(const M3 &R_rig, V3 c_rig, const M3 &R_rel, V3 t_rel, const float *intr,
                       float2 xy, V3 X, float s2, FisheyeObs &o) {
  const V3 d = X - c_rig;
  const V3 p_rig = mul(R_rig, d);
  const V3 p_rot = mul(R_rel, p_rig);
  const V3 p = p_rot + t_rel;
  const float r2 = p.x * p.x + p.y * p.y;
  const float d2 = r2 + p.z * p.z;
  if (!(d2 > 1e-10f)) {
    fisheye_zero_obs(o, s2);
    return;
  }
  const float r = sqrtf(r2);
  const float th = atan2f(r, p.z);
  if (!(th <= kFisheyeMaxTheta)) {
    fisheye_zero_obs(o, s2);
    return;
  }
  const float fx = intr[0], fy = intr[1], cx = intr[2], cy = intr[3];
  const float k1 = intr[4], k2 = intr[5], k3 = intr[6], k4 = intr[7];
  const float t2 = th * th;
  const float t4 = t2 * t2;
  const float t6 = t4 * t2;
  const float t8 = t4 * t4;
  const float poly = 1.f + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8;
  const float th_d = th * poly;
  const float dth_d = 1.f + 3.f * k1 * t2 + 5.f * k2 * t4 + 7.f * k3 * t6 + 9.f * k4 * t8;
  if (!(dth_d >= kFisheyeMinSlope) || th_d < 0.f) {
    fisheye_zero_obs(o, s2);
    return;
  }

  o.ok = true;
  float s = 0.f;
  float P[2][3];
  if (r < kFisheyeSmallR * fabsf(p.z) && p.z > 0.f) {
    const float iz = 1.f / p.z;
    s = iz;
    P[0][0] = fx * iz;
    P[0][1] = 0.f;
    P[0][2] = -fx * p.x * iz * iz;
    P[1][0] = 0.f;
    P[1][1] = fy * iz;
    P[1][2] = -fy * p.y * iz * iz;
    for (int m = 4; m < kFisheyeIntrDim; m++) {
      o.Ji[0][m] = 0.f;
      o.Ji[1][m] = 0.f;
    }
  } else {
    const float inv_r = 1.f / r;
    s = th_d * inv_r;
    const float inv_d2 = 1.f / d2;
    const float ds_dr_over_r = (dth_d * p.z * inv_d2 - s) / r2;
    const float ds_dpz = -dth_d * inv_d2;
    P[0][0] = fx * (s + p.x * p.x * ds_dr_over_r);
    P[0][1] = fx * (p.x * p.y * ds_dr_over_r);
    P[0][2] = fx * (p.x * ds_dpz);
    P[1][0] = fy * (p.x * p.y * ds_dr_over_r);
    P[1][1] = fy * (s + p.y * p.y * ds_dr_over_r);
    P[1][2] = fy * (p.y * ds_dpz);

    const float ux = fx * p.x * inv_r;
    const float vy = fy * p.y * inv_r;
    const float t3 = th * t2;
    o.Ji[0][4] = ux * t3;
    o.Ji[1][4] = vy * t3;
    o.Ji[0][5] = ux * t3 * t2;
    o.Ji[1][5] = vy * t3 * t2;
    o.Ji[0][6] = ux * t3 * t4;
    o.Ji[1][6] = vy * t3 * t4;
    o.Ji[0][7] = ux * t3 * t6;
    o.Ji[1][7] = vy * t3 * t6;
  }

  const float u_off = fx * s * p.x;
  const float v_off = fy * s * p.y;
  o.r[0] = u_off + cx - xy.x;
  o.r[1] = v_off + cy - xy.y;
  o.Ji[0][0] = u_off;
  o.Ji[1][0] = 0.f;
  o.Ji[0][1] = 0.f;
  o.Ji[1][1] = v_off;
  o.Ji[0][2] = 1.f;
  o.Ji[1][2] = 0.f;
  o.Ji[0][3] = 0.f;
  o.Ji[1][3] = 1.f;

  const M3 R_tot = mul(R_rel, R_rig);
  for (int i = 0; i < 2; i++) {
    const V3 g = {P[i][0], P[i][1], P[i][2]};
    // d/dX = g^T R_tot, d/dc_rig = -d/dX
    for (int j = 0; j < 3; j++) {
      o.Jp[i][j] = g.x * R_tot.a[j] + g.y * R_tot.a[3 + j] + g.z * R_tot.a[6 + j];
      o.Jrig[i][3 + j] = -o.Jp[i][j];
    }
    // d/dw_rig: g^T R_rel (dw_rig x p_rig) = (p_rig x (R_rel^T g)) . dw_rig
    const V3 q = tmul(R_rel, g);
    o.Jrig[i][0] = p_rig.y * q.z - p_rig.z * q.y;
    o.Jrig[i][1] = p_rig.z * q.x - p_rig.x * q.z;
    o.Jrig[i][2] = p_rig.x * q.y - p_rig.y * q.x;
    // d/dw_rel: g^T (dw_rel x p_rot) = (p_rot x g) . dw_rel; d/dt_rel = g^T
    o.Jrel[i][0] = p_rot.y * g.z - p_rot.z * g.y;
    o.Jrel[i][1] = p_rot.z * g.x - p_rot.x * g.z;
    o.Jrel[i][2] = p_rot.x * g.y - p_rot.y * g.x;
    o.Jrel[i][3] = g.x;
    o.Jrel[i][4] = g.y;
    o.Jrel[i][5] = g.z;
  }

  const float e = o.r[0] * o.r[0] + o.r[1] * o.r[1];
  o.w = 1.f / (1.f + e / s2);
  o.rho = s2 * logf(1.f + e / s2);
}
