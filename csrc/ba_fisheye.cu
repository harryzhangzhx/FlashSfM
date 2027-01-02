// OpenCV fisheye (OPENCV_FISHEYE) + rigid multi-camera rig bundle adjustment,
// triangulation, observation stats, and batched pixel-to-ray unprojection.
//
// Parameter vector layout (length n = 6*M + 6*(S-1) + 8*G):
//   [0 .. 6*M)                       : M rig poses [dw_rig(3), dc_rig(3)]
//   [6*M .. 6*M + 6*(S-1))           : S-1 non-reference sensor extrinsics [dw_rel(3), dt_rel(3)]
//   [6*M + 6*(S-1) .. n)             : G fisheye intrinsic groups [dlog_fx, dlog_fy, dcx, dcy, dk1..dk4]
//
// Schur complement is built in track chunks into Z (n x 3*chunk) so the caller
// subtracts Z @ Z^T on Tensor Cores (exact even for cross-lens tracks, zero
// pairwise scatter contention, bounded memory for arbitrary point counts).
#include "fisheye.h"

#define ADD(p, v) atomicAdd(&(p), v)
constexpr int kFisheyeWStride = 60; // (6 rig + 6 rel + 8 intr) * 3 = 60 floats/obs

DEV V3 ld3(const float *p, int i) {
  return {p[i * 3], p[i * 3 + 1], p[i * 3 + 2]};
}

DEV void inv3_fe(const float *V, float *I) {
  const float a = V[0], b = V[1], c = V[2], d = V[3], e = V[4], f = V[5];
  const float A = d * f - e * e, B = c * e - b * f, C = b * e - c * d;
  const float id = 1.f / (a * A + b * B + c * C);
  I[0] = A * id;
  I[1] = B * id;
  I[2] = C * id;
  I[3] = (a * f - c * c) * id;
  I[4] = (b * c - a * e) * id;
  I[5] = (a * d - b * b) * id;
}

DEV V3 smul_fe(const float *I, V3 v) {
  return {I[0] * v.x + I[1] * v.y + I[2] * v.z, I[1] * v.x + I[3] * v.y + I[4] * v.z,
          I[2] * v.x + I[4] * v.y + I[5] * v.z};
}

DEV void factor_fe(const float *V, float *F) {
  const float l00 = sqrtf(V[0]);
  const float l10 = V[1] / l00;
  const float l20 = V[2] / l00;
  const float l11 = sqrtf(fmaxf(V[3] - l10 * l10, 1e-20f));
  const float l21 = (V[4] - l20 * l10) / l11;
  const float l22 = sqrtf(fmaxf(V[5] - l20 * l20 - l21 * l21, 1e-20f));
  const float a = 1.f / l00, d = 1.f / l11, f = 1.f / l22;
  const float b = -l10 * a * d, e = -l21 * d * f, c = (l10 * l21 * d - l20) * a * f;
  F[0] = a;
  F[1] = b;
  F[2] = c;
  F[3] = d;
  F[4] = e;
  F[5] = f;
}

DEV void zrow_fe(float *z, V3 w, const float *F) {
  z[0] += w.x * F[0];
  z[1] += w.x * F[1] + w.y * F[3];
  z[2] += w.x * F[2] + w.y * F[4] + w.z * F[5];
}

struct RigCam {
  const float *R_rig;  // [M, 9]
  const float *c_rig;  // [M, 3]
  const float *R_rel;  // [S, 9]
  const float *t_rel;  // [S, 3]
  const float *intr;   // [G, 8]
  const int *rig_frame; // [N] -> [0..M)
  const int *rig_cam;   // [N] -> [0..S)
  const int *ci;        // [N] -> [0..G)
  int M, S, G;
};

__global__ void k_fisheye_unproject(const float4 *__restrict__ kp, const float *__restrict__ intr,
                                    const int *__restrict__ ci, int N, int K, float4 *__restrict__ rays) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = N * K;
  if (idx >= total) {
    return;
  }
  const int im = idx / K;
  const float4 k = kp[idx];
  V3 ray;
  const bool ok = (k.z > 0.f) && fisheye_unproject(k.x, k.y, intr + ci[im] * kFisheyeIntrDim, ray);
  rays[idx] = ok ? make_float4(ray.x, ray.y, ray.z, 1.f) : make_float4(0.f, 0.f, 1.f, 0.f);
}

// Build U, rhs, diag, Wo, Vi, cost across all tracks [0..nt), and fill dense Z
// for tracks [t0 .. t0 + chunk). Calling with t0=0 evaluates U/rhs/diag/Wo/Vi/cost
// and fills the first chunk of Z; subsequent chunks only fill Z (u_pass = 0).
__global__ void k_ba_fisheye_u(const int *__restrict__ ptr, const int *__restrict__ oc,
                               const float2 *__restrict__ xy, RigCam C, const float *__restrict__ X,
                               int nt, int n, float lam, float s2, float *S, float *rhs, float *diag,
                               float *Wo, float *Vi, double *cost) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nt) {
    return;
  }
  const V3 x = ld3(X, t);
  const int a = ptr[t], b = ptr[t + 1];
  const int rel_base = 6 * C.M;
  const int intr_base = rel_base + 6 * (C.S - 1);

  float V[6] = {0, 0, 0, 0, 0, 0};
  V3 g = {0, 0, 0};
  float cs = 0.f;

  for (int o = a; o < b; o++) {
    const int im = oc[o];
    const int rf = C.rig_frame[im];
    const int rc = C.rig_cam[im];
    const int gi = C.ci[im];
    const M3 &Rr = *(const M3 *)(C.R_rig + rf * 9);
    const V3 cr = ld3(C.c_rig, rf);
    const M3 &Rrel = *(const M3 *)(C.R_rel + rc * 9);
    const V3 trel = ld3(C.t_rel, rc);
    FisheyeObs q;
    fisheye_ba_obs(Rr, cr, Rrel, trel, C.intr + gi * kFisheyeIntrDim, xy[o], x, s2, q);
    cs += q.rho;
    const float w = q.w;

    int c_idx = 0;
    for (int i = 0; i < 3; i++) {
      for (int j = i; j < 3; j++) {
        V[c_idx++] += w * (q.Jp[0][i] * q.Jp[0][j] + q.Jp[1][i] * q.Jp[1][j]);
      }
    }
    g = g + w * v3(q.Jp[0][0] * q.r[0] + q.Jp[1][0] * q.r[1],
                   q.Jp[0][1] * q.r[0] + q.Jp[1][1] * q.r[1],
                   q.Jp[0][2] * q.r[0] + q.Jp[1][2] * q.r[1]);

    float *W = Wo + (size_t)o * kFisheyeWStride;
    const int k_rig = rf * 6;
    const int k_rel = rc > 0 ? (rel_base + (rc - 1) * 6) : -1;
    const int k_intr = intr_base + gi * kFisheyeIntrDim;

    // Rig pose block (6)
    for (int i = 0; i < 6; i++) {
      for (int j = 0; j < 3; j++) {
        W[i * 3 + j] = w * (q.Jrig[0][i] * q.Jp[0][j] + q.Jrig[1][i] * q.Jp[1][j]);
      }
      ADD(rhs[k_rig + i], -w * (q.Jrig[0][i] * q.r[0] + q.Jrig[1][i] * q.r[1]));
      for (int j = 0; j <= i; j++) {
        const float v = w * (q.Jrig[0][i] * q.Jrig[0][j] + q.Jrig[1][i] * q.Jrig[1][j]);
        ADD(S[(size_t)(k_rig + i) * n + (k_rig + j)], v);
        if (i == j) {
          ADD(diag[k_rig + i], v);
        }
      }
      // Off-diagonal (intr, rig): always lower triangle since k_intr > k_rig
      for (int j = 0; j < kFisheyeIntrDim; j++) {
        ADD(S[(size_t)(k_intr + j) * n + (k_rig + i)],
            w * (q.Ji[0][j] * q.Jrig[0][i] + q.Ji[1][j] * q.Jrig[1][i]));
      }
    }

    // Sensor extrinsic block (6, when rc > 0)
    if (k_rel >= 0) {
      for (int i = 0; i < 6; i++) {
        for (int j = 0; j < 3; j++) {
          W[18 + i * 3 + j] = w * (q.Jrel[0][i] * q.Jp[0][j] + q.Jrel[1][i] * q.Jp[1][j]);
        }
        ADD(rhs[k_rel + i], -w * (q.Jrel[0][i] * q.r[0] + q.Jrel[1][i] * q.r[1]));
        for (int j = 0; j <= i; j++) {
          const float v = w * (q.Jrel[0][i] * q.Jrel[0][j] + q.Jrel[1][i] * q.Jrel[1][j]);
          ADD(S[(size_t)(k_rel + i) * n + (k_rel + j)], v);
          if (i == j) {
            ADD(diag[k_rel + i], v);
          }
        }
        // Off-diagonal (rel, rig): k_rel > k_rig
        for (int j = 0; j < 6; j++) {
          ADD(S[(size_t)(k_rel + i) * n + (k_rig + j)],
              w * (q.Jrel[0][i] * q.Jrig[0][j] + q.Jrel[1][i] * q.Jrig[1][j]));
        }
        // Off-diagonal (intr, rel): k_intr > k_rel
        for (int j = 0; j < kFisheyeIntrDim; j++) {
          ADD(S[(size_t)(k_intr + j) * n + (k_rel + i)],
              w * (q.Ji[0][j] * q.Jrel[0][i] + q.Ji[1][j] * q.Jrel[1][i]));
        }
      }
    } else {
      for (int i = 0; i < 18; i++) {
        W[18 + i] = 0.f;
      }
    }

    // Intrinsics block (8)
    for (int i = 0; i < kFisheyeIntrDim; i++) {
      for (int j = 0; j < 3; j++) {
        W[36 + i * 3 + j] = w * (q.Ji[0][i] * q.Jp[0][j] + q.Ji[1][i] * q.Jp[1][j]);
      }
      ADD(rhs[k_intr + i], -w * (q.Ji[0][i] * q.r[0] + q.Ji[1][i] * q.r[1]));
      for (int j = 0; j <= i; j++) {
        const float v = w * (q.Ji[0][i] * q.Ji[0][j] + q.Ji[1][i] * q.Ji[1][j]);
        ADD(S[(size_t)(k_intr + i) * n + (k_intr + j)], v);
        if (i == j) {
          ADD(diag[k_intr + i], v);
        }
      }
    }
  }

  atomicAdd(cost, (double)cs);
  const float tr = (V[0] + V[3] + V[5]) * 1e-6f + 1e-12f;
  V[0] += V[0] * lam + tr;
  V[3] += V[3] * lam + tr;
  V[5] += V[5] * lam + tr;
  float I[6], F[6];
  inv3_fe(V, I);
  factor_fe(V, F);
  // Store I (6), g (3), F (6) -> 15 floats per track in Vi
  for (int i = 0; i < 6; i++) {
    Vi[t * 15 + i] = I[i];
    Vi[t * 15 + 9 + i] = F[i];
  }
  Vi[t * 15 + 6] = g.x;
  Vi[t * 15 + 7] = g.y;
  Vi[t * 15 + 8] = g.z;

  const V3 Ig = smul_fe(I, g);
  for (int o = a; o < b; o++) {
    const int im = oc[o];
    const int k_rig = C.rig_frame[im] * 6;
    const int rc = C.rig_cam[im];
    const int k_rel = rc > 0 ? (rel_base + (rc - 1) * 6) : -1;
    const int k_intr = intr_base + C.ci[im] * kFisheyeIntrDim;
    const float *W = Wo + (size_t)o * kFisheyeWStride;
    for (int i = 0; i < 6; i++) {
      ADD(rhs[k_rig + i], dot(ld3(W, i), Ig));
    }
    if (k_rel >= 0) {
      for (int i = 0; i < 6; i++) {
        ADD(rhs[k_rel + i], dot(ld3(W, 6 + i), Ig));
      }
    }
    for (int i = 0; i < kFisheyeIntrDim; i++) {
      ADD(rhs[k_intr + i], dot(ld3(W, 12 + i), Ig));
    }
  }
}

// Fill Z_chunk (n x 3*chunk) for tracks [t0 .. t0 + chunk).
// Each thread owns a distinct track column block -> zero race conditions on Z!
__global__ void k_ba_fisheye_z(const int *__restrict__ ptr, const int *__restrict__ oc,
                               const int *__restrict__ rig_frame, const int *__restrict__ rig_cam,
                               const int *__restrict__ ci, const float *__restrict__ Wo,
                               const float *__restrict__ Vi, int M, int S_cnt, int t0, int chunk,
                               float *__restrict__ Z) {
  const int lt = blockIdx.x * blockDim.x + threadIdx.x;
  if (lt >= chunk) {
    return;
  }
  const int t = t0 + lt;
  const int a = ptr[t], b = ptr[t + 1];
  const float *F = Vi + t * 15 + 9;
  const int rel_base = 6 * M;
  const int intr_base = rel_base + 6 * (S_cnt - 1);
  const size_t stride = (size_t)3 * chunk;

  for (int o = a; o < b; o++) {
    const int im = oc[o];
    const int k_rig = rig_frame[im] * 6;
    const int rc = rig_cam[im];
    const int k_rel = rc > 0 ? (rel_base + (rc - 1) * 6) : -1;
    const int k_intr = intr_base + ci[im] * kFisheyeIntrDim;
    const float *W = Wo + (size_t)o * kFisheyeWStride;

    for (int i = 0; i < 6; i++) {
      zrow_fe(Z + (size_t)(k_rig + i) * stride + 3 * lt, ld3(W, i), F);
    }
    if (k_rel >= 0) {
      for (int i = 0; i < 6; i++) {
        zrow_fe(Z + (size_t)(k_rel + i) * stride + 3 * lt, ld3(W, 6 + i), F);
      }
    }
    for (int i = 0; i < kFisheyeIntrDim; i++) {
      zrow_fe(Z + (size_t)(k_intr + i) * stride + 3 * lt, ld3(W, 12 + i), F);
    }
  }
}

__global__ void k_ba_fisheye_pts(const int *__restrict__ ptr, const int *__restrict__ oc,
                                 const int *__restrict__ rig_frame, const int *__restrict__ rig_cam,
                                 const int *__restrict__ ci, int nt, int M, int S_cnt,
                                 const float *__restrict__ dx, const float *__restrict__ Wo,
                                 const float *__restrict__ Vi, const float *__restrict__ X,
                                 float *__restrict__ X2) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nt) {
    return;
  }
  const int rel_base = 6 * M;
  const int intr_base = rel_base + 6 * (S_cnt - 1);
  V3 g = ld3(Vi + t * 15 + 6, 0);
  for (int o = ptr[t]; o < ptr[t + 1]; o++) {
    const int im = oc[o];
    const int rc = rig_cam[im];
    const float *W = Wo + (size_t)o * kFisheyeWStride;
    const float *d_rig = dx + rig_frame[im] * 6;
    const float *d_intr = dx + intr_base + ci[im] * kFisheyeIntrDim;
    for (int i = 0; i < 6; i++) {
      g = g + d_rig[i] * ld3(W, i);
    }
    if (rc > 0) {
      const float *d_rel = dx + rel_base + (rc - 1) * 6;
      for (int i = 0; i < 6; i++) {
        g = g + d_rel[i] * ld3(W, 6 + i);
      }
    }
    for (int i = 0; i < kFisheyeIntrDim; i++) {
      g = g + d_intr[i] * ld3(W, 12 + i);
    }
  }
  const V3 x = ld3(X, t) - smul_fe(Vi + t * 15, g);
  X2[t * 3] = x.x;
  X2[t * 3 + 1] = x.y;
  X2[t * 3 + 2] = x.z;
}

__global__ void k_ba_fisheye_cam(int M, int S_cnt, int G, const float *dx,
                                 const float *R_rig, const float *c_rig,
                                 const float *R_rel, const float *t_rel, const float *intr,
                                 float *R_rig2, float *c_rig2, float *R_rel2, float *t_rel2,
                                 float *intr2) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int rel_base = 6 * M;
  const int intr_base = rel_base + 6 * (S_cnt - 1);

  if (i < M) {
    const float *d = dx + i * 6;
    *(M3 *)(R_rig2 + i * 9) = orthonormal(mul(rodrigues({d[0], d[1], d[2]}), *(const M3 *)(R_rig + i * 9)));
    for (int k = 0; k < 3; k++) {
      c_rig2[i * 3 + k] = c_rig[i * 3 + k] + d[3 + k];
    }
  }
  if (i < S_cnt) {
    if (i == 0) {
      *(M3 *)(R_rel2) = *(const M3 *)(R_rel);
      for (int k = 0; k < 3; k++) {
        t_rel2[k] = t_rel[k];
      }
    } else {
      const float *d = dx + rel_base + (i - 1) * 6;
      *(M3 *)(R_rel2 + i * 9) = orthonormal(mul(rodrigues({d[0], d[1], d[2]}), *(const M3 *)(R_rel + i * 9)));
      for (int k = 0; k < 3; k++) {
        t_rel2[i * 3 + k] = t_rel[i * 3 + k] + d[3 + k];
      }
    }
  }
  if (i < G) {
    const float *d = dx + intr_base + i * kFisheyeIntrDim;
    const float *in = intr + i * kFisheyeIntrDim;
    float *out = intr2 + i * kFisheyeIntrDim;
    out[0] = in[0] * expf(fmaxf(-0.5f, fminf(0.5f, d[0])));
    out[1] = in[1] * expf(fmaxf(-0.5f, fminf(0.5f, d[1])));
    for (int k = 2; k < kFisheyeIntrDim; k++) {
      out[k] = in[k] + d[k];
    }
  }
}

__global__ void k_tri_fisheye(const int *__restrict__ ptr, const int *__restrict__ oc,
                              const float2 *__restrict__ xy, RigCam C, int nt, float s2, int iters,
                              int init, float *X) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nt) {
    return;
  }
  const int a = ptr[t], b = ptr[t + 1];
  V3 x = ld3(X, t);
  float I[6];
  if (init) {
    for (int it = 0; it < 4; it++) {
      float V[6] = {0, 0, 0, 0, 0, 0};
      V3 g = {0, 0, 0};
      for (int o = a; o < b; o++) {
        const int im = oc[o];
        const int rf = C.rig_frame[im];
        const int rc = C.rig_cam[im];
        const int gi = C.ci[im];
        const float *in = C.intr + gi * kFisheyeIntrDim;
        V3 ray_cam;
        if (!fisheye_unproject(xy[o].x, xy[o].y, in, ray_cam)) {
          continue;
        }
        const M3 R_tot = mul(*(const M3 *)(C.R_rel + rc * 9), *(const M3 *)(C.R_rig + rf * 9));
        // Exact camera center: c_im = c_rig - R_tot^T t_rel
        const V3 c_im = ld3(C.c_rig, rf) - tmul(R_tot, ld3(C.t_rel, rc));
        const V3 d = unit(tmul(R_tot, ray_cam));
        float w = 1.f;
        if (it > 0) {
          const V3 e = x - c_im;
          const float z = dot(e, d);
          const V3 perp = e - z * d;
          const float an = dot(perp, perp) / fmaxf(dot(e, e), 1e-12f);
          w = 1.f / (fmaxf(dot(e, e), 1e-6f) * (1.f + an * in[0] * in[0] / (16.f * s2)));
          if (z < 0.f) {
            w *= 0.01f;
          }
        }
        const float A[6] = {w * (1.f - d.x * d.x), -w * d.x * d.y, -w * d.x * d.z,
                            w * (1.f - d.y * d.y), -w * d.y * d.z, w * (1.f - d.z * d.z)};
        for (int i = 0; i < 6; i++) {
          V[i] += A[i];
        }
        g = g + smul_fe(A, c_im);
      }
      const float tr = (V[0] + V[3] + V[5]) * 1e-7f + 1e-12f;
      V[0] += tr;
      V[3] += tr;
      V[5] += tr;
      inv3_fe(V, I);
      x = smul_fe(I, g);
    }
  }

  float lam = 1e-3f, last = 1e30f;
  V3 xb = x;
  for (int it = 0; it < iters; it++) {
    float V[6] = {0, 0, 0, 0, 0, 0};
    V3 g = {0, 0, 0};
    float cs = 0.f;
    for (int o = a; o < b; o++) {
      const int im = oc[o];
      const int rf = C.rig_frame[im], rc = C.rig_cam[im], gi = C.ci[im];
      FisheyeObs q;
      fisheye_ba_obs(*(const M3 *)(C.R_rig + rf * 9), ld3(C.c_rig, rf),
                     *(const M3 *)(C.R_rel + rc * 9), ld3(C.t_rel, rc),
                     C.intr + gi * kFisheyeIntrDim, xy[o], x, s2, q);
      cs += q.rho;
      int ci_idx = 0;
      for (int i = 0; i < 3; i++) {
        for (int j = i; j < 3; j++) {
          V[ci_idx++] += q.w * (q.Jp[0][i] * q.Jp[0][j] + q.Jp[1][i] * q.Jp[1][j]);
        }
      }
      g = g + q.w * v3(q.Jp[0][0] * q.r[0] + q.Jp[1][0] * q.r[1],
                       q.Jp[0][1] * q.r[0] + q.Jp[1][1] * q.r[1],
                       q.Jp[0][2] * q.r[0] + q.Jp[1][2] * q.r[1]);
    }
    if (cs < last) {
      last = cs;
      xb = x;
      lam *= 0.3f;
    } else {
      lam = lam * 10.f + 1e-3f;
    }
    if (it == iters - 1) {
      break;
    }
    V[0] += V[0] * lam + 1e-9f;
    V[3] += V[3] * lam + 1e-9f;
    V[5] += V[5] * lam + 1e-9f;
    inv3_fe(V, I);
    x = x - smul_fe(I, g);
  }
  X[t * 3] = xb.x;
  X[t * 3 + 1] = xb.y;
  X[t * 3 + 2] = xb.z;
}

__global__ void k_stat_fisheye(const int *__restrict__ ptr, const int *__restrict__ oc,
                               const float2 *__restrict__ xy, RigCam C, const float *__restrict__ X,
                               int nt, float th2, uint8_t *keep, int *len, float *cosang, float *err) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nt) {
    return;
  }
  const int a = ptr[t], b = ptr[t + 1];
  const V3 x = ld3(X, t);
  int n = 0;
  float mc = 1.f, es = 0.f;
  for (int o = a; o < b; o++) {
    const int im = oc[o];
    const int rf = C.rig_frame[im], rc = C.rig_cam[im], gi = C.ci[im];
    FisheyeObs q;
    fisheye_ba_obs(*(const M3 *)(C.R_rig + rf * 9), ld3(C.c_rig, rf),
                   *(const M3 *)(C.R_rel + rc * 9), ld3(C.t_rel, rc),
                   C.intr + gi * kFisheyeIntrDim, xy[o], x, 1.f, q);
    const float e = q.r[0] * q.r[0] + q.r[1] * q.r[1];
    const bool k = q.ok && (e < th2);
    keep[o] = k;
    if (k) {
      n++;
      es += sqrtf(e);
    }
  }
  for (int o = a; o < b; o++) {
    if (!keep[o]) {
      continue;
    }
    const int im1 = oc[o];
    const M3 R1 = mul(*(const M3 *)(C.R_rel + C.rig_cam[im1] * 9), *(const M3 *)(C.R_rig + C.rig_frame[im1] * 9));
    const V3 c1 = ld3(C.c_rig, C.rig_frame[im1]) - tmul(R1, ld3(C.t_rel, C.rig_cam[im1]));
    const V3 u = unit(x - c1);
    for (int p = a; p < o; p++) {
      if (!keep[p]) {
        continue;
      }
      const int im2 = oc[p];
      const M3 R2 = mul(*(const M3 *)(C.R_rel + C.rig_cam[im2] * 9), *(const M3 *)(C.R_rig + C.rig_frame[im2] * 9));
      const V3 c2 = ld3(C.c_rig, C.rig_frame[im2]) - tmul(R2, ld3(C.t_rel, C.rig_cam[im2]));
      mc = fminf(mc, dot(u, unit(x - c2)));
    }
  }
  len[t] = n;
  cosang[t] = mc;
  err[t] = n ? es / n : 1e9f;
}

API void fs_fisheye_unproject(const float4 *kp, const float *intr, const int *ci, int N, int K, float4 *rays) {
  const int total = N * K;
  k_fisheye_unproject<<<(total + 255) / 256, 256>>>(kp, intr, ci, N, K, rays);
}

API void fs_ba_fisheye_u(const int *ptr, const int *oc, const float2 *xy,
                         const float *R_rig, const float *c_rig, const float *R_rel, const float *t_rel,
                         const float *intr, const int *rig_frame, const int *rig_cam, const int *ci,
                         const float *X, int nt, int M, int S_cnt, int G, int n, float lam, float scale,
                         float *S, float *rhs, float *diag, float *Wo, float *Vi, double *cost) {
  CK(cudaMemsetAsync(S, 0, (size_t)n * n * 4));
  CK(cudaMemsetAsync(rhs, 0, (size_t)n * 4));
  CK(cudaMemsetAsync(diag, 0, (size_t)n * 4));
  CK(cudaMemsetAsync(cost, 0, 8));
  RigCam C = {R_rig, c_rig, R_rel, t_rel, intr, rig_frame, rig_cam, ci, M, S_cnt, G};
  k_ba_fisheye_u<<<(nt + 127) / 128, 128>>>(ptr, oc, xy, C, X, nt, n, lam, scale * scale, S, rhs, diag, Wo, Vi, cost);
}

API void fs_ba_fisheye_z(const int *ptr, const int *oc, const int *rig_frame, const int *rig_cam,
                         const int *ci, const float *Wo, const float *Vi, int M, int S_cnt, int n,
                         int t0, int chunk, float *Z) {
  CK(cudaMemsetAsync(Z, 0, (size_t)n * 3 * chunk * 4));
  k_ba_fisheye_z<<<(chunk + 127) / 128, 128>>>(ptr, oc, rig_frame, rig_cam, ci, Wo, Vi, M, S_cnt, t0, chunk, Z);
}

API void fs_ba_fisheye_update(const int *ptr, const int *oc, const int *rig_frame, const int *rig_cam,
                              const int *ci, int nt, int M, int S_cnt, int G, const float *dx,
                              const float *Wo, const float *Vi,
                              const float *R_rig, const float *c_rig, const float *R_rel, const float *t_rel,
                              const float *intr, const float *X,
                              float *R_rig2, float *c_rig2, float *R_rel2, float *t_rel2,
                              float *intr2, float *X2) {
  k_ba_fisheye_pts<<<(nt + 127) / 128, 128>>>(ptr, oc, rig_frame, rig_cam, ci, nt, M, S_cnt, dx, Wo, Vi, X, X2);
  const int max_cam = max(M, max(S_cnt, G));
  k_ba_fisheye_cam<<<(max_cam + 127) / 128, 128>>>(M, S_cnt, G, dx, R_rig, c_rig, R_rel, t_rel, intr,
                                                   R_rig2, c_rig2, R_rel2, t_rel2, intr2);
}

API void fs_triangulate_fisheye(const int *ptr, const int *oc, const float2 *xy,
                                const float *R_rig, const float *c_rig, const float *R_rel, const float *t_rel,
                                const float *intr, const int *rig_frame, const int *rig_cam, const int *ci,
                                int nt, int M, int S_cnt, int G, float scale, int iters, int init, float *X) {
  RigCam C = {R_rig, c_rig, R_rel, t_rel, intr, rig_frame, rig_cam, ci, M, S_cnt, G};
  k_tri_fisheye<<<(nt + 127) / 128, 128>>>(ptr, oc, xy, C, nt, scale * scale, iters, init, X);
}

API void fs_stats_fisheye(const int *ptr, const int *oc, const float2 *xy,
                          const float *R_rig, const float *c_rig, const float *R_rel, const float *t_rel,
                          const float *intr, const int *rig_frame, const int *rig_cam, const int *ci,
                          const float *X, int nt, int M, int S_cnt, int G, float thr,
                          uint8_t *keep, int *len, float *cosang, float *err) {
  RigCam C = {R_rig, c_rig, R_rel, t_rel, intr, rig_frame, rig_cam, ci, M, S_cnt, G};
  k_stat_fisheye<<<(nt + 127) / 128, 128>>>(ptr, oc, xy, C, X, nt, thr * thr, keep, len, cosang, err);
}
