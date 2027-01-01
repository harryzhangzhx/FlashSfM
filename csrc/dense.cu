// Dense starting points for 3DGS: for sampled pixels, search depth (range taken from nearby SfM points) by patch NCC
// against overlapping photos.
#include "common.h"
#include <math.h>
namespace {
constexpr int R = 3, P = (2 * R + 1) * (2 * R + 1), NB = 8, MAXV = 4;
__device__ __forceinline__ float tex(const unsigned char *im, int W, float x,
                                     float y) { // bilinear, caller guarantees bounds
  int i = (int)x, j = (int)y;
  float a = x - i, b = y - j;
  const unsigned char *p = im + (size_t)j * W + i;
  return (1 - b) * ((1 - a) * p[0] + a * p[1]) + b * ((1 - a) * p[W] + a * p[W + 1]);
}
struct View {
  float a[3], ax[3], ay[3], t[3];
  const unsigned char *im;
  float f, fy, cx, cy;
  int w, h;
};
// NCC of the reference patch (zero mean, unit norm) with view v at inverse depth q
__device__ __forceinline__ float ncc(const float *ref, const View &v, int W, float step, float q) {
  float s = 0, ss = 0, sr = 0;
  int k = 0;
  for (int j = -R; j <= R; j++)
    for (int i = -R; i <= R; i++, k++) {
      float u = i * step, w = j * step, X = v.a[0] + u * v.ax[0] + w * v.ay[0] + q * v.t[0],
            Y = v.a[1] + u * v.ax[1] + w * v.ay[1] + q * v.t[1], Z = v.a[2] + u * v.ax[2] + w * v.ay[2] + q * v.t[2];
      if (Z < 1e-4f)
        return -1;
      float iz = 1 / Z, x = X * iz * v.f + v.cx, y = Y * iz * v.fy + v.cy;
      if (!(x >= 0 && y >= 0 && x < v.w - 1 && y < v.h - 1))
        return -1;
      float g = tex(v.im, W, x, y);
      s += g;
      ss += g * g;
      sr += g * ref[k];
    }
  float var = ss - s * s / P;
  return var < P * 4.f ? -1 : sr / sqrtf(var);
}
__global__ void kern(const unsigned char *rgb, int N, int W, int H, const float *cam, const int *size, const int *nbr,
                     int V, const int *optr, const float *obs, int S, float step, int hyp, unsigned seed, float *out) {
  int id = blockIdx.x * blockDim.x + threadIdx.x, img = id / S, s = id % S;
  if (img >= N)
    return;
  float *o = out + (size_t)id * 5;
  o[4] = -1;
  const float *c = cam + img * 14;
  int w = size[img * 2], h = size[img * 2 + 1], m = optr[img + 1] - optr[img];
  if (m < NB || nbr[img * V] < 0)
    return;
  // R2 low-discrepancy samples, shifted per image
  float ux = fmodf(.5f + .7548776662f * (s + 1) + .371f * ((img * 7919u + seed) % 1013u), 1.f),
        uy = fmodf(.5f + .5698402910f * (s + 1) + .173f * ((img * 104729u + seed) % 1009u), 1.f), mg = R * step + 2,
        x = mg + ux * (w - 1 - 2 * mg), y = mg + uy * (h - 1 - 2 * mg);
  const unsigned char *im = rgb + ((size_t)img * 3 + 1) * W * H;
  float ref[P], mu = 0, nn = 0;
  int k = 0;
  for (int j = -R; j <= R; j++)
    for (int i = -R; i <= R; i++) {
      ref[k] = tex(im, W, x + i * step, y + j * step);
      mu += ref[k++];
    }
  mu /= P;
  for (k = 0; k < P; k++) {
    ref[k] -= mu;
    nn += ref[k] * ref[k];
  }
  if (nn < P * 6.f)
    return;
  nn = 1 / sqrtf(nn);
  for (k = 0; k < P; k++)
    ref[k] *= nn;
  // inverse depths of the NB nearest SfM points in this photo
  float bd[NB], bq[NB];
  for (k = 0; k < NB; k++)
    bd[k] = 1e30f;
  const float *ob = obs + (size_t)optr[img] * 3;
  for (int i = 0; i < m; i++) {
    float dx = ob[i * 3] - x, dy = ob[i * 3 + 1] - y, d = dx * dx + dy * dy;
    if (d >= bd[NB - 1])
      continue;
    k = NB - 1;
    while (k && bd[k - 1] > d) {
      bd[k] = bd[k - 1];
      bq[k] = bq[k - 1];
      k--;
    }
    bd[k] = d;
    bq[k] = ob[i * 3 + 2];
  }
  float lo = 1e30f, hi = 0;
  for (k = 0; k < NB; k++) {
    lo = fminf(lo, bq[k]);
    hi = fmaxf(hi, bq[k]);
  }
  lo *= .85f;
  hi *= 1.18f;
  View v[MAXV];
  int nv = 0;
  float ray[3] = {(x - w * .5f) / c[12], (y - h * .5f) / c[13], 1};
  for (int a = 0; a < V; a++) {
    int j = nbr[img * V + a];
    if (j < 0)
      break;
    const float *e = cam + j * 14;
    View &q = v[nv++];
    float Rr[9];
    for (int r = 0; r < 3; r++) {
      for (int l = 0; l < 3; l++)
        Rr[r * 3 + l] = e[r * 3] * c[l * 3] + e[r * 3 + 1] * c[l * 3 + 1] + e[r * 3 + 2] * c[l * 3 + 2];
    }
    for (int r = 0; r < 3; r++) {
      q.a[r] = Rr[r * 3] * ray[0] + Rr[r * 3 + 1] * ray[1] + Rr[r * 3 + 2];
      q.ax[r] = Rr[r * 3] / c[12];
      q.ay[r] = Rr[r * 3 + 1] / c[13];
      q.t[r] = e[9 + r] - (Rr[r * 3] * c[9] + Rr[r * 3 + 1] * c[10] + Rr[r * 3 + 2] * c[11]);
    }
    q.im = rgb + ((size_t)j * 3 + 1) * W * H;
    q.f = e[12];
    q.fy = e[13];
    q.w = size[j * 2];
    q.h = size[j * 2 + 1];
    q.cx = q.w * .5f;
    q.cy = q.h * .5f;
  }
  auto score = [&](float q) {
    float a = -1, b = -1;
    for (int i = 0; i < nv; i++) {
      float z = ncc(ref, v[i], W, step, q);
      if (z > a) {
        b = a;
        a = z;
      } else if (z > b)
        b = z;
    }
    return .5f * (a + b);
  }; // mean of the two best views
  float best = -1, bi = lo, st = (hi - lo) / (hyp - 1);
  for (int i = 0; i < hyp; i++) {
    float q = lo + i * st, z = score(q);
    if (z > best) {
      best = z;
      bi = q;
    }
  }
  for (int r = 0; r < 4; r++) {
    st *= .5f;
    float z = score(bi - st), y2 = score(bi + st);
    if (z > best && z >= y2) {
      best = z;
      bi -= st;
    } else if (y2 > best) {
      best = y2;
      bi += st;
    }
  }
  float d = 1 / bi, Xc[3] = {ray[0] * d - c[9], ray[1] * d - c[10], d - c[11]};
  for (int r = 0; r < 3; r++)
    o[r] = c[r] * Xc[0] + c[3 + r] * Xc[1] + c[6 + r] * Xc[2];
  int px = (int)(x + .5f), py = (int)(y + .5f);
  const unsigned char *q = rgb + (size_t)img * 3 * W * H + (size_t)py * W + px;
  unsigned col = q[0] | q[(size_t)W * H] << 8 | q[(size_t)2 * W * H] << 16;
  o[3] = *(float *)&col;
  o[4] = best;
}
} // namespace
// rgb: u8 [N,3,H,W]; cam: [N,14] = R (world to camera, row major), t, fx, fy; size: [N,2]; nbr: [N,V] photo indices or
// -1 obs: [sum,3] = x, y, inverse depth of SfM points, grouped per photo by optr; out: [N*S,5] = xyz, packed rgb, score
// (-1 = rejected)
API void fs_dense(const unsigned char *rgb, int N, int W, int H, const float *cam, const int *size, const int *nbr,
                  int V, const int *optr, const float *obs, int S, float step, int hyp, int seed, float *out) {
  WAVE32_GUARD();
  kern<<<(N * S + 127) / 128, 128>>>(rgb, N, W, H, cam, size, nbr, V, optr, obs, S, step, hyp, (unsigned)seed, out);
}
