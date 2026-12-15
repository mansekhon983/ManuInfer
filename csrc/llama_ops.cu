// Kernels for Llama style models (Llama, Qwen2): RMSNorm, rotary position
// embeddings (RoPE) and the SwiGLU activation.

#include "common.cuh"

// ---------------------------------------------------------------------------
// RMSNorm, with an optional fused residual add:
//     residual = residual + x            (only with ADD)
//     y = w * T(r * rsqrt(mean(r^2) + eps))
// The normalized value is rounded to T before the weight multiply, the same as
// the Hugging Face code, so fp16 results match it.
//
// One warp per row, the row kept in registers. VEC (values per load) is picked
// on the host so that 32 * VEC divides the row: Qwen2.5-0.5B rows have 896
// values, which only allows VEC = 4 for fp16.
// ---------------------------------------------------------------------------
template <typename T, int VEC, int MAX_ITERS, bool ADD>
__global__ void rmsnorm_kernel(const T* __restrict__ x, T* __restrict__ residual, const T* __restrict__ w,
                               T* __restrict__ y, int rows, int C, float eps) {
  using V = Vec<T, VEC>;
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const int iters = C / (32 * VEC);
  const size_t base = static_cast<size_t>(row) * C;
  const V* xr = reinterpret_cast<const V*>(x + base);
  V* rr = ADD ? reinterpret_cast<V*>(residual + base) : nullptr;

  float vals[MAX_ITERS * VEC];
  float sq = 0.f;
#pragma unroll
  for (int it = 0; it < MAX_ITERS; it++) {
    if (it < iters) {
      V v = xr[it * 32 + lane];
      if (ADD) {
        V rv = rr[it * 32 + lane];
#pragma unroll
        for (int i = 0; i < VEC; i++) rv.v[i] = T(to_f(v.v[i]) + to_f(rv.v[i]));
        rr[it * 32 + lane] = rv;
        v = rv;
      }
#pragma unroll
      for (int i = 0; i < VEC; i++) {
        vals[it * VEC + i] = to_f(v.v[i]);
        sq += vals[it * VEC + i] * vals[it * VEC + i];
      }
    }
  }
  const float r = rsqrtf(warp_sum(sq) / C + eps);
  const V* wv = reinterpret_cast<const V*>(w);
  V* yr = reinterpret_cast<V*>(y + base);
#pragma unroll
  for (int it = 0; it < MAX_ITERS; it++) {
    if (it < iters) {
      const V wi = wv[it * 32 + lane];
      V out;
#pragma unroll
      for (int i = 0; i < VEC; i++) out.v[i] = T(to_f(wi.v[i]) * to_f(T(vals[it * VEC + i] * r)));
      yr[it * 32 + lane] = out;
    }
  }
}

constexpr int RMS_MAX_ITERS = 16;

// Fallback for rows the warp version cannot hold in registers: one block per
// row, the row staged in shared memory.
template <typename T>
__global__ void rmsnorm_block_kernel(const T* __restrict__ x, T* __restrict__ residual, const T* __restrict__ w,
                                     T* __restrict__ y, int C, float eps) {
  extern __shared__ float row[];
  const size_t base = static_cast<size_t>(blockIdx.x) * C;
  float sq = 0.f;
  for (int i = threadIdx.x; i < C; i += blockDim.x) {
    float v = to_f(x[base + i]);
    if (residual) {
      const T r = T(v + to_f(residual[base + i]));
      residual[base + i] = r;
      v = to_f(r);
    }
    row[i] = v;
    sq += v * v;
  }
  const float r = rsqrtf(block_sum(sq) / C + eps);
  for (int i = threadIdx.x; i < C; i += blockDim.x) y[base + i] = T(to_f(w[i]) * to_f(T(row[i] * r)));
}

template <typename T, int VEC>
static bool rms_fits(int C) {
  return C % (32 * VEC) == 0 && C / (32 * VEC) <= RMS_MAX_ITERS;
}

template <typename T, int VEC>
static void launch_rms(const T* x, T* res, const T* w, T* y, int rows, int C, float eps) {
  const int blocks = (rows + 3) / 4;
  if (res)
    rmsnorm_kernel<T, VEC, RMS_MAX_ITERS, true><<<blocks, 128, 0, current_stream()>>>(x, res, w, y, rows, C, eps);
  else
    rmsnorm_kernel<T, VEC, RMS_MAX_ITERS, false><<<blocks, 128, 0, current_stream()>>>(x, res, w, y, rows, C, eps);
}

// x: [..., C]. residual: same shape and dtype, updated in place (residual += x),
// or None. Returns rmsnorm(residual) when a residual is given, else rmsnorm(x).
torch::Tensor rmsnorm(torch::Tensor x, torch::Tensor w, double eps, c10::optional<torch::Tensor> residual) {
  CHECK_INPUT(x);
  CHECK_INPUT(w);
  const int C = x.size(-1);
  TORCH_CHECK(w.numel() == C && w.scalar_type() == x.scalar_type(), "rmsnorm: weight must be [C], same dtype");
  const int rows = x.numel() / C;
  const bool add = residual.has_value();
  if (add) {
    CHECK_INPUT(residual.value());
    TORCH_CHECK(residual->sizes() == x.sizes() && residual->scalar_type() == x.scalar_type(),
                "rmsnorm: residual must match x");
  }
  auto y = torch::empty_like(x);
  if (rows == 0) return y;
  const c10::cuda::CUDAGuard guard(x.device());
  bool done = false;
  DISPATCH_FLOAT_HALF(x.scalar_type(), "rmsnorm", [&] {
    using T = scalar_t;
    const T* xp = x.data_ptr<T>();
    T* rp = add ? residual->data_ptr<T>() : nullptr;
    const T* wp = w.data_ptr<T>();
    T* yp = y.data_ptr<T>();
    const float e = static_cast<float>(eps);
    const bool aligned = aligned16(xp) && aligned16(wp) && aligned16(yp) && (!rp || aligned16(rp));
    // Widest load that divides the row: 16, 8, 4 or 2 bytes per lane.
    if (aligned && rms_fits<T, 16 / sizeof(T)>(C)) {
      launch_rms<T, 16 / sizeof(T)>(xp, rp, wp, yp, rows, C, e);
      done = true;
    } else if (rms_fits<T, 8 / sizeof(T)>(C)) {
      launch_rms<T, 8 / sizeof(T)>(xp, rp, wp, yp, rows, C, e);
      done = true;
    } else if (rms_fits<T, (4 / sizeof(T) > 0 ? 4 / sizeof(T) : 1)>(C)) {
      launch_rms<T, (4 / sizeof(T) > 0 ? 4 / sizeof(T) : 1)>(xp, rp, wp, yp, rows, C, e);
      done = true;
    }
  });
  if (!done) {
    TORCH_CHECK(C <= 12288, "rmsnorm: hidden size too large for shared memory");
    DISPATCH_FLOAT_HALF(x.scalar_type(), "rmsnorm_block", [&] {
      rmsnorm_block_kernel<scalar_t><<<rows, 256, C * sizeof(float), current_stream()>>>(
          x.data_ptr<scalar_t>(), add ? residual->data_ptr<scalar_t>() : nullptr, w.data_ptr<scalar_t>(),
          y.data_ptr<scalar_t>(), C, static_cast<float>(eps));
    });
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

// ---------------------------------------------------------------------------
// Rotary position embeddings, applied in place.
//
// x: [N, heads, D] (rows and heads may be strided, head dim contiguous). Token n
// is at position positions[n]. cos_sin: [max_pos, D] float32, cos in the first
// D/2 columns and sin in the last D/2, computed once on the host.
// Uses the "rotate half" layout of Hugging Face Llama and Qwen2:
//     x1, x2 = x[:D/2], x[D/2:]
//     out = (x1 * cos - x2 * sin, x2 * cos + x1 * sin)
// The model calls it once on the q and k heads together, since they sit next
// to each other in the fused qkv output.
// ---------------------------------------------------------------------------
template <typename T>
__global__ void rope_kernel(T* __restrict__ x, const int64_t* __restrict__ positions,
                            const float* __restrict__ cos_sin, int heads, int D, int64_t stride_n,
                            int64_t stride_h) {
  const int n = blockIdx.x;
  const int64_t pos = positions[n];
  const int half = D / 2;
  const float* cs = cos_sin + pos * D;
  for (int i = threadIdx.x; i < heads * half; i += blockDim.x) {
    const int h = i / half, d = i % half;
    T* p = x + n * stride_n + h * stride_h;
    const float x1 = to_f(p[d]), x2 = to_f(p[d + half]);
    const float c = cs[d], s = cs[half + d];
    p[d] = T(x1 * c - x2 * s);
    p[d + half] = T(x2 * c + x1 * s);
  }
}

void rope(torch::Tensor x, torch::Tensor positions, torch::Tensor cos_sin) {
  CHECK_CUDA(x);
  CHECK_LAST_DIM_CONTIG(x);
  CHECK_INPUT(positions);
  CHECK_INPUT(cos_sin);
  TORCH_CHECK(x.dim() == 3, "rope: x must be [N, heads, D]");
  TORCH_CHECK(positions.scalar_type() == at::kLong && positions.numel() == x.size(0), "rope: bad positions");
  TORCH_CHECK(cos_sin.scalar_type() == at::kFloat && cos_sin.size(1) == x.size(2), "rope: cos_sin must be [P, D]");
  const int N = x.size(0), heads = x.size(1), D = x.size(2);
  TORCH_CHECK(D % 2 == 0, "rope: head dim must be even");
  if (N == 0) return;
  const c10::cuda::CUDAGuard guard(x.device());
  const int threads = std::min(1024, ((heads * D / 2 + 31) / 32) * 32);
  DISPATCH_FLOAT_HALF(x.scalar_type(), "rope", [&] {
    rope_kernel<scalar_t><<<N, threads, 0, current_stream()>>>(x.data_ptr<scalar_t>(), positions.data_ptr<int64_t>(),
                                                               cos_sin.data_ptr<float>(), heads, D, x.stride(0),
                                                               x.stride(1));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------
// SwiGLU: y = silu(gate) * up, where gate and up are the two halves of one row
// of gu [N, 2I] (the model fuses the gate and up projections into one matmul).
// ---------------------------------------------------------------------------
template <typename T, int VEC>
__global__ void silu_mul_kernel(const T* __restrict__ gu, T* __restrict__ y, int64_t n_vec, int I_vec) {
  using V = Vec<T, VEC>;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_vec; i += stride) {
    const int64_t row = i / I_vec, c = i % I_vec;
    const V* src = reinterpret_cast<const V*>(gu) + row * 2 * I_vec;
    const V g = src[c], u = src[I_vec + c];
    V out;
#pragma unroll
    for (int k = 0; k < VEC; k++) {
      const float a = to_f(g.v[k]);
      out.v[k] = T(a / (1.f + __expf(-a)) * to_f(u.v[k]));
    }
    reinterpret_cast<V*>(y)[i] = out;
  }
}

torch::Tensor silu_mul(torch::Tensor gu) {
  CHECK_INPUT(gu);
  const int64_t two_i = gu.size(-1);
  TORCH_CHECK(two_i % 2 == 0, "silu_mul: last dim must be even");
  const int64_t I = two_i / 2;
  auto sizes = gu.sizes().vec();
  sizes.back() = I;
  auto y = torch::empty(sizes, gu.options());
  const int64_t n = y.numel();
  if (n == 0) return y;
  const c10::cuda::CUDAGuard guard(gu.device());
  const int threads = 256;
  DISPATCH_FLOAT_HALF(gu.scalar_type(), "silu_mul", [&] {
    constexpr int VEC = 16 / sizeof(scalar_t);
    if (I % VEC == 0 && aligned16(gu.data_ptr()) && aligned16(y.data_ptr())) {
      const int64_t nv = n / VEC;
      const int blocks = static_cast<int>(std::min<int64_t>((nv + threads - 1) / threads, num_sms() * 16));
      silu_mul_kernel<scalar_t, VEC><<<blocks, threads, 0, current_stream()>>>(gu.data_ptr<scalar_t>(),
                                                                              y.data_ptr<scalar_t>(), nv, I / VEC);
    } else {
      const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, num_sms() * 16));
      silu_mul_kernel<scalar_t, 1><<<blocks, threads, 0, current_stream()>>>(gu.data_ptr<scalar_t>(),
                                                                            y.data_ptr<scalar_t>(), n, I);
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
