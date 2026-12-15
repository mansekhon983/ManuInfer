// LayerNorm, and a fused version that also does the residual add:
//     residual = residual + x
//     y = layernorm(residual)
// The fused version saves a full read and write of the activations compared to
// running the add and the norm as two kernels.
//
// There are two versions.
//
// impl 1, block per row. One block of threads owns a row. The row is staged in
// shared memory and the block does three block-wide reductions. This was the
// first version. Nsight Compute showed it reaching only about a third of DRAM
// bandwidth at GPT-2 sizes: a 768 wide row gives each of the 256 threads only 3
// values, so the time goes to __syncthreads and reduction steps instead of to
// loading data.
//
// impl 2, warp per row. One warp owns a row. Each lane loads 16 bytes at a time
// and keeps its part of the row in registers, and the reductions are warp
// shuffles with no shared memory and no __syncthreads. Needs the row length to
// be a multiple of 32 * (values per 16 bytes) and small enough to fit in
// registers. Used automatically when it applies.

#include "common.cuh"

template <typename T, bool ADD>
__global__ void layernorm_block_kernel(const T* __restrict__ x, T* __restrict__ residual,
                                       const T* __restrict__ w, const T* __restrict__ b,
                                       T* __restrict__ y, int C, float eps) {
  extern __shared__ float row[];
  const size_t base = static_cast<size_t>(blockIdx.x) * C;

  float sum = 0.f;
  for (int i = threadIdx.x; i < C; i += blockDim.x) {
    float v = to_f(x[base + i]);
    if (ADD) {
      // Round to T before using it so the result is the same as the unfused
      // version, where the residual is stored in T first.
      const T r = T(v + to_f(residual[base + i]));
      residual[base + i] = r;
      v = to_f(r);
    }
    row[i] = v;
    sum += v;
  }
  const float mean = block_sum(sum) / C;

  float sq = 0.f;
  for (int i = threadIdx.x; i < C; i += blockDim.x) {
    const float d = row[i] - mean;
    sq += d * d;
  }
  const float rstd = rsqrtf(block_sum(sq) / C + eps);

  for (int i = threadIdx.x; i < C; i += blockDim.x) {
    y[base + i] = T((row[i] - mean) * rstd * to_f(w[i]) + to_f(b[i]));
  }
}

// MAX_ITERS is the most 16 byte loads one lane does per row.
template <typename T, int VEC, int MAX_ITERS, bool ADD>
__global__ void layernorm_warp_kernel(const T* __restrict__ x, T* __restrict__ residual,
                                      const T* __restrict__ w, const T* __restrict__ b,
                                      T* __restrict__ y, int rows, int C, float eps) {
  using V = Vec<T, VEC>;
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (row >= rows) return;  // whole warp leaves together, there is no block sync
  const int iters = C / (32 * VEC);
  const size_t base = static_cast<size_t>(row) * C;
  const V* xr = reinterpret_cast<const V*>(x + base);
  V* rr = ADD ? reinterpret_cast<V*>(residual + base) : nullptr;

  float vals[MAX_ITERS * VEC];
  float sum = 0.f;
#pragma unroll
  for (int it = 0; it < MAX_ITERS; it++) {
    if (it < iters) {
      const V xv = xr[it * 32 + lane];
      if (ADD) {
        V rv = rr[it * 32 + lane];
#pragma unroll
        for (int i = 0; i < VEC; i++) {
          rv.v[i] = T(to_f(xv.v[i]) + to_f(rv.v[i]));
          vals[it * VEC + i] = to_f(rv.v[i]);
        }
        rr[it * 32 + lane] = rv;
      } else {
#pragma unroll
        for (int i = 0; i < VEC; i++) vals[it * VEC + i] = to_f(xv.v[i]);
      }
#pragma unroll
      for (int i = 0; i < VEC; i++) sum += vals[it * VEC + i];
    }
  }
  const float mean = warp_sum(sum) / C;

  float sq = 0.f;
#pragma unroll
  for (int it = 0; it < MAX_ITERS; it++) {
    if (it < iters) {
#pragma unroll
      for (int i = 0; i < VEC; i++) {
        const float d = vals[it * VEC + i] - mean;
        sq += d * d;
      }
    }
  }
  const float rstd = rsqrtf(warp_sum(sq) / C + eps);

  const V* wv = reinterpret_cast<const V*>(w);
  const V* bv = reinterpret_cast<const V*>(b);
  V* yr = reinterpret_cast<V*>(y + base);
#pragma unroll
  for (int it = 0; it < MAX_ITERS; it++) {
    if (it < iters) {
      const V wi = wv[it * 32 + lane], bi = bv[it * 32 + lane];
      V out;
#pragma unroll
      for (int i = 0; i < VEC; i++)
        out.v[i] = T((vals[it * VEC + i] - mean) * rstd * to_f(wi.v[i]) + to_f(bi.v[i]));
      yr[it * 32 + lane] = out;
    }
  }
}

constexpr int LN_MAX_ITERS = 8;

template <typename T>
static bool warp_path_ok(int C, const std::vector<const void*>& ptrs) {
  constexpr int VEC = 16 / sizeof(T);
  if (C % (32 * VEC) != 0 || C / (32 * VEC) > LN_MAX_ITERS) return false;
  for (auto p : ptrs)
    if (p && !aligned16(p)) return false;
  return true;
}

template <typename T, bool ADD>
static void launch_layernorm(const T* x, T* residual, const T* w, const T* b, T* y, int rows, int C,
                             float eps, int64_t impl) {
  const bool warp_ok = warp_path_ok<T>(C, {x, residual, w, b, y});
  TORCH_CHECK(impl != 2 || warp_ok, "layernorm impl 2 does not support this size or alignment");
  const bool use_warp = impl == 2 || (impl == 0 && warp_ok);
  auto stream = current_stream();
  if (use_warp) {
    constexpr int VEC = 16 / sizeof(T);
    const int threads = 128;  // 4 rows per block
    const int blocks = (rows + 3) / 4;
    layernorm_warp_kernel<T, VEC, LN_MAX_ITERS, ADD>
        <<<blocks, threads, 0, stream>>>(x, residual, w, b, y, rows, C, eps);
  } else {
    int threads = 64;
    while (threads < 1024 && threads * 4 < C) threads *= 2;
    layernorm_block_kernel<T, ADD><<<rows, threads, C * sizeof(float), stream>>>(x, residual, w, b, y, C, eps);
  }
}

// impl: 0 picks automatically, 1 block per row, 2 warp per row.
torch::Tensor layernorm(torch::Tensor x, torch::Tensor w, torch::Tensor b, double eps, int64_t impl) {
  CHECK_INPUT(x);
  CHECK_INPUT(w);
  CHECK_INPUT(b);
  const int C = x.size(-1);
  TORCH_CHECK(C <= 12288, "layernorm: hidden size too large for shared memory");
  const int rows = x.numel() / C;
  auto y = torch::empty_like(x);
  if (rows == 0) return y;
  const c10::cuda::CUDAGuard guard(x.device());
  DISPATCH_FLOAT_HALF(x.scalar_type(), "layernorm", [&] {
    launch_layernorm<scalar_t, false>(x.data_ptr<scalar_t>(), nullptr, w.data_ptr<scalar_t>(),
                                      b.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), rows, C,
                                      static_cast<float>(eps), impl);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

// residual is updated in place. Returns layernorm(residual + x).
torch::Tensor fused_add_layernorm(torch::Tensor x, torch::Tensor residual, torch::Tensor w,
                                  torch::Tensor b, double eps, int64_t impl) {
  CHECK_INPUT(x);
  CHECK_INPUT(residual);
  CHECK_INPUT(w);
  CHECK_INPUT(b);
  TORCH_CHECK(x.sizes() == residual.sizes(), "fused_add_layernorm: shape mismatch");
  const int C = x.size(-1);
  TORCH_CHECK(C <= 12288, "fused_add_layernorm: hidden size too large for shared memory");
  const int rows = x.numel() / C;
  auto y = torch::empty_like(x);
  if (rows == 0) return y;
  const c10::cuda::CUDAGuard guard(x.device());
  DISPATCH_FLOAT_HALF(x.scalar_type(), "fused_add_layernorm", [&] {
    launch_layernorm<scalar_t, true>(x.data_ptr<scalar_t>(), residual.data_ptr<scalar_t>(),
                                     w.data_ptr<scalar_t>(), b.data_ptr<scalar_t>(),
                                     y.data_ptr<scalar_t>(), rows, C, static_cast<float>(eps), impl);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
