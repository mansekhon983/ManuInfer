// Fused bias add + GELU, and a row softmax.

#include "common.cuh"

// GPT-2 uses the tanh approximation of GELU.
__device__ __forceinline__ float gelu_tanh(float v) {
  const float u = 0.7978845608028654f * (v + 0.044715f * v * v * v);
  return 0.5f * v * (1.f + tanhf(u));
}

// y = gelu(x + b), with b broadcast over the rows. Doing the bias add here means
// the matmul before it can skip its bias, and the activations are only read and
// written once.
template <typename T>
__global__ void bias_gelu_kernel(const T* __restrict__ x, const T* __restrict__ b,
                                 T* __restrict__ y, int64_t n, int N) {
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
    y[i] = T(gelu_tanh(to_f(x[i]) + to_f(b[i % N])));
  }
}

// Same, with 16 byte loads and stores. N must be a multiple of VEC.
template <typename T, int VEC>
__global__ void bias_gelu_vec_kernel(const T* __restrict__ x, const T* __restrict__ b,
                                     T* __restrict__ y, int64_t nv, int Nv) {
  using V = Vec<T, VEC>;
  const V* xv = reinterpret_cast<const V*>(x);
  const V* bv = reinterpret_cast<const V*>(b);
  V* yv = reinterpret_cast<V*>(y);
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < nv; i += stride) {
    const V a = xv[i];
    const V c = bv[i % Nv];
    V out;
#pragma unroll
    for (int k = 0; k < VEC; k++) out.v[k] = T(gelu_tanh(to_f(a.v[k]) + to_f(c.v[k])));
    yv[i] = out;
  }
}

torch::Tensor bias_gelu(torch::Tensor x, torch::Tensor b) {
  CHECK_INPUT(x);
  CHECK_INPUT(b);
  const int N = x.size(-1);
  TORCH_CHECK(b.numel() == N, "bias_gelu: bias size must match the last dim");
  auto y = torch::empty_like(x);
  const int64_t n = x.numel();
  if (n == 0) return y;
  const c10::cuda::CUDAGuard guard(x.device());
  const int threads = 256;
  const int max_blocks = num_sms() * 16;

  DISPATCH_FLOAT_HALF(x.scalar_type(), "bias_gelu", [&] {
    constexpr int VEC = 16 / sizeof(scalar_t);
    const scalar_t* xp = x.data_ptr<scalar_t>();
    const scalar_t* bp = b.data_ptr<scalar_t>();
    scalar_t* yp = y.data_ptr<scalar_t>();
    if (N % VEC == 0 && aligned16(xp) && aligned16(bp) && aligned16(yp)) {
      const int64_t nv = n / VEC;
      const int blocks = static_cast<int>(std::min<int64_t>((nv + threads - 1) / threads, max_blocks));
      bias_gelu_vec_kernel<scalar_t, VEC><<<blocks, threads, 0, current_stream()>>>(xp, bp, yp, nv, N / VEC);
    } else {
      const int blocks = static_cast<int>(std::min<int64_t>((n + threads - 1) / threads, max_blocks));
      bias_gelu_kernel<scalar_t><<<blocks, threads, 0, current_stream()>>>(xp, bp, yp, n, N);
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

// Merge two running (max, sum of exp) pairs into one.
__device__ __forceinline__ void softmax_merge(float& m, float& s, float m2, float s2) {
  const float mn = fmaxf(m, m2);
  if (mn == -INFINITY) return;  // both sides are empty
  s = s * __expf(m - mn) + s2 * __expf(m2 - mn);
  m = mn;
}

// impl 1: one block per row, any row length.
// The first pass finds the max and the sum together (the "online softmax"
// trick), then a second pass writes the output, so the row is read twice.
template <typename T>
__global__ void softmax_block_kernel(const T* __restrict__ x, T* __restrict__ y, int N, float scale) {
  const size_t base = static_cast<size_t>(blockIdx.x) * N;
  float m = -INFINITY, s = 0.f;
  for (int i = threadIdx.x; i < N; i += blockDim.x) {
    const float v = to_f(x[base + i]) * scale;
    if (v > m) {
      s = s * __expf(m - v) + 1.f;
      m = v;
    } else {
      s += __expf(v - m);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float m2 = __shfl_xor_sync(0xffffffff, m, o);
    const float s2 = __shfl_xor_sync(0xffffffff, s, o);
    softmax_merge(m, s, m2, s2);
  }
  __shared__ float sm[32], ss[32];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
  if (lane == 0) {
    sm[wid] = m;
    ss[wid] = s;
  }
  __syncthreads();
  if (wid == 0) {
    m = lane < nw ? sm[lane] : -INFINITY;
    s = lane < nw ? ss[lane] : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float m2 = __shfl_xor_sync(0xffffffff, m, o);
      const float s2 = __shfl_xor_sync(0xffffffff, s, o);
      softmax_merge(m, s, m2, s2);
    }
    if (lane == 0) {
      sm[0] = m;
      ss[0] = s;
    }
  }
  __syncthreads();
  m = sm[0];
  const float inv = 1.f / ss[0];
  for (int i = threadIdx.x; i < N; i += blockDim.x) {
    y[base + i] = T(__expf(to_f(x[base + i]) * scale - m) * inv);
  }
}

// impl 2: one warp per row, row kept in registers, 16 byte loads.
// The row is read from memory once and written once, and the reductions are
// warp shuffles only.
template <typename T, int VEC, int MAX_ITERS>
__global__ void softmax_warp_kernel(const T* __restrict__ x, T* __restrict__ y, int rows, int N,
                                    float scale) {
  using V = Vec<T, VEC>;
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const int iters = N / (32 * VEC);
  const V* xr = reinterpret_cast<const V*>(x + static_cast<size_t>(row) * N);
  V* yr = reinterpret_cast<V*>(y + static_cast<size_t>(row) * N);

  float vals[MAX_ITERS * VEC];
  float m = -INFINITY;
#pragma unroll
  for (int it = 0; it < MAX_ITERS; it++) {
    if (it < iters) {
      const V v = xr[it * 32 + lane];
#pragma unroll
      for (int i = 0; i < VEC; i++) {
        vals[it * VEC + i] = to_f(v.v[i]) * scale;
        m = fmaxf(m, vals[it * VEC + i]);
      }
    }
  }
  m = warp_max(m);
  float s = 0.f;
#pragma unroll
  for (int it = 0; it < MAX_ITERS; it++) {
    if (it < iters) {
#pragma unroll
      for (int i = 0; i < VEC; i++) {
        vals[it * VEC + i] = __expf(vals[it * VEC + i] - m);
        s += vals[it * VEC + i];
      }
    }
  }
  const float inv = 1.f / warp_sum(s);
#pragma unroll
  for (int it = 0; it < MAX_ITERS; it++) {
    if (it < iters) {
      V out;
#pragma unroll
      for (int i = 0; i < VEC; i++) out.v[i] = T(vals[it * VEC + i] * inv);
      yr[it * 32 + lane] = out;
    }
  }
}

constexpr int SM_MAX_ITERS = 8;

// impl: 0 picks automatically, 1 block per row, 2 warp per row.
torch::Tensor softmax(torch::Tensor x, double scale, int64_t impl) {
  CHECK_INPUT(x);
  const int N = x.size(-1);
  const int rows = x.numel() / N;
  auto y = torch::empty_like(x);
  if (rows == 0) return y;
  const c10::cuda::CUDAGuard guard(x.device());
  DISPATCH_FLOAT_HALF(x.scalar_type(), "softmax", [&] {
    constexpr int VEC = 16 / sizeof(scalar_t);
    const scalar_t* xp = x.data_ptr<scalar_t>();
    scalar_t* yp = y.data_ptr<scalar_t>();
    const bool warp_ok = N % (32 * VEC) == 0 && N / (32 * VEC) <= SM_MAX_ITERS && aligned16(xp) &&
                         aligned16(yp);
    TORCH_CHECK(impl != 2 || warp_ok, "softmax impl 2 does not support this size or alignment");
    if (impl == 2 || (impl == 0 && warp_ok)) {
      softmax_warp_kernel<scalar_t, VEC, SM_MAX_ITERS>
          <<<(rows + 3) / 4, 128, 0, current_stream()>>>(xp, yp, rows, N, static_cast<float>(scale));
    } else {
      int threads = 32;
      while (threads < 1024 && threads * 4 < N) threads *= 2;
      softmax_block_kernel<scalar_t><<<rows, threads, 0, current_stream()>>>(xp, yp, N, static_cast<float>(scale));
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
