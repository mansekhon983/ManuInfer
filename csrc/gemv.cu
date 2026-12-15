// Linear layer for decoding with a small batch (1 to 8 rows):
//
//     y[m, n] = act(scale[n] * sum_k x[m, k] * W[n, k] + bias[n])
//
// With so few rows, a linear layer is limited by how fast the weights can be
// read from memory, not by math. So this kernel is built around reading W as
// fast as possible:
//
//   - W is stored as rows [N, K], one row per output, so the K values that one
//     output needs are contiguous. One warp computes one output for all M rows.
//   - Each lane loads 16 bytes of W at a time, so a warp reads 512 contiguous
//     bytes per step. x is small and every warp reads the same values, so it
//     stays in the L1 and L2 caches.
//   - The bias add, and the GELU for the first MLP layer, happen in the same
//     kernel, which removes one more small launch per layer.
//
// W can be int8 with one float scale per output (this halves the bytes to read
// compared to fp16), or the same type as x (scale is then not used). The model
// uses int8 for the layers and fp16 for the LM head, which is much more
// sensitive to rounding (see bench/int8_accuracy.py). For the LM head the
// weight is the token embedding wte, which is already [vocab, C], so no copy is
// needed.

#include <type_traits>

#include "common.cuh"

__device__ __forceinline__ float gelu_tanh_w8(float v) {
  const float u = 0.7978845608028654f * (v + 0.044715f * v * v * v);
  return 0.5f * v * (1.f + tanhf(u));
}

// Turning small integers into floats with I2F runs at a quarter of the FMA rate
// on Turing, and these kernels do it for every weight. The exponent trick avoids
// it: putting an integer 0 <= u < 2^23 into the low bits of the bit pattern of
// 2^23 (0x4B000000) gives exactly the float 2^23 + u, so one OR and one FADD
// give u - offset, both at full rate.
__device__ __forceinline__ float u_to_f(uint32_t u, float minus) {
  return __int_as_float(0x4B000000u | u) - minus;
}

__device__ __forceinline__ float w_to_f(int8_t v) {
  return u_to_f(static_cast<uint32_t>(static_cast<uint8_t>(v) ^ 0x80u), 8388608.f + 128.f);
}
template <typename T>
__device__ __forceinline__ float w_to_f(T v) {
  return to_f(v);
}

// T: activation type. WT: weight type (int8_t or T).
template <typename T, typename WT, int M, bool GELU>
__global__ void __launch_bounds__(256)
    gemv_rows_kernel(const T* __restrict__ x, const WT* __restrict__ w, const float* __restrict__ scale,
                     const T* __restrict__ bias, T* __restrict__ y, int N, int K, int64_t x_stride,
                     int64_t y_stride) {
  constexpr int WV = 16 / sizeof(WT);  // weights per 16 byte load
  constexpr int XV = 16 / sizeof(T);   // activations per 16 byte load
  static_assert(WV % XV == 0, "a weight load must cover whole activation loads");
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n = blockIdx.x * (blockDim.x >> 5) + warp;
  if (n >= N) return;  // the whole warp leaves together

  const WT* wrow = w + static_cast<int64_t>(n) * K;
  float acc[M];
#pragma unroll
  for (int m = 0; m < M; m++) acc[m] = 0.f;

  for (int k0 = lane * WV; k0 < K; k0 += 32 * WV) {
    const Vec<WT, WV> wv = *reinterpret_cast<const Vec<WT, WV>*>(wrow + k0);
    float wf[WV];
#pragma unroll
    for (int i = 0; i < WV; i++) wf[i] = w_to_f(wv.v[i]);
#pragma unroll
    for (int m = 0; m < M; m++) {
      const T* xr = x + m * x_stride + k0;
#pragma unroll
      for (int c = 0; c < WV; c += XV) {
        const Vec<T, XV> xv = *reinterpret_cast<const Vec<T, XV>*>(xr + c);
#pragma unroll
        for (int i = 0; i < XV; i++) acc[m] += wf[c + i] * to_f(xv.v[i]);
      }
    }
  }

  const float s = scale ? scale[n] : 1.f;
  const float b = bias ? to_f(bias[n]) : 0.f;
#pragma unroll
  for (int m = 0; m < M; m++) {
    const float r = warp_sum(acc[m]);
    if (lane == 0) {
      float v = r * s + b;
      if (GELU) v = gelu_tanh_w8(v);
      y[m * y_stride + n] = T(v);
    }
  }
}

template <typename T, typename WT, int M>
static void launch_gemv(const torch::Tensor& x, const torch::Tensor& w, const float* scale, const T* bias,
                        torch::Tensor& y, bool gelu) {
  const int N = w.size(0), K = w.size(1);
  const int warps = 8;
  dim3 grid((N + warps - 1) / warps);
  const WT* wp = reinterpret_cast<const WT*>(w.data_ptr());
  if (gelu)
    gemv_rows_kernel<T, WT, M, true><<<grid, warps * 32, 0, current_stream()>>>(
        x.data_ptr<T>(), wp, scale, bias, y.data_ptr<T>(), N, K, x.stride(0), y.stride(0));
  else
    gemv_rows_kernel<T, WT, M, false><<<grid, warps * 32, 0, current_stream()>>>(
        x.data_ptr<T>(), wp, scale, bias, y.data_ptr<T>(), N, K, x.stride(0), y.stride(0));
}

template <typename T, typename WT>
static void dispatch_m(const torch::Tensor& x, const torch::Tensor& w, const float* scale, const T* bias,
                       torch::Tensor& y, bool gelu) {
  switch (x.size(0)) {
    case 1: launch_gemv<T, WT, 1>(x, w, scale, bias, y, gelu); break;
    case 2: launch_gemv<T, WT, 2>(x, w, scale, bias, y, gelu); break;
    case 3: launch_gemv<T, WT, 3>(x, w, scale, bias, y, gelu); break;
    case 4: launch_gemv<T, WT, 4>(x, w, scale, bias, y, gelu); break;
    case 5: launch_gemv<T, WT, 5>(x, w, scale, bias, y, gelu); break;
    case 6: launch_gemv<T, WT, 6>(x, w, scale, bias, y, gelu); break;
    case 7: launch_gemv<T, WT, 7>(x, w, scale, bias, y, gelu); break;
    default: launch_gemv<T, WT, 8>(x, w, scale, bias, y, gelu); break;
  }
}


// ---------------------------------------------------------------------------
// int4 weights: two 4-bit values per byte (low nibble first), stored as q + 8
// for q in [-8, 7], with one float scale per group of G inputs of each output:
//     W[n, k] = (nibble - 8) * scale[n, k / G]
// Each lane loads 16 bytes = 32 weights, all from the same group (G is a
// multiple of 32), sums their products, then applies the group scale once.
// ---------------------------------------------------------------------------
// Each warp computes R outputs at once and issues the R weight loads of a step
// before using any of them. An int4 row is short (1 KB for K = 2048), so with
// one output per warp too few loads are in flight to keep DRAM busy: Nsight
// Compute showed 53% of DRAM bandwidth with R = 1.
template <typename T, int M, int R, bool GELU>
__global__ void __launch_bounds__(256)
    gemv_int4_kernel(const T* __restrict__ x, const uint8_t* __restrict__ w, const float* __restrict__ scale,
                     const T* __restrict__ bias, T* __restrict__ y, int N, int K, int G, int64_t x_stride,
                     int64_t y_stride) {
  constexpr int XV = 16 / sizeof(T);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n0 = (blockIdx.x * (blockDim.x >> 5) + warp) * R;
  if (n0 >= N) return;
  float acc[R][M];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int m = 0; m < M; m++) acc[r][m] = 0.f;

  for (int k0 = lane * 32; k0 < K; k0 += 32 * 32) {
    uint4 wb[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
      const int n = min(n0 + r, N - 1);  // rows past N repeat the last one, their result is not stored
      wb[r] = *reinterpret_cast<const uint4*>(w + static_cast<int64_t>(n) * (K / 2) + k0 / 2);
    }
    float xf[M][32];
#pragma unroll
    for (int m = 0; m < M; m++) {
      const T* xr = x + m * x_stride + k0;
#pragma unroll
      for (int c = 0; c < 32; c += XV) {
        const Vec<T, XV> xv = *reinterpret_cast<const Vec<T, XV>*>(xr + c);
#pragma unroll
        for (int i = 0; i < XV; i++) xf[m][c + i] = to_f(xv.v[i]);
      }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
      const int n = min(n0 + r, N - 1);
      const float s = scale[static_cast<int64_t>(n) * (K / G) + k0 / G];
      const uint32_t words[4] = {wb[r].x, wb[r].y, wb[r].z, wb[r].w};
#pragma unroll
      for (int m = 0; m < M; m++) {
        float part = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++)
#pragma unroll
          for (int j = 0; j < 8; j++)
            part += u_to_f((words[i] >> (4 * j)) & 0xFu, 8388608.f + 8.f) * xf[m][8 * i + j];
        acc[r][m] += part * s;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; r++) {
    const int n = n0 + r;
    const float b = (bias && n < N) ? to_f(bias[n]) : 0.f;
#pragma unroll
    for (int m = 0; m < M; m++) {
      const float v0 = warp_sum(acc[r][m]);
      if (lane == 0 && n < N) {
        float v = v0 + b;
        if (GELU) v = gelu_tanh_w8(v);
        y[m * y_stride + n] = T(v);
      }
    }
  }
}

template <typename T, int M>
static void launch_int4(const torch::Tensor& x, const torch::Tensor& w, const float* scale, int G, const T* bias,
                        torch::Tensor& y, bool gelu) {
  const int N = w.size(0), K = w.size(1) * 2;
  // 4 rows per warp for 1 or 2 activation rows; fewer when M is large, so the
  // x values and accumulators still fit in registers.
  constexpr int R = M <= 2 ? 4 : (M <= 4 ? 2 : 1);
  dim3 grid((N + 8 * R - 1) / (8 * R));
  if (gelu)
    gemv_int4_kernel<T, M, R, true><<<grid, 256, 0, current_stream()>>>(
        x.data_ptr<T>(), w.data_ptr<uint8_t>(), scale, bias, y.data_ptr<T>(), N, K, G, x.stride(0), y.stride(0));
  else
    gemv_int4_kernel<T, M, R, false><<<grid, 256, 0, current_stream()>>>(
        x.data_ptr<T>(), w.data_ptr<uint8_t>(), scale, bias, y.data_ptr<T>(), N, K, G, x.stride(0), y.stride(0));
}

template <typename T>
static void dispatch_int4(const torch::Tensor& x, const torch::Tensor& w, const float* scale, int G, const T* bias,
                          torch::Tensor& y, bool gelu) {
  switch (x.size(0)) {
    case 1: launch_int4<T, 1>(x, w, scale, G, bias, y, gelu); break;
    case 2: launch_int4<T, 2>(x, w, scale, G, bias, y, gelu); break;
    case 3: launch_int4<T, 3>(x, w, scale, G, bias, y, gelu); break;
    case 4: launch_int4<T, 4>(x, w, scale, G, bias, y, gelu); break;
    case 5: launch_int4<T, 5>(x, w, scale, G, bias, y, gelu); break;
    case 6: launch_int4<T, 6>(x, w, scale, G, bias, y, gelu); break;
    case 7: launch_int4<T, 7>(x, w, scale, G, bias, y, gelu); break;
    default: launch_int4<T, 8>(x, w, scale, G, bias, y, gelu); break;
  }
}

// x: [M, K] with M from 1 to 8, rows 16 byte aligned.
// w: [N, K], int8 (then scale [N] float32 is needed) or the same dtype as x.
// bias: [N] or None. Returns [M, N].
torch::Tensor gemv_linear(torch::Tensor x, torch::Tensor w, c10::optional<torch::Tensor> scale,
                          c10::optional<torch::Tensor> bias, bool gelu) {
  CHECK_CUDA(x);
  CHECK_LAST_DIM_CONTIG(x);
  CHECK_INPUT(w);
  if (w.scalar_type() == at::kByte) {
    // int4: w is [N, K / 2] packed, scale is [N, K / G] float32
    TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == 2 * w.size(1), "gemv_linear: int4 w must be [N, K/2]");
    const int M = x.size(0), N = w.size(0), K = x.size(1);
    TORCH_CHECK(M >= 1 && M <= 8, "gemv_linear: supports 1 to 8 rows, got ", M);
    TORCH_CHECK(scale.has_value() && scale->scalar_type() == at::kFloat && scale->dim() == 2 && scale->size(0) == N,
                "gemv_linear: int4 weights need a [N, K / G] float32 scale");
    CHECK_INPUT(scale.value());
    const int G = K / scale->size(1);
    TORCH_CHECK(G * scale->size(1) == K && G % 32 == 0, "gemv_linear: int4 group size must be a multiple of 32");
    TORCH_CHECK(aligned16(x.data_ptr()) && (x.stride(0) * x.element_size()) % 16 == 0 && aligned16(w.data_ptr()) &&
                    (K / 2) % 16 == 0,
                "gemv_linear: inputs must be 16 byte aligned");
    if (bias.has_value()) {
      CHECK_INPUT(bias.value());
      TORCH_CHECK(bias->numel() == N && bias->scalar_type() == x.scalar_type(), "gemv_linear: bad bias");
    }
    auto y = torch::empty({M, N}, x.options());
    const c10::cuda::CUDAGuard guard(x.device());
    DISPATCH_FLOAT_HALF(x.scalar_type(), "gemv_linear_int4", [&] {
      dispatch_int4<scalar_t>(x, w, scale->data_ptr<float>(), G,
                              bias.has_value() ? bias->data_ptr<scalar_t>() : nullptr, y, gelu);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
  }
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && x.size(1) == w.size(1), "gemv_linear: x must be [M, K], w [N, K]");
  const int M = x.size(0), N = w.size(0), K = w.size(1);
  const bool quant = w.scalar_type() == at::kChar;
  TORCH_CHECK(quant || w.scalar_type() == x.scalar_type(), "gemv_linear: w must be int8 or match x");
  TORCH_CHECK(M >= 1 && M <= 8, "gemv_linear: supports 1 to 8 rows, got ", M);
  TORCH_CHECK((K * w.element_size()) % 16 == 0, "gemv_linear: weight rows must be a multiple of 16 bytes");
  TORCH_CHECK(aligned16(x.data_ptr()) && (x.stride(0) * x.element_size()) % 16 == 0 && aligned16(w.data_ptr()),
              "gemv_linear: inputs must be 16 byte aligned");
  if (quant) {
    TORCH_CHECK(scale.has_value(), "gemv_linear: int8 weights need a scale");
    CHECK_INPUT(scale.value());
    TORCH_CHECK(scale->scalar_type() == at::kFloat && scale->numel() == N, "gemv_linear: scale must be [N] float32");
  }
  if (bias.has_value()) {
    CHECK_INPUT(bias.value());
    TORCH_CHECK(bias->numel() == N && bias->scalar_type() == x.scalar_type(), "gemv_linear: bad bias");
  }
  auto y = torch::empty({M, N}, x.options());
  const c10::cuda::CUDAGuard guard(x.device());
  DISPATCH_FLOAT_HALF(x.scalar_type(), "gemv_linear", [&] {
    const float* sp = quant ? scale->data_ptr<float>() : nullptr;
    const scalar_t* bp = bias.has_value() ? bias->data_ptr<scalar_t>() : nullptr;
    if (quant)
      dispatch_m<scalar_t, int8_t>(x, w, sp, bp, y, gelu);
    else
      dispatch_m<scalar_t, scalar_t>(x, w, sp, bp, y, gelu);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
