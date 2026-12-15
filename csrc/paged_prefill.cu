// Attention for new tokens of sequences whose earlier tokens may already be in
// the paged KV cache ("extend" attention).
//
// It covers every step that is not a plain one token decode:
//   - prefill of a whole prompt (nothing cached yet)
//   - chunked prefill (earlier chunks of the prompt are cached)
//   - prefill after a prefix cache hit (the shared prefix is cached)
//   - verifying draft tokens in speculative decoding (k + 1 new tokens)
//
// Inputs, for B sequences:
//   q            [N, H, D], the new tokens of all sequences packed one after
//                another. Sequence b owns rows cu_seqlens_q[b] to cu_seqlens_q[b + 1].
//   key_cache,   [num_blocks, Hkv, block_size, D], fp16/fp32 or int8 with scales.
//   value_cache  The keys and values of the new tokens must already be written.
//   block_tables [B, max_blocks]
//   context_lens [B], number of tokens of sequence b in the cache, new ones included.
//
// New token i of sequence b (q_len L) sits at position ctx - L + i and attends
// to cache positions 0 .. ctx - L + i (causal).
//
// Two versions, like flash_attn.cu:
//   impl 1: FP32 cores, one thread per query row (any dtype, head dim 32 to 128).
//   impl 2: tensor cores (mma.sync), fp16 queries, head dim 64 or 128. Same design
//           as flash_fwd_mma_kernel, except that the K and V tiles are gathered
//           from the paged cache through the block table, and an int8 cache is
//           turned back into fp16 while the tile is staged in shared memory.

#include <type_traits>

#include "common.cuh"
#include "mma.cuh"

namespace {

struct ExtendArgs {
  const int* cu_seqlens_q;
  const int* context_lens;
  const int* block_tables;
  int max_blocks;
  int H, Hkv, block_size;
  int64_t q_stride_n, q_stride_h, o_stride_n, o_stride_h;
};

__device__ __forceinline__ int64_t kv_row(const ExtendArgs& a, const int* bt, int j, int hk, int D) {
  const int64_t blk = bt[j / a.block_size];
  return ((blk * a.Hkv + hk) * a.block_size + j % a.block_size) * D;
}

__device__ __forceinline__ int64_t kv_scale_idx(const ExtendArgs& a, const int* bt, int j, int hk) {
  const int64_t blk = bt[j / a.block_size];
  return (blk * a.Hkv + hk) * a.block_size + j % a.block_size;
}

// ---------------------------------------------------------------------------
// impl 1: FP32 cores
// ---------------------------------------------------------------------------
template <typename T, typename C, int D, int BR, int BC>
__global__ void __launch_bounds__(BR)
    extend_attn_kernel(T* __restrict__ out, const T* __restrict__ q, const C* __restrict__ kc,
                       const C* __restrict__ vc, const float* __restrict__ ks, const float* __restrict__ vs,
                       ExtendArgs a, float scale) {
  constexpr bool QUANT = std::is_same<C, int8_t>::value;
  __shared__ float Ks[BC][D];
  __shared__ float Vs[BC][D];

  const int b = blockIdx.y / a.H, h = blockIdx.y % a.H;
  const int hk = h / (a.H / a.Hkv);
  const int q_start = a.cu_seqlens_q[b];
  const int L = a.cu_seqlens_q[b + 1] - q_start;
  if (blockIdx.x * BR >= L) return;  // this sequence has fewer new tokens than the longest one
  const int ctx = a.context_lens[b];
  const int* bt = a.block_tables + static_cast<int64_t>(b) * a.max_blocks;

  const int qi = blockIdx.x * BR + threadIdx.x;
  const bool valid = qi < L;
  const int pos = ctx - L + qi;  // position of this query in the sequence

  float qr[D], acc[D];
  const T* qp = q + (q_start + qi) * a.q_stride_n + h * a.q_stride_h;
#pragma unroll
  for (int d = 0; d < D; d++) {
    qr[d] = valid ? to_f(qp[d]) * scale : 0.f;
    acc[d] = 0.f;
  }
  float m = -INFINITY, l = 0.f;
  const int kv_end = min(ctx, ctx - L + static_cast<int>(blockIdx.x + 1) * BR);

  for (int j0 = 0; j0 < kv_end; j0 += BC) {
    for (int idx = threadIdx.x; idx < BC * D; idx += BR) {
      const int r = idx / D, c = idx % D;
      const int j = j0 + r;
      float kvk = 0.f, kvv = 0.f;
      if (j < ctx) {
        const int64_t row = kv_row(a, bt, j, hk, D);
        kvk = to_f(kc[row + c]);
        kvv = to_f(vc[row + c]);
        if (QUANT) {
          const int64_t si = kv_scale_idx(a, bt, j, hk);
          kvk *= ks[si];
          kvv *= vs[si];
        }
      }
      Ks[r][c] = kvk;
      Vs[r][c] = kvv;
    }
    __syncthreads();
    if (valid) {
      float s[BC];
      float tile_max = -INFINITY;
#pragma unroll
      for (int jj = 0; jj < BC; jj++) {
        float dot = 0.f;
#pragma unroll
        for (int d = 0; d < D; d++) dot += qr[d] * Ks[jj][d];
        const int j = j0 + jj;
        s[jj] = (j < ctx && j <= pos) ? dot : -INFINITY;
        tile_max = fmaxf(tile_max, s[jj]);
      }
      if (tile_max > -INFINITY) {
        const float m_new = fmaxf(m, tile_max);
        const float corr = __expf(m - m_new);
        l *= corr;
#pragma unroll
        for (int d = 0; d < D; d++) acc[d] *= corr;
#pragma unroll
        for (int jj = 0; jj < BC; jj++) {
          const float p = __expf(s[jj] - m_new);
          l += p;
#pragma unroll
          for (int d = 0; d < D; d++) acc[d] += p * Vs[jj][d];
        }
        m = m_new;
      }
    }
    __syncthreads();
  }
  if (valid) {
    T* op = out + (q_start + qi) * a.o_stride_n + h * a.o_stride_h;
    const float inv = 1.f / l;
#pragma unroll
    for (int d = 0; d < D; d++) op[d] = T(acc[d] * inv);
  }
}

// ---------------------------------------------------------------------------
// impl 2: tensor cores. See flash_attn.cu for how the mma fragments are used.
// ---------------------------------------------------------------------------
constexpr int XA_BR = 64, XA_BC = 64, XA_NT = 128;

template <int D, typename C>
__global__ void __launch_bounds__(XA_NT)
    extend_attn_mma_kernel(__half* __restrict__ out, const __half* __restrict__ q, const C* __restrict__ kc,
                           const C* __restrict__ vc, const float* __restrict__ ks, const float* __restrict__ vs,
                           ExtendArgs a, float scale_log2) {
  constexpr bool QUANT = std::is_same<C, int8_t>::value;
  constexpr int LD = D + 8;
  __shared__ __align__(16) __half Ks[XA_BC * LD];
  __shared__ __align__(16) __half Vs[XA_BC * LD];

  const int b = blockIdx.y / a.H, h = blockIdx.y % a.H;
  const int hk = h / (a.H / a.Hkv);
  const int q_start = a.cu_seqlens_q[b];
  const int L = a.cu_seqlens_q[b + 1] - q_start;
  const int q0 = blockIdx.x * XA_BR;
  if (q0 >= L) return;
  const int ctx = a.context_lens[b];
  const int offset = ctx - L;
  const int* bt = a.block_tables + static_cast<int64_t>(b) * a.max_blocks;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int r0 = q0 + warp * 16 + g, r1 = r0 + 8;  // rows within this sequence's new tokens

  const __half* qbase = q + static_cast<int64_t>(q_start) * a.q_stride_n + h * a.q_stride_h;
  uint32_t qa[D / 8][2];
#pragma unroll
  for (int kc8 = 0; kc8 < D / 8; kc8++) {
    const int col = kc8 * 8 + t * 2;
    qa[kc8][0] = r0 < L ? *reinterpret_cast<const uint32_t*>(qbase + r0 * a.q_stride_n + col) : 0u;
    qa[kc8][1] = r1 < L ? *reinterpret_cast<const uint32_t*>(qbase + r1 * a.q_stride_n + col) : 0u;
  }

  float oacc[D / 8][4];
#pragma unroll
  for (int nd = 0; nd < D / 8; nd++)
#pragma unroll
    for (int i = 0; i < 4; i++) oacc[nd][i] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  const int kv_end = min(ctx, offset + q0 + XA_BR);

  for (int j0 = 0; j0 < kv_end; j0 += XA_BC) {
    // Gather the K and V rows of this tile from the paged cache, 8 values per step.
    for (int idx = tid; idx < XA_BC * D / 8; idx += XA_NT) {
      const int r = idx / (D / 8), c = (idx % (D / 8)) * 8;
      const int j = j0 + r;
      uint4 k8 = make_uint4(0, 0, 0, 0), v8 = make_uint4(0, 0, 0, 0);
      if (j < ctx) {
        const int64_t row = kv_row(a, bt, j, hk, D) + c;
        if (QUANT) {
          const int64_t si = kv_scale_idx(a, bt, j, hk);
          const float sk = ks[si], sv = vs[si];
          const Vec<int8_t, 8> kq = *reinterpret_cast<const Vec<int8_t, 8>*>(kc + row);
          const Vec<int8_t, 8> vq = *reinterpret_cast<const Vec<int8_t, 8>*>(vc + row);
          uint32_t* kw = reinterpret_cast<uint32_t*>(&k8);
          uint32_t* vw = reinterpret_cast<uint32_t*>(&v8);
#pragma unroll
          for (int i = 0; i < 4; i++) {
            kw[i] = pack_half2(kq.v[2 * i] * sk, kq.v[2 * i + 1] * sk);
            vw[i] = pack_half2(vq.v[2 * i] * sv, vq.v[2 * i + 1] * sv);
          }
        } else {
          k8 = *reinterpret_cast<const uint4*>(kc + row);
          v8 = *reinterpret_cast<const uint4*>(vc + row);
        }
      }
      *reinterpret_cast<uint4*>(&Ks[r * LD + c]) = k8;
      *reinterpret_cast<uint4*>(&Vs[r * LD + c]) = v8;
    }
    __syncthreads();

    float s[XA_BC / 8][4];
#pragma unroll
    for (int nc = 0; nc < XA_BC / 8; nc++) {
#pragma unroll
      for (int i = 0; i < 4; i++) s[nc][i] = 0.f;
#pragma unroll
      for (int kc8 = 0; kc8 < D / 8; kc8++) {
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&Ks[(nc * 8 + g) * LD + kc8 * 8 + t * 2]);
        mma_m16n8k8(s[nc], qa[kc8][0], qa[kc8][1], b0);
      }
    }

    float tmax0 = -INFINITY, tmax1 = -INFINITY;
#pragma unroll
    for (int nc = 0; nc < XA_BC / 8; nc++) {
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int key = j0 + nc * 8 + t * 2 + (i & 1);
        const int row = i < 2 ? r0 : r1;
        const bool ok = key < ctx && key <= offset + row;
        const float val = ok ? s[nc][i] * scale_log2 : -INFINITY;
        s[nc][i] = val;
        if (i < 2) tmax0 = fmaxf(tmax0, val);
        else tmax1 = fmaxf(tmax1, val);
      }
    }
#pragma unroll
    for (int off = 1; off <= 2; off <<= 1) {
      tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffff, tmax0, off));
      tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffff, tmax1, off));
    }
    const float mn0 = fmaxf(m0, tmax0), mn1 = fmaxf(m1, tmax1);
    const float corr0 = mn0 == -INFINITY ? 1.f : exp2f(m0 - mn0);
    const float corr1 = mn1 == -INFINITY ? 1.f : exp2f(m1 - mn1);

    uint32_t pa[XA_BC / 8][2];
    float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
    for (int nc = 0; nc < XA_BC / 8; nc++) {
      const float p0 = mn0 == -INFINITY ? 0.f : exp2f(s[nc][0] - mn0);
      const float p1 = mn0 == -INFINITY ? 0.f : exp2f(s[nc][1] - mn0);
      const float p2 = mn1 == -INFINITY ? 0.f : exp2f(s[nc][2] - mn1);
      const float p3 = mn1 == -INFINITY ? 0.f : exp2f(s[nc][3] - mn1);
      ps0 += p0 + p1;
      ps1 += p2 + p3;
      pa[nc][0] = pack_half2(p0, p1);
      pa[nc][1] = pack_half2(p2, p3);
    }
#pragma unroll
    for (int off = 1; off <= 2; off <<= 1) {
      ps0 += __shfl_xor_sync(0xffffffff, ps0, off);
      ps1 += __shfl_xor_sync(0xffffffff, ps1, off);
    }
    l0 = l0 * corr0 + ps0;
    l1 = l1 * corr1 + ps1;
    m0 = mn0;
    m1 = mn1;

#pragma unroll
    for (int nd = 0; nd < D / 8; nd++) {
      oacc[nd][0] *= corr0;
      oacc[nd][1] *= corr0;
      oacc[nd][2] *= corr1;
      oacc[nd][3] *= corr1;
#pragma unroll
      for (int kc8 = 0; kc8 < XA_BC / 8; kc8++) {
        const __half v0 = Vs[(kc8 * 8 + t * 2) * LD + nd * 8 + g];
        const __half v1 = Vs[(kc8 * 8 + t * 2 + 1) * LD + nd * 8 + g];
        mma_m16n8k8(oacc[nd], pa[kc8][0], pa[kc8][1], pack_half2(v0, v1));
      }
    }
    __syncthreads();
  }

  __half* obase = out + static_cast<int64_t>(q_start) * a.o_stride_n + h * a.o_stride_h;
  const float inv0 = 1.f / l0, inv1 = 1.f / l1;
#pragma unroll
  for (int nd = 0; nd < D / 8; nd++) {
    const int col = nd * 8 + t * 2;
    if (r0 < L) *reinterpret_cast<uint32_t*>(obase + r0 * a.o_stride_n + col) = pack_half2(oacc[nd][0] * inv0, oacc[nd][1] * inv0);
    if (r1 < L) *reinterpret_cast<uint32_t*>(obase + r1 * a.o_stride_n + col) = pack_half2(oacc[nd][2] * inv1, oacc[nd][3] * inv1);
  }
}

template <typename T, typename C, int D>
void launch_simt(torch::Tensor& out, const torch::Tensor& q, const torch::Tensor& kc, const torch::Tensor& vc,
                 const float* ks, const float* vs, const ExtendArgs& a, int B, int max_q, float scale) {
  constexpr int BR = 64, BC = D > 64 ? 16 : 32;
  dim3 grid((max_q + BR - 1) / BR, B * a.H);
  extend_attn_kernel<T, C, D, BR, BC><<<grid, BR, 0, current_stream()>>>(
      out.data_ptr<T>(), q.data_ptr<T>(), reinterpret_cast<const C*>(kc.data_ptr()),
      reinterpret_cast<const C*>(vc.data_ptr()), ks, vs, a, scale);
}

template <typename C, int D>
void launch_mma(torch::Tensor& out, const torch::Tensor& q, const torch::Tensor& kc, const torch::Tensor& vc,
                const float* ks, const float* vs, const ExtendArgs& a, int B, int max_q, float scale) {
  dim3 grid((max_q + XA_BR - 1) / XA_BR, B * a.H);
  extend_attn_mma_kernel<D, C><<<grid, XA_NT, 0, current_stream()>>>(
      reinterpret_cast<__half*>(out.data_ptr<at::Half>()), reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
      reinterpret_cast<const C*>(kc.data_ptr()), reinterpret_cast<const C*>(vc.data_ptr()), ks, vs, a,
      scale * 1.4426950408889634f);
}

}  // namespace

// impl: 0 picks automatically, 1 FP32 cores, 2 tensor cores.
torch::Tensor extend_attention(torch::Tensor q, torch::Tensor key_cache, torch::Tensor value_cache,
                               torch::Tensor block_tables, torch::Tensor cu_seqlens_q, torch::Tensor context_lens,
                               int64_t max_q, int64_t impl, c10::optional<torch::Tensor> k_scale,
                               c10::optional<torch::Tensor> v_scale) {
  CHECK_CUDA(q);
  CHECK_LAST_DIM_CONTIG(q);
  CHECK_INPUT(key_cache);
  CHECK_INPUT(value_cache);
  CHECK_INPUT(block_tables);
  CHECK_INPUT(cu_seqlens_q);
  CHECK_INPUT(context_lens);
  TORCH_CHECK(block_tables.scalar_type() == at::kInt && cu_seqlens_q.scalar_type() == at::kInt &&
                  context_lens.scalar_type() == at::kInt,
              "extend_attention: block_tables, cu_seqlens_q and context_lens must be int32");
  TORCH_CHECK(q.dim() == 3, "extend_attention: q must be [N, H, D]");
  const int N = q.size(0), H = q.size(1), D = q.size(2);
  TORCH_CHECK(key_cache.dim() == 4 && key_cache.size(3) == D && H % key_cache.size(1) == 0,
              "extend_attention: cache must be [num_blocks, Hkv, block_size, D], Hkv dividing H");
  const int B = cu_seqlens_q.numel() - 1;
  TORCH_CHECK(context_lens.numel() == B && block_tables.size(0) == B, "extend_attention: batch sizes differ");
  const bool quant = key_cache.scalar_type() == at::kChar;
  if (quant) {
    TORCH_CHECK(k_scale.has_value() && v_scale.has_value(), "extend_attention: an int8 cache needs scales");
    CHECK_INPUT(k_scale.value());
    CHECK_INPUT(v_scale.value());
  } else {
    TORCH_CHECK(key_cache.scalar_type() == q.scalar_type(), "extend_attention: cache dtype must match q or be int8");
  }
  auto out = torch::empty({N, H, D}, q.options());
  if (N == 0 || B == 0) return out;
  const c10::cuda::CUDAGuard guard(q.device());

  ExtendArgs a{cu_seqlens_q.data_ptr<int>(), context_lens.data_ptr<int>(), block_tables.data_ptr<int>(),
               static_cast<int>(block_tables.size(1)), H, static_cast<int>(key_cache.size(1)),
               static_cast<int>(key_cache.size(2)), q.stride(0), q.stride(1), out.stride(0), out.stride(1)};
  const float scale = 1.f / std::sqrt(static_cast<float>(D));
  const float* ks = quant ? k_scale->data_ptr<float>() : nullptr;
  const float* vs = quant ? v_scale->data_ptr<float>() : nullptr;

  const auto prop = at::cuda::getCurrentDeviceProperties();
  const bool mma_ok = q.scalar_type() == at::kHalf && (D == 64 || D == 128) &&
                      prop->major * 10 + prop->minor >= 75 && q.stride(0) % 2 == 0 && q.stride(1) % 2 == 0 &&
                      aligned16(key_cache.data_ptr()) && aligned16(value_cache.data_ptr());
  TORCH_CHECK(impl != 2 || mma_ok, "extend_attention impl 2 needs fp16 q, head dim 64 or 128 and sm_75+");
  TORCH_CHECK(D == 32 || D == 64 || D == 128, "extend_attention: head dim must be 32, 64 or 128");

  if (impl == 2 || (impl == 0 && mma_ok)) {
    if (quant) {
      if (D == 64) launch_mma<int8_t, 64>(out, q, key_cache, value_cache, ks, vs, a, B, max_q, scale);
      else launch_mma<int8_t, 128>(out, q, key_cache, value_cache, ks, vs, a, B, max_q, scale);
    } else {
      if (D == 64) launch_mma<__half, 64>(out, q, key_cache, value_cache, ks, vs, a, B, max_q, scale);
      else launch_mma<__half, 128>(out, q, key_cache, value_cache, ks, vs, a, B, max_q, scale);
    }
  } else {
    DISPATCH_FLOAT_HALF(q.scalar_type(), "extend_attention", [&] {
      using T = scalar_t;
      auto go = [&](auto cache_tag) {
        using C = decltype(cache_tag);
        if (D == 128) launch_simt<T, C, 128>(out, q, key_cache, value_cache, ks, vs, a, B, max_q, scale);
        else if (D == 64) launch_simt<T, C, 64>(out, q, key_cache, value_cache, ks, vs, a, B, max_q, scale);
        else launch_simt<T, C, 32>(out, q, key_cache, value_cache, ks, vs, a, B, max_q, scale);
      };
      if (quant) go(int8_t{});
      else go(T{});
    });
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
