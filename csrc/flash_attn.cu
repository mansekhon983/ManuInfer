// FlashAttention style forward pass for prefill. Two versions live here:
// impl 1 (below) runs on the normal FP32 units and works for fp32 and fp16.
// impl 2 (further down) uses tensor cores and is the one the model uses.
//
// The plain way to do attention builds the full T x T score matrix in global
// memory, runs softmax on it, then multiplies by V. That costs O(T^2) memory
// traffic. Here the scores never leave the chip:
//
//   - A block owns BR query rows of one (batch, head). Each thread owns one
//     query row and keeps q and its output accumulator in registers.
//   - The block walks over K and V in tiles of BC rows. Each tile is loaded into
//     shared memory once and used by all BR threads.
//   - The softmax is done online. Each thread keeps a running max m and a
//     running sum l. When a new tile has a bigger max, the old accumulator is
//     scaled down by exp(m_old - m_new) before adding the new terms.
//
// Inputs can be strided views (for example q, k, v sliced straight out of the
// fused qkv projection), as long as the head dim is contiguous.
//
// Causal masking supports Tq != Tk. Query i can see key j when
// j <= i + (Tk - Tq), which is what you want when the new queries come after
// tokens that are already in the cache.

#include "common.cuh"
#include "mma.cuh"

struct Strides4 {
  int64_t b, h, t;
};

// Where this block's (sequence, head) lives in memory, and its lengths.
// Batched mode: the tensors are [B, H, T, D] and blockIdx.y = b * H + h.
// Varlen mode (cu_seqlens is not null): sequences are packed one after another
// along the token dim, sequence s owns tokens cu_seqlens[s] to cu_seqlens[s+1],
// and Tq = Tk = its length. This lets one launch do the prefill of many
// prompts of different lengths with no padding.
struct BlockView {
  int64_t q, k, v, o;
  int Tq, Tk;
};

__device__ __forceinline__ BlockView block_view(int H, int Tq, int Tk, const Strides4& qs, const Strides4& ks,
                                                const Strides4& vs, const Strides4& os,
                                                const int* __restrict__ cu_seqlens) {
  const int b = blockIdx.y / H, h = blockIdx.y % H;
  if (cu_seqlens) {
    const int64_t start = cu_seqlens[b];
    const int len = cu_seqlens[b + 1] - static_cast<int>(start);
    return {start * qs.t + h * qs.h, start * ks.t + h * ks.h, start * vs.t + h * vs.h,
            start * os.t + h * os.h, len, len};
  }
  return {b * qs.b + h * qs.h, b * ks.b + h * ks.h, b * vs.b + h * vs.h, b * os.b + h * os.h, Tq, Tk};
}

template <typename T, int D, int BR, int BC>
__global__ void __launch_bounds__(BR)
    flash_fwd_kernel(const T* __restrict__ q, const T* __restrict__ k, const T* __restrict__ v,
                     T* __restrict__ o, int H, int Tq_in, int Tk_in, Strides4 qs, Strides4 ks, Strides4 vs,
                     Strides4 os, float scale, bool causal, const int* __restrict__ cu_seqlens) {
  __shared__ float Ks[BC][D];
  __shared__ float Vs[BC][D];

  const BlockView bv = block_view(H, Tq_in, Tk_in, qs, ks, vs, os, cu_seqlens);
  const int Tq = bv.Tq, Tk = bv.Tk;
  if (blockIdx.x * BR >= Tq) return;  // varlen: this sequence is shorter than the longest one
  const int qi = blockIdx.x * BR + threadIdx.x;
  const bool valid = qi < Tq;
  const int offset = Tk - Tq;

  const T* qp = q + bv.q;
  const T* kp = k + bv.k;
  const T* vp = v + bv.v;
  T* op = o + bv.o;

  float qr[D], acc[D];
#pragma unroll
  for (int d = 0; d < D; d++) {
    qr[d] = valid ? to_f(qp[qi * qs.t + d]) * scale : 0.f;
    acc[d] = 0.f;
  }
  float m = -INFINITY, l = 0.f;

  // With a causal mask, keys past the last query row of this block are never used.
  int kv_end = Tk;
  if (causal) kv_end = min(Tk, (blockIdx.x + 1) * BR + offset);

  for (int j0 = 0; j0 < kv_end; j0 += BC) {
    for (int idx = threadIdx.x; idx < BC * D; idx += BR) {
      const int r = idx / D, c = idx % D;
      const int j = j0 + r;
      Ks[r][c] = j < Tk ? to_f(kp[j * ks.t + c]) : 0.f;
      Vs[r][c] = j < Tk ? to_f(vp[j * vs.t + c]) : 0.f;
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
        const bool ok = j < Tk && (!causal || j <= qi + offset);
        s[jj] = ok ? dot : -INFINITY;
        tile_max = fmaxf(tile_max, s[jj]);
      }
      // Skip the tile if every key in it is masked for this row.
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
    const float inv = 1.f / l;
#pragma unroll
    for (int d = 0; d < D; d++) op[qi * os.t + d] = T(acc[d] * inv);
  }
}

// ---------------------------------------------------------------------------
// impl 2: tensor core version (fp16, head dim 64, sm_75 or newer).
//
// The version above runs on the normal FP32 units and was several times slower
// than PyTorch's SDPA, which uses tensor cores. This one follows the FlashAttention-2
// layout and uses the mma.sync.m16n8k8 instruction directly:
//
//   - 4 warps per block, each warp owns 16 query rows (64 rows per block).
//   - The warp's Q fragment is loaded once into registers.
//   - For each tile of 64 keys, K and V are staged in shared memory.
//     S = Q K^T is computed with tensor cores into registers.
//   - The register layout of an mma result (C fragment) matches the layout of
//     the A input of the next mma. So the probabilities P = exp(S - m) are
//     packed to fp16 in place and fed straight into O += P V, without going
//     through shared memory.
//   - The output O stays in registers the whole time. Because the layout is
//     documented in the PTX ISA, each thread knows which two rows (g and g+8) its
//     values belong to, so the online softmax rescale is a plain multiply.
//
// Fragment layout for m16n8k8 (g = lane / 4, t = lane % 4):
//   A (16x8, row major): reg0 = A[g][2t..2t+1], reg1 = A[g+8][2t..2t+1]
//   B (8x8, col major):  reg0 = B[2t..2t+1][g]
//   C (16x8, fp32):      c0,c1 = C[g][2t..2t+1], c2,c3 = C[g+8][2t..2t+1]
// ---------------------------------------------------------------------------

namespace fa2 {
constexpr int D = 64;
constexpr int BR = 64;      // query rows per block
constexpr int BC = 64;      // keys per tile
constexpr int NT = 128;     // 4 warps
constexpr int LD = D + 8;   // shared memory row stride in halves; the padding avoids bank conflicts
}  // namespace fa2

__global__ void __launch_bounds__(fa2::NT)
    flash_fwd_mma_kernel(const __half* __restrict__ q, const __half* __restrict__ k,
                         const __half* __restrict__ v, __half* __restrict__ o, int H, int Tq_in, int Tk_in,
                         Strides4 qs, Strides4 ks, Strides4 vs, Strides4 os, float scale_log2,
                         bool causal, const int* __restrict__ cu_seqlens) {
  using namespace fa2;
  __shared__ __align__(16) __half Ks[BC * LD];
  __shared__ __align__(16) __half Vs[BC * LD];

  const BlockView bv = block_view(H, Tq_in, Tk_in, qs, ks, vs, os, cu_seqlens);
  const int Tq = bv.Tq, Tk = bv.Tk;
  const int q0 = blockIdx.x * BR;
  if (q0 >= Tq) return;  // varlen: this sequence is shorter than the longest one
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int offset = Tk - Tq;

  const __half* qp = q + bv.q;
  const __half* kp = k + bv.k;
  const __half* vp = v + bv.v;
  __half* op = o + bv.o;

  // The two query rows this thread holds values for.
  const int r0 = q0 + warp * 16 + g;
  const int r1 = r0 + 8;

  uint32_t qa[D / 8][2];
#pragma unroll
  for (int kc = 0; kc < D / 8; kc++) {
    const int col = kc * 8 + t * 2;
    qa[kc][0] = r0 < Tq ? *reinterpret_cast<const uint32_t*>(qp + r0 * qs.t + col) : 0u;
    qa[kc][1] = r1 < Tq ? *reinterpret_cast<const uint32_t*>(qp + r1 * qs.t + col) : 0u;
  }

  float oacc[D / 8][4];
#pragma unroll
  for (int nd = 0; nd < D / 8; nd++)
#pragma unroll
    for (int i = 0; i < 4; i++) oacc[nd][i] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

  int kv_end = Tk;
  if (causal) kv_end = min(Tk, q0 + BR + offset);

  for (int j0 = 0; j0 < kv_end; j0 += BC) {
    // Stage K and V for this tile, 16 bytes per load. Rows past Tk are zero.
    for (int idx = tid; idx < BC * D / 8; idx += NT) {
      const int r = idx / (D / 8), c = (idx % (D / 8)) * 8;
      const int j = j0 + r;
      uint4 kv4 = make_uint4(0, 0, 0, 0), vv4 = make_uint4(0, 0, 0, 0);
      if (j < Tk) {
        kv4 = *reinterpret_cast<const uint4*>(kp + j * ks.t + c);
        vv4 = *reinterpret_cast<const uint4*>(vp + j * vs.t + c);
      }
      *reinterpret_cast<uint4*>(&Ks[r * LD + c]) = kv4;
      *reinterpret_cast<uint4*>(&Vs[r * LD + c]) = vv4;
    }
    __syncthreads();

    // S = Q K^T for this warp's 16 rows and the 64 keys of the tile.
    float s[BC / 8][4];
#pragma unroll
    for (int nc = 0; nc < BC / 8; nc++) {
#pragma unroll
      for (int i = 0; i < 4; i++) s[nc][i] = 0.f;
#pragma unroll
      for (int kc = 0; kc < D / 8; kc++) {
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&Ks[(nc * 8 + g) * LD + kc * 8 + t * 2]);
        mma_m16n8k8(s[nc], qa[kc][0], qa[kc][1], b0);
      }
    }

    // Scale (in log2 units so we can use exp2f), mask, and find the row max.
    float tmax0 = -INFINITY, tmax1 = -INFINITY;
#pragma unroll
    for (int nc = 0; nc < BC / 8; nc++) {
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const int key = j0 + nc * 8 + t * 2 + (i & 1);
        const int row = i < 2 ? r0 : r1;
        const bool ok = key < Tk && (!causal || key <= row + offset);
        const float val = ok ? s[nc][i] * scale_log2 : -INFINITY;
        s[nc][i] = val;
        if (i < 2) tmax0 = fmaxf(tmax0, val);
        else tmax1 = fmaxf(tmax1, val);
      }
    }
    // The 4 threads with the same g share a row.
#pragma unroll
    for (int off = 1; off <= 2; off <<= 1) {
      tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffff, tmax0, off));
      tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffff, tmax1, off));
    }
    const float mn0 = fmaxf(m0, tmax0), mn1 = fmaxf(m1, tmax1);
    const float corr0 = mn0 == -INFINITY ? 1.f : exp2f(m0 - mn0);
    const float corr1 = mn1 == -INFINITY ? 1.f : exp2f(m1 - mn1);

    // P = exp(S - m), packed straight into A fragments for the next mma.
    uint32_t pa[BC / 8][2];
    float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
    for (int nc = 0; nc < BC / 8; nc++) {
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

    // O = O * corr + P V
#pragma unroll
    for (int nd = 0; nd < D / 8; nd++) {
      oacc[nd][0] *= corr0;
      oacc[nd][1] *= corr0;
      oacc[nd][2] *= corr1;
      oacc[nd][3] *= corr1;
#pragma unroll
      for (int kc = 0; kc < BC / 8; kc++) {
        const __half v0 = Vs[(kc * 8 + t * 2) * LD + nd * 8 + g];
        const __half v1 = Vs[(kc * 8 + t * 2 + 1) * LD + nd * 8 + g];
        mma_m16n8k8(oacc[nd], pa[kc][0], pa[kc][1], pack_half2(v0, v1));
      }
    }
    __syncthreads();
  }

  const float inv0 = 1.f / l0, inv1 = 1.f / l1;
#pragma unroll
  for (int nd = 0; nd < D / 8; nd++) {
    const int col = nd * 8 + t * 2;
    if (r0 < Tq) *reinterpret_cast<uint32_t*>(op + r0 * os.t + col) = pack_half2(oacc[nd][0] * inv0, oacc[nd][1] * inv0);
    if (r1 < Tq) *reinterpret_cast<uint32_t*>(op + r1 * os.t + col) = pack_half2(oacc[nd][2] * inv1, oacc[nd][3] * inv1);
  }
}

// Launch arguments shared by the batched and varlen entry points.
struct AttnLaunch {
  int B, H, Tq, Tk;  // in varlen mode B is the number of sequences and Tq = Tk = longest length
  Strides4 qs, ks, vs, os;
  const int* cu_seqlens;  // null in batched mode
};

static bool mma_path_ok(std::initializer_list<const torch::Tensor*> ts, int D) {
  if (ts.begin()[0]->scalar_type() != at::kHalf || D != fa2::D) return false;
  const auto prop = at::cuda::getCurrentDeviceProperties();
  if (prop->major * 10 + prop->minor < 75) return false;
  for (const auto* x : ts) {
    if (!aligned16(x->data_ptr())) return false;
    for (int d = 0; d < x->dim() - 1; d++)
      if (x->stride(d) % 8 != 0) return false;  // 16 byte aligned rows
  }
  return true;
}

static void launch_flash_mma(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                             torch::Tensor& o, const AttnLaunch& a, float scale, bool causal) {
  dim3 grid((a.Tq + fa2::BR - 1) / fa2::BR, a.B * a.H);
  const float scale_log2 = scale * 1.4426950408889634f;  // log2(e)
  flash_fwd_mma_kernel<<<grid, fa2::NT, 0, current_stream()>>>(
      reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(k.data_ptr<at::Half>()),
      reinterpret_cast<const __half*>(v.data_ptr<at::Half>()),
      reinterpret_cast<__half*>(o.data_ptr<at::Half>()), a.H, a.Tq, a.Tk, a.qs, a.ks, a.vs, a.os,
      scale_log2, causal, a.cu_seqlens);
}

template <typename T, int D>
static void launch_flash(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                         torch::Tensor& o, const AttnLaunch& a, float scale, bool causal) {
  constexpr int BR = 64, BC = 32;
  dim3 grid((a.Tq + BR - 1) / BR, a.B * a.H);
  flash_fwd_kernel<T, D, BR, BC><<<grid, BR, 0, current_stream()>>>(
      q.data_ptr<T>(), k.data_ptr<T>(), v.data_ptr<T>(), o.data_ptr<T>(), a.H, a.Tq, a.Tk, a.qs, a.ks,
      a.vs, a.os, scale, causal, a.cu_seqlens);
}

static void dispatch_flash(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
                           torch::Tensor& o, const AttnLaunch& a, int D, bool causal, int64_t impl) {
  const float scale = 1.f / std::sqrt(static_cast<float>(D));
  const c10::cuda::CUDAGuard guard(q.device());
  const bool mma_ok = mma_path_ok({&q, &k, &v, &o}, D);
  TORCH_CHECK(impl != 2 || mma_ok, "flash_attn impl 2 needs fp16, head dim 64, sm_75+ and aligned inputs");
  if (impl == 2 || (impl == 0 && mma_ok)) {
    launch_flash_mma(q, k, v, o, a, scale, causal);
  } else {
    DISPATCH_FLOAT_HALF(q.scalar_type(), "flash_attn", [&] {
      if (D == 64) {
        launch_flash<scalar_t, 64>(q, k, v, o, a, scale, causal);
      } else if (D == 32) {
        launch_flash<scalar_t, 32>(q, k, v, o, a, scale, causal);
      } else {
        TORCH_CHECK(false, "flash_attn: head dim must be 32 or 64, got ", D);
      }
    });
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// q: [B, H, Tq, D], k and v: [B, H, Tk, D]. Any strides, head dim contiguous.
// Returns [B, H, Tq, D]. The memory under it is laid out as [B, Tq, H, D], so
// out.transpose(1, 2).reshape(B, Tq, H * D) is free.
// impl: 0 picks automatically, 1 FP32 cores, 2 tensor cores.
torch::Tensor flash_attn(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal, int64_t impl) {
  CHECK_CUDA(q);
  CHECK_CUDA(k);
  CHECK_CUDA(v);
  CHECK_LAST_DIM_CONTIG(q);
  CHECK_LAST_DIM_CONTIG(k);
  CHECK_LAST_DIM_CONTIG(v);
  TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "flash_attn: expected 4D tensors");
  TORCH_CHECK(k.sizes() == v.sizes(), "flash_attn: k and v must have the same shape");
  TORCH_CHECK(q.size(0) == k.size(0) && q.size(1) == k.size(1) && q.size(3) == k.size(3),
              "flash_attn: q and k shapes do not match");
  TORCH_CHECK(!causal || k.size(2) >= q.size(2), "flash_attn: causal needs Tk >= Tq");
  const int B = q.size(0), H = q.size(1), Tq = q.size(2), D = q.size(3);
  auto o = torch::empty({B, Tq, H, D}, q.options()).transpose(1, 2);
  if (q.numel() == 0) return o;
  AttnLaunch a{B, H, Tq, static_cast<int>(k.size(2)),
               {q.stride(0), q.stride(1), q.stride(2)}, {k.stride(0), k.stride(1), k.stride(2)},
               {v.stride(0), v.stride(1), v.stride(2)}, {o.stride(0), o.stride(1), o.stride(2)}, nullptr};
  dispatch_flash(q, k, v, o, a, D, causal, impl);
  return o;
}

// Causal attention for many sequences packed along the token dim.
// q, k, v: [N, H, D] (any token and head stride, head dim contiguous), where
// sequence s is rows cu_seqlens[s] to cu_seqlens[s + 1]. cu_seqlens is int32 on
// the GPU. max_seqlen is the longest sequence and sets the grid size.
// Returns [N, H, D] contiguous.
torch::Tensor flash_attn_varlen(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor cu_seqlens,
                                int64_t max_seqlen, int64_t impl) {
  CHECK_CUDA(q);
  CHECK_LAST_DIM_CONTIG(q);
  CHECK_LAST_DIM_CONTIG(k);
  CHECK_LAST_DIM_CONTIG(v);
  CHECK_INPUT(cu_seqlens);
  TORCH_CHECK(cu_seqlens.scalar_type() == at::kInt, "cu_seqlens must be int32");
  TORCH_CHECK(q.dim() == 3 && q.sizes() == k.sizes() && k.sizes() == v.sizes(),
              "flash_attn_varlen: q, k, v must all be [N, H, D]");
  const int N = q.size(0), H = q.size(1), D = q.size(2);
  auto o = torch::empty({N, H, D}, q.options());
  const int B = cu_seqlens.numel() - 1;
  if (N == 0 || B <= 0) return o;
  const int T = static_cast<int>(max_seqlen);
  AttnLaunch a{B, H, T, T, {0, q.stride(1), q.stride(0)}, {0, k.stride(1), k.stride(0)},
               {0, v.stride(1), v.stride(0)}, {0, o.stride(1), o.stride(0)}, cu_seqlens.data_ptr<int>()};
  dispatch_flash(q, k, v, o, a, D, true, impl);
  return o;
}
