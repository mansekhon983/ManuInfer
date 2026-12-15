// Paged KV cache kernels for decoding, in the style of vLLM.
//
// The KV cache is a pool of fixed size blocks:
//     key_cache, value_cache: [num_blocks, Hkv, block_size, D]
// where Hkv is the number of key/value heads. With grouped query attention
// (Llama, Qwen) Hkv is smaller than the number of query heads.
// Each sequence has a block table that lists which blocks hold its tokens, in
// order. Token p of a sequence lives in block block_table[p / block_size] at
// offset p % block_size. Because blocks are handed out one at a time, a
// sequence only takes the memory it needs and there is no padding to the max
// length.
//
// The head comes before the offset in the layout, so the keys of one head in one
// block are a single contiguous chunk (block_size * D values). The first version
// used [num_blocks, block_size, H, D], where those keys are spread out with a
// stride of H * D, and DRAM reads them less efficiently.
//
// The cache can also be stored as int8. Each (token, head) row of D values gets
// its own scale, absmax / 127, kept in a float tensor [num_blocks, H, block_size].
// This halves the bytes that decode attention has to read compared to fp16.

#include <type_traits>

#include "common.cuh"

// Start of the (block, head, offset) row, in elements.
__device__ __forceinline__ int64_t cache_row(int64_t blk, int h, int off, int H, int bs, int D) {
  return ((blk * H + h) * bs + off) * D;
}

__device__ __forceinline__ int64_t scale_idx(int64_t blk, int h, int off, int H, int bs) {
  return (blk * H + h) * bs + off;
}

// Write the new keys and values into the cache.
// k, v: [N, H, D] (any token and head stride, head dim contiguous)
// slot_mapping: [N], slot = block * block_size + offset. A negative slot means
// "skip this row", which is used for padding.
template <typename T>
__global__ void reshape_and_cache_kernel(const T* __restrict__ k, const T* __restrict__ v,
                                         T* __restrict__ kc, T* __restrict__ vc,
                                         const int64_t* __restrict__ slot_mapping, int H, int D, int bs,
                                         int64_t k_stride_n, int64_t k_stride_h, int64_t v_stride_n,
                                         int64_t v_stride_h) {
  const int n = blockIdx.x;
  const int64_t slot = slot_mapping[n];
  if (slot < 0) return;
  const int64_t blk = slot / bs;
  const int off = slot % bs;
  for (int i = threadIdx.x; i < H * D; i += blockDim.x) {
    const int h = i / D, d = i % D;
    const int64_t r = cache_row(blk, h, off, H, bs, D) + d;
    kc[r] = k[n * k_stride_n + h * k_stride_h + d];
    vc[r] = v[n * v_stride_n + h * v_stride_h + d];
  }
}

// Same, but quantizes each (token, head) row to int8. One warp per head.
template <typename T>
__global__ void reshape_and_cache_int8_kernel(const T* __restrict__ k, const T* __restrict__ v,
                                              int8_t* __restrict__ kc, int8_t* __restrict__ vc,
                                              float* __restrict__ ks, float* __restrict__ vs,
                                              const int64_t* __restrict__ slot_mapping, int H, int D,
                                              int bs, int64_t k_stride_n, int64_t k_stride_h,
                                              int64_t v_stride_n, int64_t v_stride_h) {
  const int n = blockIdx.x;
  const int64_t slot = slot_mapping[n];
  if (slot < 0) return;
  const int64_t blk = slot / bs;
  const int off = slot % bs;
  const int lane = threadIdx.x & 31;
  for (int h = threadIdx.x >> 5; h < H; h += blockDim.x >> 5) {
    const T* kp = k + n * k_stride_n + h * k_stride_h;
    const T* vp = v + n * v_stride_n + h * v_stride_h;
    float kmax = 0.f, vmax = 0.f;
    for (int d = lane; d < D; d += 32) {
      kmax = fmaxf(kmax, fabsf(to_f(kp[d])));
      vmax = fmaxf(vmax, fabsf(to_f(vp[d])));
    }
    kmax = warp_max(kmax);
    vmax = warp_max(vmax);
    const float kinv = kmax > 0.f ? 127.f / kmax : 0.f;
    const float vinv = vmax > 0.f ? 127.f / vmax : 0.f;
    const int64_t r = cache_row(blk, h, off, H, bs, D);
    for (int d = lane; d < D; d += 32) {
      kc[r + d] = static_cast<int8_t>(__float2int_rn(to_f(kp[d]) * kinv));
      vc[r + d] = static_cast<int8_t>(__float2int_rn(to_f(vp[d]) * vinv));
    }
    if (lane == 0) {
      ks[scale_idx(blk, h, off, H, bs)] = kmax / 127.f;
      vs[scale_idx(blk, h, off, H, bs)] = vmax / 127.f;
    }
  }
}

static bool is_int8_cache(const torch::Tensor& c) { return c.scalar_type() == at::kChar; }

static void check_scales(const torch::Tensor& cache, const c10::optional<torch::Tensor>& ks,
                         const c10::optional<torch::Tensor>& vs) {
  TORCH_CHECK(ks.has_value() && vs.has_value(), "an int8 cache needs k_scale and v_scale");
  for (const auto* s : {&ks.value(), &vs.value()}) {
    CHECK_INPUT(*s);
    TORCH_CHECK(s->scalar_type() == at::kFloat, "cache scales must be float32");
    TORCH_CHECK(s->dim() == 3 && s->size(0) == cache.size(0) && s->size(1) == cache.size(1) &&
                    s->size(2) == cache.size(2),
                "cache scales must be [num_blocks, H, block_size]");
  }
}

void reshape_and_cache(torch::Tensor k, torch::Tensor v, torch::Tensor key_cache, torch::Tensor value_cache,
                       torch::Tensor slot_mapping, c10::optional<torch::Tensor> k_scale,
                       c10::optional<torch::Tensor> v_scale) {
  CHECK_LAST_DIM_CONTIG(k);
  CHECK_LAST_DIM_CONTIG(v);
  CHECK_INPUT(key_cache);
  CHECK_INPUT(value_cache);
  CHECK_INPUT(slot_mapping);
  TORCH_CHECK(slot_mapping.scalar_type() == at::kLong, "slot_mapping must be int64");
  const int N = k.size(0), H = k.size(1), D = k.size(2);
  TORCH_CHECK(key_cache.dim() == 4 && key_cache.size(1) == H && key_cache.size(3) == D,
              "cache must be [num_blocks, H, block_size, D]");
  const int bs = key_cache.size(2);
  if (N == 0) return;
  const c10::cuda::CUDAGuard guard(k.device());
  if (is_int8_cache(key_cache)) {
    check_scales(key_cache, k_scale, v_scale);
    const int threads = std::min(1024, H * 32);
    DISPATCH_FLOAT_HALF(k.scalar_type(), "reshape_and_cache_int8", [&] {
      reshape_and_cache_int8_kernel<scalar_t><<<N, threads, 0, current_stream()>>>(
          k.data_ptr<scalar_t>(), v.data_ptr<scalar_t>(), key_cache.data_ptr<int8_t>(),
          value_cache.data_ptr<int8_t>(), k_scale->data_ptr<float>(), v_scale->data_ptr<float>(),
          slot_mapping.data_ptr<int64_t>(), H, D, bs, k.stride(0), k.stride(1), v.stride(0), v.stride(1));
    });
  } else {
    TORCH_CHECK(k.scalar_type() == key_cache.scalar_type(), "k and cache dtypes differ");
    const int threads = std::min(1024, ((H * D + 31) / 32) * 32);
    DISPATCH_FLOAT_HALF(k.scalar_type(), "reshape_and_cache", [&] {
      reshape_and_cache_kernel<scalar_t><<<N, threads, 0, current_stream()>>>(
          k.data_ptr<scalar_t>(), v.data_ptr<scalar_t>(), key_cache.data_ptr<scalar_t>(),
          value_cache.data_ptr<scalar_t>(), slot_mapping.data_ptr<int64_t>(), H, D, bs, k.stride(0),
          k.stride(1), v.stride(0), v.stride(1));
    });
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---------------------------------------------------------------------------
// impl 1: decode attention, first version (fp16 or fp32 cache only).
// One new query token per sequence against its whole cache.
// One block per (sequence, head), NT threads.
//
//   1. Scores. Each warp takes every NW-th key. The 32 lanes split the head
//      dim, so a warp reads one key with coalesced loads, then a warp shuffle
//      sums the dot product. Scores go to shared memory.
//   2. Softmax over the scores in shared memory.
//   3. Output. Thread t owns output dim t % D and every G-th key, where
//      G = NT / D. Reads of V are coalesced across the head dim. The G partial
//      sums are added at the end.
// ---------------------------------------------------------------------------
template <typename T, int D, int NT>
__global__ void __launch_bounds__(NT)
    paged_attn_kernel(T* __restrict__ out, const T* __restrict__ q, const T* __restrict__ kc,
                      const T* __restrict__ vc, const int* __restrict__ block_tables,
                      const int* __restrict__ context_lens, int H, int Hkv, int block_size,
                      int max_blocks_per_seq, float scale, int64_t q_stride_s, int64_t q_stride_h,
                      int64_t o_stride_s, int64_t o_stride_h) {
  constexpr int NW = NT / 32;
  constexpr int G = NT / D;
  static_assert(NT % D == 0, "NT must be a multiple of D");
  extern __shared__ float logits[];
  __shared__ float qs[D];
  __shared__ float part[NT];

  const int s = blockIdx.x, h = blockIdx.y;
  const int hk = h / (H / Hkv);  // grouped query attention: several q heads share one kv head
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int ctx = context_lens[s];
  const int* bt = block_tables + static_cast<int64_t>(s) * max_blocks_per_seq;

  for (int d = tid; d < D; d += NT) qs[d] = to_f(q[s * q_stride_s + h * q_stride_h + d]) * scale;
  __syncthreads();

  // 1. scores
  for (int j = warp; j < ctx; j += NW) {
    const T* kp = kc + cache_row(bt[j / block_size], hk, j % block_size, Hkv, block_size, D);
    float dot = 0.f;
#pragma unroll
    for (int d = lane; d < D; d += 32) dot += qs[d] * to_f(kp[d]);
    dot = warp_sum(dot);
    if (lane == 0) logits[j] = dot;
  }
  __syncthreads();

  // 2. softmax
  float mx = -INFINITY;
  for (int j = tid; j < ctx; j += NT) mx = fmaxf(mx, logits[j]);
  mx = block_max(mx);
  float sum = 0.f;
  for (int j = tid; j < ctx; j += NT) {
    const float p = __expf(logits[j] - mx);
    logits[j] = p;
    sum += p;
  }
  sum = block_sum(sum);  // the syncs inside also make the new logits visible
  const float inv = 1.f / sum;

  // 3. weighted sum of V
  const int d = tid % D, g = tid / D;
  float acc = 0.f;
  for (int j = g; j < ctx; j += G) {
    acc += logits[j] * to_f(vc[cache_row(bt[j / block_size], hk, j % block_size, Hkv, block_size, D) + d]);
  }
  part[tid] = acc;
  __syncthreads();
  if (g == 0) {
    float r = 0.f;
#pragma unroll
    for (int gg = 0; gg < G; gg++) r += part[gg * D + d];
    out[s * o_stride_s + h * o_stride_h + d] = T(r * inv);
  }
}

// ---------------------------------------------------------------------------
// impl 2 and 3.
//
// impl 1 above reaches about 190 GB/s at large batch, well under the card's
// peak. Two problems:
//   - In the score loop a whole warp works on one key at a time. Each lane
//     loads 2 bytes per step and the warp needs 5 shuffle steps per key.
//   - With a small batch there are only S * H blocks (12 for one sequence of
//     GPT-2), so most of the SMs sit idle.
//
// impl 2 fixes the first one. A key is split across LPK = D / VEC lanes and
// every lane loads 16 bytes, so one warp works on 32 / LPK keys at a time and
// needs only log2(LPK) shuffle steps. The V loop uses 16 byte loads the same way.
// With an int8 cache, 16 bytes is 16 values, so each lane covers even more of
// the head dim, and the per row scale is applied after the dot product.
//
// impl 3 fixes the second one (the idea is called split-K or flash decoding).
// The context is cut into partitions of PART keys and each partition gets its
// own block. Each block writes a partial result with its own max and sum, and
// a small second kernel merges them:
//     M = max_p m_p,  w_p = l_p * exp(m_p - M),  out = sum_p w_p o_p / sum_p w_p
// ---------------------------------------------------------------------------

constexpr int PA_NT = 256;
constexpr int PA_PART = 128;

// T is the query and output type, C is the cache type (T, or int8_t).
template <typename T, typename C, int D, int NT>
__global__ void __launch_bounds__(NT)
    paged_attn_v2_kernel(T* __restrict__ out, float* __restrict__ part_out, float* __restrict__ part_ml,
                         const T* __restrict__ q, const C* __restrict__ kc, const C* __restrict__ vc,
                         const float* __restrict__ k_scale, const float* __restrict__ v_scale,
                         const int* __restrict__ block_tables, const int* __restrict__ context_lens,
                         int H, int Hkv, int block_size, int max_blocks_per_seq, float scale, int part_size,
                         int64_t q_stride_s, int64_t q_stride_h, int64_t o_stride_s, int64_t o_stride_h) {
  constexpr bool QUANT = std::is_same<C, int8_t>::value;
  constexpr int VEC = 16 / sizeof(C);
  constexpr int LPK = D / VEC;   // lanes per key
  constexpr int KPW = 32 / LPK;  // keys per warp per step
  constexpr int NW = NT / 32;
  constexpr int G = NT / LPK;    // key groups in the V loop
  using V = Vec<C, VEC>;
  extern __shared__ float logits[];
  __shared__ float qs[D];
  __shared__ float red[G * D];

  // The head is the fastest grid index, so the query heads that share one kv
  // head run next to each other and find its keys and values in L2. With the
  // sequence first, each of them read the same data again from DRAM.
  const int h = blockIdx.x, s = blockIdx.y, p = blockIdx.z, P = gridDim.z;
  const int hk = h / (H / Hkv);  // grouped query attention: several q heads share one kv head
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int ctx = context_lens[s];
  const int start = part_size ? p * part_size : 0;
  const int end = part_size ? min(ctx, start + part_size) : ctx;
  const bool split = part_out != nullptr;
  const int64_t part_idx = (static_cast<int64_t>(s) * H + h) * P + p;

  if (start >= end) {  // this partition is past the end of the sequence
    if (tid < D) part_out[part_idx * D + tid] = 0.f;
    if (tid == 0) {
      part_ml[part_idx * 2] = -INFINITY;
      part_ml[part_idx * 2 + 1] = 0.f;
    }
    return;
  }

  const int* bt = block_tables + static_cast<int64_t>(s) * max_blocks_per_seq;

  for (int d = tid; d < D; d += NT) qs[d] = to_f(q[s * q_stride_s + h * q_stride_h + d]) * scale;
  __syncthreads();

  // 1. scores
  const int sub = lane / LPK, d0 = (lane % LPK) * VEC;
  float qreg[VEC];
#pragma unroll
  for (int i = 0; i < VEC; i++) qreg[i] = qs[d0 + i];
  for (int jb = start + warp * KPW; jb < end; jb += NW * KPW) {  // same trip count for the whole warp
    const int j = jb + sub;
    float dot = 0.f;
    if (j < end) {
      const int64_t blk = bt[j / block_size];
      const int off = j % block_size;
      const V kv = *reinterpret_cast<const V*>(kc + cache_row(blk, hk, off, Hkv, block_size, D) + d0);
#pragma unroll
      for (int i = 0; i < VEC; i++) dot += qreg[i] * to_f(kv.v[i]);
      if (QUANT) dot *= k_scale[scale_idx(blk, hk, off, Hkv, block_size)];
    }
#pragma unroll
    for (int o = LPK / 2; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, o);
    if (lane % LPK == 0 && j < end) logits[j - start] = dot;
  }
  __syncthreads();

  // 2. softmax over this partition
  const int n = end - start;
  float mx = -INFINITY;
  for (int j = tid; j < n; j += NT) mx = fmaxf(mx, logits[j]);
  mx = block_max(mx);
  float sum = 0.f;
  for (int j = tid; j < n; j += NT) {
    const float e = __expf(logits[j] - mx);
    logits[j] = e;
    sum += e;
  }
  sum = block_sum(sum);

  // 3. weighted sum of V
  const int g = tid / LPK, dd = (tid % LPK) * VEC;
  float acc[VEC];
#pragma unroll
  for (int i = 0; i < VEC; i++) acc[i] = 0.f;
  for (int j = start + g; j < end; j += G) {
    const int64_t blk = bt[j / block_size];
    const int off = j % block_size;
    const V vv = *reinterpret_cast<const V*>(vc + cache_row(blk, hk, off, Hkv, block_size, D) + dd);
    float pj = logits[j - start];
    if (QUANT) pj *= v_scale[scale_idx(blk, hk, off, Hkv, block_size)];
#pragma unroll
    for (int i = 0; i < VEC; i++) acc[i] += pj * to_f(vv.v[i]);
  }
#pragma unroll
  for (int i = 0; i < VEC; i++) red[g * D + dd + i] = acc[i];
  __syncthreads();

  if (tid < D) {
    float r = 0.f;
#pragma unroll 8
    for (int gg = 0; gg < G; gg++) r += red[gg * D + tid];
    if (!split) {
      out[s * o_stride_s + h * o_stride_h + tid] = T(r / sum);
    } else {
      part_out[part_idx * D + tid] = r / sum;
      if (tid == 0) {
        part_ml[part_idx * 2] = mx;
        part_ml[part_idx * 2 + 1] = sum;
      }
    }
  }
}

template <typename T, int D>
__global__ void paged_attn_reduce_kernel(T* __restrict__ out, const float* __restrict__ part_out,
                                         const float* __restrict__ part_ml, int H, int P,
                                         int64_t o_stride_s, int64_t o_stride_h) {
  const int s = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const int64_t base = (static_cast<int64_t>(s) * H + h) * P;
  float M = -INFINITY;
  for (int p = 0; p < P; p++) M = fmaxf(M, part_ml[(base + p) * 2]);
  float wsum = 0.f, acc = 0.f;
  for (int p = 0; p < P; p++) {
    const float m = part_ml[(base + p) * 2];
    if (m == -INFINITY) continue;
    const float w = part_ml[(base + p) * 2 + 1] * __expf(m - M);
    wsum += w;
    acc += w * part_out[(base + p) * D + d];
  }
  out[s * o_stride_s + h * o_stride_h + d] = T(acc / wsum);
}

template <typename T, typename C, int D>
static void launch_paged_v2(torch::Tensor& out, const torch::Tensor& q, const torch::Tensor& kc,
                            const torch::Tensor& vc, const float* ks, const float* vs, const torch::Tensor& bt,
                            const torch::Tensor& ctx, int max_context_len, float scale, bool split) {
  const int S = q.size(0), H = q.size(1), Hkv = kc.size(1);
  const int block_size = kc.size(2);
  auto stream = current_stream();
  const C* kp = reinterpret_cast<const C*>(kc.data_ptr());
  const C* vp = reinterpret_cast<const C*>(vc.data_ptr());
  if (!split) {
    dim3 grid(H, S, 1);
    paged_attn_v2_kernel<T, C, D, PA_NT><<<grid, PA_NT, max_context_len * sizeof(float), stream>>>(
        out.data_ptr<T>(), nullptr, nullptr, q.data_ptr<T>(), kp, vp, ks, vs, bt.data_ptr<int>(),
        ctx.data_ptr<int>(), H, Hkv, block_size, bt.size(1), scale, 0, q.stride(0), q.stride(1), out.stride(0),
        out.stride(1));
    return;
  }
  // The number of partitions comes from max_context_len, not the real lengths,
  // so the launch shape is fixed and works inside a CUDA graph.
  const int P = (max_context_len + PA_PART - 1) / PA_PART;
  auto fopts = q.options().dtype(at::kFloat);
  auto part_out = torch::empty({S, H, P, D}, fopts);
  auto part_ml = torch::empty({S, H, P, 2}, fopts);
  dim3 grid(H, S, P);
  paged_attn_v2_kernel<T, C, D, PA_NT><<<grid, PA_NT, PA_PART * sizeof(float), stream>>>(
      out.data_ptr<T>(), part_out.data_ptr<float>(), part_ml.data_ptr<float>(), q.data_ptr<T>(), kp, vp, ks,
      vs, bt.data_ptr<int>(), ctx.data_ptr<int>(), H, Hkv, block_size, bt.size(1), scale, PA_PART, q.stride(0),
      q.stride(1), out.stride(0), out.stride(1));
  paged_attn_reduce_kernel<T, D><<<dim3(S, H), D, 0, stream>>>(
      out.data_ptr<T>(), part_out.data_ptr<float>(), part_ml.data_ptr<float>(), H, P, out.stride(0),
      out.stride(1));
}

template <typename T, typename C>
static void launch_paged_v2_d(torch::Tensor& out, const torch::Tensor& q, const torch::Tensor& kc,
                              const torch::Tensor& vc, const float* ks, const float* vs, const torch::Tensor& bt,
                              const torch::Tensor& ctx, int max_context_len, float scale, bool split, int D) {
  if (D == 128)
    launch_paged_v2<T, C, 128>(out, q, kc, vc, ks, vs, bt, ctx, max_context_len, scale, split);
  else if (D == 64)
    launch_paged_v2<T, C, 64>(out, q, kc, vc, ks, vs, bt, ctx, max_context_len, scale, split);
  else
    launch_paged_v2<T, C, 32>(out, q, kc, vc, ks, vs, bt, ctx, max_context_len, scale, split);
}

// q: [S, H, D] (head dim contiguous). Returns [S, H, D] contiguous.
// key_cache, value_cache: [num_blocks, Hkv, block_size, D], same dtype as q, or
// int8 together with k_scale and v_scale. Hkv can be smaller than H (grouped
// query attention): q head h reads kv head h / (H / Hkv).
// max_context_len sets the shared memory size. It is passed in instead of read
// from context_lens so the launch does not need a device to host copy, which
// also keeps it safe to capture in a CUDA graph.
// impl: 0 picks automatically, 1 simple, 2 vectorized, 3 vectorized + split context.
torch::Tensor paged_attention(torch::Tensor q, torch::Tensor key_cache, torch::Tensor value_cache,
                              torch::Tensor block_tables, torch::Tensor context_lens, int64_t max_context_len,
                              int64_t impl, c10::optional<torch::Tensor> k_scale,
                              c10::optional<torch::Tensor> v_scale) {
  CHECK_LAST_DIM_CONTIG(q);
  CHECK_INPUT(key_cache);
  CHECK_INPUT(value_cache);
  CHECK_INPUT(block_tables);
  CHECK_INPUT(context_lens);
  TORCH_CHECK(block_tables.scalar_type() == at::kInt, "block_tables must be int32");
  TORCH_CHECK(context_lens.scalar_type() == at::kInt, "context_lens must be int32");
  const int S = q.size(0), H = q.size(1), D = q.size(2);
  TORCH_CHECK(key_cache.dim() == 4 && key_cache.size(3) == D && H % key_cache.size(1) == 0,
              "cache must be [num_blocks, Hkv, block_size, D] with Hkv dividing the number of q heads");
  const int Hkv = key_cache.size(1);
  const int block_size = key_cache.size(2);
  const bool quant = is_int8_cache(key_cache);
  if (quant) check_scales(key_cache, k_scale, v_scale);
  else TORCH_CHECK(key_cache.scalar_type() == q.scalar_type(), "cache dtype must match q or be int8");
  auto out = torch::empty({S, H, D}, q.options());
  if (S == 0) return out;
  const size_t smem = static_cast<size_t>(max_context_len) * sizeof(float);
  TORCH_CHECK(smem <= 32 * 1024, "paged_attention: max_context_len too large");
  const float scale = 1.f / std::sqrt(static_cast<float>(D));
  const c10::cuda::CUDAGuard guard(q.device());

  const bool vec_ok = (D == 128 || D == 64 || D == 32) && aligned16(key_cache.data_ptr()) &&
                      aligned16(value_cache.data_ptr());
  TORCH_CHECK(impl < 2 || vec_ok, "paged_attention impl 2 and 3 need head dim 32, 64 or 128 and aligned caches");
  TORCH_CHECK(!(quant && impl == 1), "paged_attention impl 1 does not support an int8 cache");
  if (impl == 0) {
    // Split the context only when there are too few (sequence, head) pairs to
    // fill the GPU and the context is long enough to be worth splitting.
    const bool few_blocks = static_cast<int64_t>(S) * H < 2 * num_sms();
    impl = !vec_ok ? 1 : (few_blocks && max_context_len > PA_PART ? 3 : 2);
  }
  if (impl >= 2) {
    const float* ks = quant ? k_scale->data_ptr<float>() : nullptr;
    const float* vs = quant ? v_scale->data_ptr<float>() : nullptr;
    DISPATCH_FLOAT_HALF(q.scalar_type(), "paged_attention_v2", [&] {
      if (quant)
        launch_paged_v2_d<scalar_t, int8_t>(out, q, key_cache, value_cache, ks, vs, block_tables, context_lens,
                                            max_context_len, scale, impl == 3, D);
      else
        launch_paged_v2_d<scalar_t, scalar_t>(out, q, key_cache, value_cache, ks, vs, block_tables,
                                              context_lens, max_context_len, scale, impl == 3, D);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
  }

  dim3 grid(S, H);
  DISPATCH_FLOAT_HALF(q.scalar_type(), "paged_attention", [&] {
    if (D == 128) {
      paged_attn_kernel<scalar_t, 128, 256><<<grid, 256, smem, current_stream()>>>(
          out.data_ptr<scalar_t>(), q.data_ptr<scalar_t>(), key_cache.data_ptr<scalar_t>(),
          value_cache.data_ptr<scalar_t>(), block_tables.data_ptr<int>(), context_lens.data_ptr<int>(), H, Hkv,
          block_size, block_tables.size(1), scale, q.stride(0), q.stride(1), out.stride(0), out.stride(1));
    } else if (D == 64) {
      paged_attn_kernel<scalar_t, 64, 256><<<grid, 256, smem, current_stream()>>>(
          out.data_ptr<scalar_t>(), q.data_ptr<scalar_t>(), key_cache.data_ptr<scalar_t>(),
          value_cache.data_ptr<scalar_t>(), block_tables.data_ptr<int>(), context_lens.data_ptr<int>(), H, Hkv,
          block_size, block_tables.size(1), scale, q.stride(0), q.stride(1), out.stride(0), out.stride(1));
    } else if (D == 32) {
      paged_attn_kernel<scalar_t, 32, 256><<<grid, 256, smem, current_stream()>>>(
          out.data_ptr<scalar_t>(), q.data_ptr<scalar_t>(), key_cache.data_ptr<scalar_t>(),
          value_cache.data_ptr<scalar_t>(), block_tables.data_ptr<int>(), context_lens.data_ptr<int>(), H, Hkv,
          block_size, block_tables.size(1), scale, q.stride(0), q.stride(1), out.stride(0), out.stride(1));
    } else {
      TORCH_CHECK(false, "paged_attention: head dim must be 32, 64 or 128, got ", D);
    }
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
