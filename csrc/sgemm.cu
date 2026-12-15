// FP32 matrix multiply, C = A @ B, written five times. Each version fixes the
// main bottleneck of the one before it. All matrices are row major.
//
//   0 naive       one thread per output. Neighbouring threads walk down a
//                 column of C, so loads from B are not coalesced.
//   1 coalesced   same work, but neighbouring threads take neighbouring columns,
//                 so a warp reads one row of B in a single transaction.
//   2 smem        32x32 tiles of A and B are staged in shared memory, so each
//                 value loaded from global memory is used 32 times.
//   3 1d tiling   each thread computes 8 outputs down a column. One value of B
//                 from shared memory is reused 8 times from a register.
//   4 2d tiling   each thread computes an 8x8 block of outputs from 8 values of
//                 A and 8 values of B held in registers (64 FMAs per 16 shared
//                 loads). Global loads are float4 and A is stored transposed in
//                 shared memory so the inner loop reads it contiguously.
//
// Versions 0 to 2 handle any size. Versions 3 and 4 need the sizes to be
// multiples of their tile sizes, which the host code checks.

#include "common.cuh"

__global__ void sgemm_naive(int M, int N, int K, const float* __restrict__ A,
                            const float* __restrict__ B, float* __restrict__ C) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  const int col = blockIdx.y * blockDim.y + threadIdx.y;
  if (row < M && col < N) {
    float s = 0.f;
    for (int k = 0; k < K; k++) s += A[row * K + k] * B[k * N + col];
    C[row * N + col] = s;
  }
}

__global__ void sgemm_coalesced(int M, int N, int K, const float* __restrict__ A,
                                const float* __restrict__ B, float* __restrict__ C) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row < M && col < N) {
    float s = 0.f;
    for (int k = 0; k < K; k++) s += A[row * K + k] * B[k * N + col];
    C[row * N + col] = s;
  }
}

template <int TILE>
__global__ void sgemm_smem(int M, int N, int K, const float* __restrict__ A,
                           const float* __restrict__ B, float* __restrict__ C) {
  __shared__ float As[TILE][TILE];
  __shared__ float Bs[TILE][TILE];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int row = blockIdx.y * TILE + ty;
  const int col = blockIdx.x * TILE + tx;
  float s = 0.f;
  for (int k0 = 0; k0 < K; k0 += TILE) {
    As[ty][tx] = (row < M && k0 + tx < K) ? A[row * K + k0 + tx] : 0.f;
    Bs[ty][tx] = (k0 + ty < K && col < N) ? B[(k0 + ty) * N + col] : 0.f;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < TILE; k++) s += As[ty][k] * Bs[k][tx];
    __syncthreads();
  }
  if (row < M && col < N) C[row * N + col] = s;
}

// Block computes a BM x BN tile with BM * BN / TM threads.
template <int BM, int BN, int BK, int TM>
__global__ void __launch_bounds__(BM * BN / TM)
    sgemm_1d_tiling(int M, int N, int K, const float* __restrict__ A, const float* __restrict__ B,
                    float* __restrict__ C) {
  __shared__ float As[BM * BK];
  __shared__ float Bs[BK * BN];
  const int tid = threadIdx.x;
  const int thread_col = tid % BN;
  const int thread_row = tid / BN;

  A += blockIdx.y * BM * K;
  B += blockIdx.x * BN;
  C += blockIdx.y * BM * N + blockIdx.x * BN;

  // With BM * BK == BN * BK == number of threads, each thread loads one value
  // of each tile.
  const int a_col = tid % BK, a_row = tid / BK;
  const int b_col = tid % BN, b_row = tid / BN;

  float res[TM] = {0.f};
  for (int k0 = 0; k0 < K; k0 += BK) {
    As[a_row * BK + a_col] = A[a_row * K + a_col];
    Bs[b_row * BN + b_col] = B[b_row * N + b_col];
    __syncthreads();
    A += BK;
    B += BK * N;
#pragma unroll
    for (int k = 0; k < BK; k++) {
      const float b = Bs[k * BN + thread_col];
#pragma unroll
      for (int r = 0; r < TM; r++) res[r] += As[(thread_row * TM + r) * BK + k] * b;
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < TM; r++) C[(thread_row * TM + r) * N + thread_col] = res[r];
}

// Block computes a BM x BN tile with (BM / TM) * (BN / TN) threads.
template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
    sgemm_2d_tiling(int M, int N, int K, const float* __restrict__ A, const float* __restrict__ B,
                    float* __restrict__ C) {
  constexpr int NT = (BM / TM) * (BN / TN);
  static_assert(BM * BK == NT * 4 && BN * BK == NT * 4, "each thread loads one float4 per tile");
  __shared__ float As[BK * BM];  // transposed: As[k * BM + m]
  __shared__ float Bs[BK * BN];

  const int tid = threadIdx.x;
  const int thread_col = tid % (BN / TN);
  const int thread_row = tid / (BN / TN);

  A += blockIdx.y * BM * K;
  B += blockIdx.x * BN;
  C += blockIdx.y * BM * N + blockIdx.x * BN;

  const int a_row = tid / (BK / 4), a_col4 = tid % (BK / 4);
  const int b_row = tid / (BN / 4), b_col4 = tid % (BN / 4);

  float acc[TM * TN] = {0.f};
  float reg_m[TM], reg_n[TN];

  for (int k0 = 0; k0 < K; k0 += BK) {
    const float4 a = reinterpret_cast<const float4*>(&A[a_row * K + a_col4 * 4])[0];
    As[(a_col4 * 4 + 0) * BM + a_row] = a.x;
    As[(a_col4 * 4 + 1) * BM + a_row] = a.y;
    As[(a_col4 * 4 + 2) * BM + a_row] = a.z;
    As[(a_col4 * 4 + 3) * BM + a_row] = a.w;
    reinterpret_cast<float4*>(&Bs[b_row * BN + b_col4 * 4])[0] =
        reinterpret_cast<const float4*>(&B[b_row * N + b_col4 * 4])[0];
    __syncthreads();
    A += BK;
    B += BK * N;

#pragma unroll
    for (int k = 0; k < BK; k++) {
#pragma unroll
      for (int i = 0; i < TM; i++) reg_m[i] = As[k * BM + thread_row * TM + i];
#pragma unroll
      for (int j = 0; j < TN; j++) reg_n[j] = Bs[k * BN + thread_col * TN + j];
#pragma unroll
      for (int i = 0; i < TM; i++)
#pragma unroll
        for (int j = 0; j < TN; j++) acc[i * TN + j] += reg_m[i] * reg_n[j];
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < TM; i++) {
#pragma unroll
    for (int j = 0; j < TN; j += 4) {
      float4 r = make_float4(acc[i * TN + j], acc[i * TN + j + 1], acc[i * TN + j + 2],
                             acc[i * TN + j + 3]);
      reinterpret_cast<float4*>(&C[(thread_row * TM + i) * N + thread_col * TN + j])[0] = r;
    }
  }
}

torch::Tensor sgemm(torch::Tensor A, torch::Tensor B, int64_t variant) {
  CHECK_INPUT(A);
  CHECK_INPUT(B);
  TORCH_CHECK(A.scalar_type() == at::kFloat && B.scalar_type() == at::kFloat, "sgemm is fp32 only");
  TORCH_CHECK(A.dim() == 2 && B.dim() == 2 && A.size(1) == B.size(0), "sgemm: bad shapes");
  const int M = A.size(0), K = A.size(1), N = B.size(1);
  auto C = torch::empty({M, N}, A.options());
  const c10::cuda::CUDAGuard guard(A.device());
  const float* a = A.data_ptr<float>();
  const float* b = B.data_ptr<float>();
  float* c = C.data_ptr<float>();
  auto stream = current_stream();

  switch (variant) {
    case 0: {
      dim3 block(32, 32), grid((M + 31) / 32, (N + 31) / 32);
      sgemm_naive<<<grid, block, 0, stream>>>(M, N, K, a, b, c);
      break;
    }
    case 1: {
      dim3 block(32, 32), grid((N + 31) / 32, (M + 31) / 32);
      sgemm_coalesced<<<grid, block, 0, stream>>>(M, N, K, a, b, c);
      break;
    }
    case 2: {
      dim3 block(32, 32), grid((N + 31) / 32, (M + 31) / 32);
      sgemm_smem<32><<<grid, block, 0, stream>>>(M, N, K, a, b, c);
      break;
    }
    case 3: {
      constexpr int BM = 64, BN = 64, BK = 8, TM = 8;
      TORCH_CHECK(M % BM == 0 && N % BN == 0 && K % BK == 0,
                  "sgemm variant 3 needs M, N multiples of 64 and K a multiple of 8");
      dim3 grid(N / BN, M / BM);
      sgemm_1d_tiling<BM, BN, BK, TM><<<grid, BM * BN / TM, 0, stream>>>(M, N, K, a, b, c);
      break;
    }
    case 4: {
      constexpr int BM = 128, BN = 128, BK = 8, TM = 8, TN = 8;
      TORCH_CHECK(M % BM == 0 && N % BN == 0 && K % BK == 0,
                  "sgemm variant 4 needs M, N multiples of 128 and K a multiple of 8");
      dim3 grid(N / BN, M / BM);
      sgemm_2d_tiling<BM, BN, BK, TM, TN><<<grid, (BM / TM) * (BN / TN), 0, stream>>>(M, N, K, a, b, c);
      break;
    }
    default:
      TORCH_CHECK(false, "sgemm: variant must be 0 to 4");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return C;
}
