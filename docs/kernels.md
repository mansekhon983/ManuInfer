# The kernels

All kernels are in `csrc/`. Where there is more than one version, `impl=0` picks the best one for the inputs, and the other values force a version for tests and benchmarks.

| kernel | file | what it does |
|---|---|---|
| `layernorm`, `fused_add_layernorm` | layernorm.cu | LayerNorm, and residual add + LayerNorm in one pass |
| `rmsnorm` | llama_ops.cu | RMSNorm, optionally with the residual add fused in |
| `rope` | llama_ops.cu | rotary position embeddings, in place on the q and k heads of the fused qkv output |
| `bias_gelu`, `silu_mul` | elementwise.cu, llama_ops.cu | bias + GELU (GPT-2) and SwiGLU (Llama) in one pass |
| `softmax` | elementwise.cu | row softmax |
| `flash_attn`, `flash_attn_varlen` | flash_attn.cu | prefill attention on tensor cores, batched or packed |
| `extend_attention` | paged_prefill.cu | attention for new tokens over the paged cache, tensor cores, GQA, head dim 64 / 128, fp16 or int8 cache |
| `reshape_and_cache` | paged_attn.cu | writes new keys and values into the paged cache, optionally as int8 |
| `paged_attention` | paged_attn.cu | decode attention over the paged cache, GQA, fp16 or int8, split context for small batches |
| `gemv_linear` | gemv.cu | linear layer for 1 to 8 rows, fp16, int8 or int4 weight rows, with bias and GELU fused in |
| `sgemm` | sgemm.cu | FP32 matmul in 5 steps, from naive to 2D register tiling |
| `rmsnorm`, `paged_attention` | manuinfer/triton_kernels.py | the same two kernels written in Triton |

## Kernel benchmarks (`python bench/bench_kernels.py`)

fp16. "ours v1" is the first version I wrote, "ours" the current one. Short kernels are timed over back to back runs, so CPU launch time does not hide the kernel time.

| op (GPT-2 shapes) | PyTorch us | ours v1 us | ours us | speedup | PyTorch GB/s | ours GB/s |
|--------------------------|------------|------------|---------|---------|--------------|-----------|
| layernorm 4096x768       | 48.9       | 100.0      | 34.8    | 1.41x   | 257          | 362       |
| add + layernorm 4096x768 | 106.1      | 81.6       | 66.4    | 1.60x   | 237          | 379       |
| bias + gelu 4096x3072    | 323.7      | -          | 140.4   | 2.31x   | 155          | 359       |
| softmax 4096x1024        | 47.9       | 94.9       | 44.7    | 1.07x   | 350          | 375       |

Prefill attention, causal, times in ms:

| shape                | naive PyTorch | PyTorch SDPA | ours v1 | ours  | vs naive | vs SDPA |
|----------------------|---------------|--------------|---------|-------|----------|---------|
| B=1 H=12 T=256 D=64  | 0.283         | 0.023        | 0.158   | 0.022 | 13.14x   | 1.09x   |
| B=1 H=12 T=1024 D=64 | 1.775         | 0.154        | 0.977   | 0.131 | 13.54x   | 1.17x   |
| B=8 H=12 T=512 D=64  | 3.320         | 0.245        | 1.726   | 0.213 | 15.62x   | 1.15x   |

Prefill attention reading keys and values from the paged cache (`extend_attention`), times in ms. SDPA gets contiguous K and V, so it does not pay for the block table. H=a/b means a query heads sharing b key/value heads.

| shape                  | PyTorch SDPA | ours FP32 cores | ours tensor cores | vs SDPA |
|------------------------|--------------|-----------------|-------------------|---------|
| B=1 T=1024 H=14/2 D=64 | 0.168        | 1.391           | 0.145             | 1.16x   |
| B=4 T=512 H=14/2 D=64  | 0.162        | 1.286           | 0.140             | 1.16x   |
| B=1 T=1024 H=32/4 D=64 | 0.299        | 2.507           | 0.268             | 1.11x   |
| B=2 T=512 H=12/2 D=128 | 0.146        | 1.667           | 0.204             | 0.72x   |

Decode attention over the paged cache (GPT-2 shapes), times in microseconds. The baseline gathers the blocks and calls SDPA with a mask.

| batch            | PyTorch us | impl 1 | impl 2 | impl 3 | auto  | auto vs PyTorch | auto KV GB/s |
|------------------|------------|--------|--------|--------|-------|-----------------|--------------|
| seqs=1 ctx=512   | 213.0      | 40.1   | 12.8   | 10.8   | 10.8  | 19.69x          | 145          |
| seqs=16 ctx=256  | 274.0      | 68.4   | 36.3   | 40.6   | 36.2  | 7.56x           | 347          |
| seqs=64 ctx=512  | 1726.7     | 429.3  | 252.7  | 279.6  | 252.9 | 6.83x           | 398          |
| seqs=64 ctx=1024 | 3379.4     | 832.8  | 490.0  | 520.2  | 490.4 | 6.89x           | 411          |

Linear layer with 1 row (decoding one sequence), times in microseconds. The small GPT-2 layers fit in L2 cache when the same layer runs over and over, which is why the fp16 qkv number is above the DRAM limit; the TinyLlama rows are the realistic ones.

| layer                        | cuBLAS us | ours fp16 | ours int8 | ours int4 | fp16 GB/s | int8 GB/s | int4 GB/s |
|------------------------------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|
| GPT-2 qkv 768x2304           | 16.0      | 5.9       | 6.2       | 6.2       | 596       | 285       | 143       |
| GPT-2 mlp down 3072x768      | 17.7      | 13.0      | 6.1       | 6.1       | 362       | 384       | 192       |
| GPT-2 lm head 768x50257      | 225.3     | 192.5     | 104.5     | 54.9      | 401       | 369       | 352       |
| TinyLlama qkv 2048x2560      | 51.4      | 27.3      | 15.6      | 8.4       | 384       | 335       | 311       |
| TinyLlama gate+up 2048x11264 | 227.3     | 118.8     | 57.3      | 34.8      | 388       | 402       | 332       |
| TinyLlama down 5632x2048     | 59.2      | 57.0      | 31.3      | 18.2      | 404       | 368       | 317       |

Triton against hand written CUDA, fp16, times in microseconds:

| kernel                                  | PyTorch | Triton | CUDA (ours) |
|-----------------------------------------|---------|--------|-------------|
| rmsnorm 4096x896                        | 382.8   | 42.6   | 40.6        |
| rmsnorm 4096x2048                       | 834.5   | 127.3  | 89.1        |
| paged decode S=1 ctx=1024 H=14/2 D=64   | 248.4   | 36.6   | 11.4        |
| paged decode S=64 ctx=512 H=14/2 D=64   | 700.6   | 206.8  | 205.5       |
| paged decode S=64 ctx=512 H=32/4 D=64   | 1453.7  | 520.4  | 453.5       |
| paged decode S=32 ctx=1024 H=12/2 D=128 | 892.9   | 238.6  | 331.3       |

The Triton versions are a fraction of the code and come close. The CUDA decode kernel wins clearly at batch size 1 because it splits long contexts across blocks (the Triton one does not), and loses at head dim 128.

SGEMM, square N x N, fp32, GFLOP/s and percent of cuBLAS (`python bench/bench_sgemm.py`):

| kernel               | N=1024      | N=2048      | N=4096      |
|----------------------|-------------|-------------|-------------|
| 0 naive              | 62 (1%)     | 62 (1%)     | 64 (1%)     |
| 1 coalesced          | 893 (17%)   | 833 (10%)   | 878 (11%)   |
| 2 shared memory      | 1136 (22%)  | 1080 (14%)  | 1156 (14%)  |
| 3 1d register tiling | 2541 (49%)  | 2774 (35%)  | 2816 (34%)  |
| 4 2d register tiling | 4866 (94%)  | 5149 (65%)  | 5610 (68%)  |
| cuBLAS               | 5191 (100%) | 7969 (100%) | 8236 (100%) |

## Nsight Compute (`python bench/ncu_summary.py`)

Every kernel version side by side. Values are percent of the GPU's peak.

| kernel                                           | time us  | DRAM % | SM % | tensor % | occupancy % |
|--------------------------------------------------|----------|--------|------|----------|-------------|
| layernorm v1 (block per row)                     | 78.0     | 32     | 58   | 0        | 96          |
| layernorm v2 (warp per row)                      | 32.2     | 76     | 27   | 0        | 62          |
| add + layernorm (warp per row)                   | 63.9     | 83     | 14   | 0        | 61          |
| softmax v1 (block per row)                       | 103.7    | 33     | 50   | 0        | 96          |
| softmax v2 (warp per row)                        | 42.1     | 81     | 22   | 0        | 71          |
| bias + gelu                                      | 129.9    | 86     | 44   | 0        | 94          |
| flash attention v1 (FP32 cores)                  | 1059.1   | 1      | 23   | 0        | 19          |
| flash attention v2 (tensor cores)                | 136.4    | 9      | 34   | 28       | 32          |
| paged attention v1                               | 462.8    | 50     | 56   | 0        | 94          |
| paged attention v2 (vectorized)                  | 248.8    | 93     | 26   | 0        | 96          |
| paged attention v3 partitions                    | 264.9    | 89     | 36   | 0        | 96          |
| paged attention v2, GQA 14/2 (Qwen shape)        | 151.7    | 26     | 51   | 0        | 94          |
| paged attention v3 merge                         | 5.4      | 36     | 15   | 0        | 75          |
| sgemm 0 naive                                    | 286749.8 | 1      | 6    | 0        | 98          |
| sgemm 1 coalesced                                | 21752.2  | 12     | 80   | 0        | 100         |
| sgemm 2 shared memory                            | 16555.8  | 16     | 72   | 0        | 100         |
| sgemm 3 1d tiling                                | 6973.2   | 17     | 57   | 0        | 99          |
| sgemm 4 2d tiling                                | 3712.8   | 9      | 59   | 0        | 47          |
| gemv, fp16 rows (lm head, 1 row)                 | 187.8    | 95     | 21   | 0        | 95          |
| gemv, int8 rows (mlp up, 1 row)                  | 9.7      | 56     | 46   | 1        | 89          |
| gemv, int4 rows (TinyLlama gate+up, 1 row)       | 38.9     | 73     | 49   | 0        | 77          |
| rmsnorm (warp per row, Qwen 896 wide)            | 39.9     | 73     | 21   | 0        | 72          |
| extend attention (tensor cores, paged, GQA 14/2) | 154.0    | 4      | 36   | 28       | 33          |

The GQA decode row shows low DRAM use on purpose: the 7 query heads that share a key/value head read it from L2 (see below).

## What I changed in each kernel

**LayerNorm, RMSNorm and softmax.** These only read and write memory, so the goal is to get close to DRAM bandwidth. The first versions used one block of 256 threads per row. A GPT-2 row has 768 values, so each thread had only 3 of them, and most of the time went to `__syncthreads` and block reductions. In v2 one warp owns a row. Each lane loads 16 bytes at a time, keeps its part of the row in registers, and the reductions are warp shuffles with no shared memory. DRAM use went from 32% to 76% for LayerNorm and from 33% to 81% for softmax. RMSNorm picks its load width from the row size, because Qwen2.5-0.5B rows (896 values) only divide into 8 byte loads.

**Prefill attention.** v1 gives each thread one query row and walks over K and V in tiles in shared memory with an online softmax. It was bound by the FP32 units, and each thread needs a lot of registers, so occupancy was 19%. v2 uses tensor cores through the `mma.sync.m16n8k8` PTX instruction, following FlashAttention-2: each warp owns 16 query rows and keeps its Q fragment in registers; the output layout of one mma matches the input layout of the next, so P = exp(S - max) is packed to fp16 in place and fed straight into O += P V; and the PTX ISA documents which rows each thread holds, so the online softmax rescale is a plain multiply on registers. `extend_attention` is the same design, except that each tile of K and V is gathered from the paged cache through the block table (and turned back into fp16 on the way into shared memory when the cache is int8).

**Paged decode attention.** v1 had a whole warp work on one key at a time: each lane loaded 2 bytes and the warp needed 5 shuffle steps per key. v2 splits each key across 8 lanes that each load 16 bytes, so a warp handles 4 keys at once with 3 shuffle steps, and reaches 93% of DRAM bandwidth. v3 also splits long contexts into chunks of 128 keys with their own blocks and merges the partial results (split-K, also called flash decoding), which fills the GPU when the batch is small. For grouped query attention, the first version ran slower than the Triton version at batch 64. The grid had the sequence as its fastest index, so the 7 query heads that share one key/value head ran far apart and each read it again from DRAM. Making the head the fastest index puts them next to each other, so the shared keys and values come from L2: 289 us went to 206 us on that shape.

**Small batch linear layers.** With 1 to 8 rows, a linear layer is limited by reading the weights. `gemv_linear` stores weights as rows `[out, in]`, so one warp reads one output's weights as one contiguous run, and the bias and GELU are applied in the same kernel. int8 rows read half the bytes and int4 rows a quarter. The first int4 version was no faster than int8. Turning integers into floats with I2F runs at a quarter of the FMA rate on Turing, so I replaced it with the exponent trick (OR the integer into the bit pattern of 2^23, subtract 2^23), but that changed almost nothing. Nsight Compute then showed the real problem: 53% DRAM, 40% compute, full occupancy, so the kernel was latency bound. An int4 row of TinyLlama is only 1 KB, so each warp had two 16 byte loads per lane in flight. Giving each warp 4 rows and issuing all their loads before using any of them took the gate+up layer from 51 us to 35 us and TinyLlama single request decoding from 4.64 ms to 3.02 ms per token (measured during development).

**SGEMM.** A learning exercise, not used by the model. Each version fixes the main problem of the one before: coalesced loads; shared memory tiles; each thread computes 8 outputs, so values are reused from registers; each thread computes an 8x8 block with float4 loads and A transposed in shared memory. The last reaches 94% of cuBLAS at N=1024 and 68% at N=4096.
