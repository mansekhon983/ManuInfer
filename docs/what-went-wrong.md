# What went wrong

The things that did not work the first time, what I first thought the problem was, and what it really was. The numbers come from the other docs, which have the details.

## Kernels

**LayerNorm and softmax with a block per row.** The first versions gave each row a block of 256 threads. A GPT-2 row has 768 values, so each thread had only 3 of them, and most of the time went to `__syncthreads` and block reductions. Nsight Compute showed about a third of DRAM bandwidth. A warp per row, with the row kept in registers and warp shuffle reductions, took LayerNorm from 32% to 76% of DRAM and softmax from 33% to 81%. The block version is still in `csrc/layernorm.cu` as impl 1.

**Prefill attention on the FP32 units.** v1 gave each thread one query row. It was bound by the FP32 units, and the registers it needed kept occupancy at 19%. v2 uses tensor cores (`mma.sync`), following FlashAttention-2.

**Paged decode attention, one key per warp.** In v1 a whole warp worked on one key: each lane loaded 2 bytes and needed 5 shuffle steps per key. Splitting each key across 8 lanes with 16 byte loads reached 93% of DRAM bandwidth.

**The Triton decode kernel beat my CUDA one.** With grouped query attention at batch 64, the Triton version was faster. The CUDA grid had the sequence as its fastest index, so the 7 query heads that share one key/value head ran far apart and each read the same keys and values again from DRAM. Making the head the fastest index puts them next to each other, so the shared data comes from L2: 289 us went to 206 us. Triton still wins at head size 128.

**The first int4 kernel was no faster than int8.** My first guess was the integer to float conversion, since I2F runs at a quarter of the FMA rate on Turing. I replaced it with the exponent trick, and almost nothing changed. Nsight Compute then showed 53% DRAM, 40% compute and full occupancy: the kernel was latency bound. An int4 row of TinyLlama is only 1 KB, so too few loads were in flight. Giving each warp 4 rows and issuing all their loads before using any of them took the gate+up layer from 51 us to 35 us, and TinyLlama decoding from 4.64 to 3.02 ms per token.

## Engine

**The LM head on an unaligned cuBLAS kernel.** GPT-2's vocab of 50257 is not a multiple of 8, so `h @ wte.t()` ran on a slow unaligned kernel: 527 us per call at batch 64. Padding a contiguous copy to a multiple of 128 columns fixed it.

**Prefill one prompt at a time** took 25.2% of the run. Prompts are now packed into one pass with no padding.

**The KV cache layout.** `[block, token, head, dim]` spread one head's keys out with a stride. Changing it to `[block, head, token, dim]` took decode attention from 74% to 95% of DRAM.

## Accuracy

**Quantizing the LM head.** In the first int8 version the LM head was quantized too, and the top 1 match on GPT-2 was 93.26%. Almost all of that error came from the LM head, so it stays fp16 (99.16% with every other layer in int8).

**int4 with plain rounding** matches the fp16 model only 79.58% to 94.24% of the time, depending on model and group size. AWQ or GPTQ would fix most of that; they are not implemented.

**The int8 KV cache on Qwen2.5** drops to a 94.78% match, because a few of its key channels are very large and use up most of the 8 bit range.

**Speculative decoding on normal text** is slightly slower (3.57 vs 3.48 ms per token), because few n-gram guesses are right.
