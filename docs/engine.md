# How the engine works

All of this is in `manuinfer/engine.py`.

**Paged KV cache.** The cache for each layer is one big pool of blocks with shape `[num_blocks, kv_heads, 16, head_dim]`. A sequence gets blocks one at a time as it grows, and its block table lists them in order. There is no padding to the max length. Block 0 is never handed out; padding rows write there, which keeps the kernels free of branches on padding. With `kv_dtype=torch.int8` the cache is int8, with a float scale per token and head.

**One forward pass for everything that is not a plain decode.** Every sequence tracks how many of its tokens already have keys and values in the cache (`num_cached`). A step feeds each scheduled sequence the next slice of its tokens: a whole prompt, a chunk of one, the tokens after a prefix cache hit, or the last token plus a few speculative guesses. The model writes the new keys and values into the cache first, and then `extend_attention` reads everything from the cache with a causal mask shifted by what was already there. So prefill, chunked prefill, prefix hits and speculative verification all use the same kernel. Steps where every row is a plain decode use `paged_attention` and a CUDA graph instead.

**Scheduling.** Each `step()`:

1. Schedules the running decodes first, one token each (more with speculation). If the cache is full, the newest running sequence is preempted: its blocks are freed and it goes back to the front of the queue to be recomputed.
2. Fills the rest of the token budget (`max_num_batched_tokens`, 2048 by default) with prompt chunks, first from sequences part way through their prompt, then from new requests.
3. Runs one forward pass, samples a token for every sequence whose input is now complete, checks speculative guesses, and finishes sequences that hit a stop condition.

`step()` returns the new tokens of every request, which is what the server streams.

**Prefix caching.** A full block is identified by a hash of its tokens and of the hash of the block before it, so equal hashes mean equal prefixes. New requests take matching blocks from the cache (with a reference count) and skip computing those tokens. Freed blocks keep their contents and stay findable until memory is needed, oldest first.

**CUDA graphs.** The decode step is captured once for batch sizes 1, 2, 4, and so on up to the max batch. A batch is padded up to the next size. All kernels launch on PyTorch's current stream and take `max_context_len` as a fixed argument instead of reading it from the GPU, which is what makes them safe to capture.

**Quantized weights.** `model.enable_quantized_weights(8)` keeps an int8 copy of every layer weight with one scale per output, and `enable_quantized_weights(4, group_size)` an int4 copy with one scale per group of inputs. Decode steps with 8 rows or fewer use them through `gemv_linear`. Prefill and large batches keep using fp16 with cuBLAS.

**Server.** `manuinfer/server.py` runs the engine in one background thread that owns the GPU. HTTP handlers (FastAPI) hand it requests through a queue and get each step's tokens back on an asyncio queue. Text is detokenized incrementally and a partial UTF-8 character is held back until it is complete. A client that disconnects has its request aborted.

## Profiling the whole engine

After the kernels were fast on their own, I profiled full GPT-2 engine runs with Nsight Systems (`bench/profile_engine.py`, with NVTX ranges around each part of a step). Each row is one round of changes, with the throughput measured right after it. These were measured during development on the same GPU under WSL2, before the move to Linux, so they are not comparable to the tables above.

| change | output tokens/s |
|---|---|
| start | 7349 |
| LM head fix, packed prefill, pinned decode inputs, argmax on fp16 | 9045 |
| KV cache layout with each head's block contiguous | 9564 |
| int8 KV cache | 10958 |
| decode inputs copied straight into the graph's buffers | 11461 |
| batch 128 with twice the cache blocks | 14353 |

- **LM head.** `h @ wte.t()` with a vocab of 50257 (not a multiple of 8) pushed cuBLAS onto an unaligned kernel (`cutlass ... tn_align1`) that took 527 us per call at batch 64. A contiguous copy padded to a multiple of 128 columns fixed it.
- **Prefill one prompt at a time** took 25.2% of the run. Prompts are now packed into one pass with no padding.
- **Python overhead.** The decode inputs are filled into pinned host buffers through numpy and, with graphs on, copied straight into the graph's input buffers, so a step is 5 copies and one launch.
- **Decode attention** was then 43.8% of GPU time and already near the memory limit, so the fix was to read better placed and fewer bytes: the layout changed from `[block, token, head, dim]` to `[block, head, token, dim]` (DRAM use 74% to 95%), and the optional int8 cache.
