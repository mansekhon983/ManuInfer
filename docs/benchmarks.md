# Benchmarks

All numbers were measured on an RTX 2070 (Turing, 8 GB) on Linux, with PyTorch 2.15 and CUDA 13. The scripts are in `bench/`, and each table says which one made it.

## End to end throughput

128 requests sent at once, prompts of 32 to 512 tokens, 32 to 256 output tokens each. Up to 64 sequences run at once. HF is Hugging Face `generate()` on static batches of 32 (`bench/bench_engine.py` for GPT-2, `bench/bench_models.py` for the others).

| output tokens/s | GPT-2 (124M) | Qwen2.5-0.5B | TinyLlama-1.1B |
|---|---|---|---|
| HF transformers, static batches of 32 | 1214 | 714 | 668 |
| ManuInfer, stock PyTorch ops | 661 | 361 | 330 |
| ManuInfer, our kernels + CUDA graphs | 10904 | 3662 | 1618 |
| ManuInfer, our kernels + CUDA graphs + int8 KV | 12033 | 3357 | 1582 |
| speedup over HF (best row) | 9.91x | 5.13x | 2.42x |

- The stock PyTorch row is a correctness reference, not a fair speed baseline. Its prefill attention runs one sequence at a time in Python (`reference.extend_attention`), so it is slower than HF.
- The int8 KV cache helps GPT-2, where attention over the cache is the biggest cost. Qwen2.5 and TinyLlama use grouped query attention, so their cache is already several times smaller, and quantizing it costs more than it saves.
- The gain over HF shrinks as the model grows, because large matmuls (cuBLAS for both) take a bigger share of the time.

## Single request latency

Prompt of 128 tokens, 256 new tokens, batch size 1, CUDA graphs.

| ms per token | GPT-2 | Qwen2.5-0.5B | TinyLlama-1.1B |
|---|---|---|---|
| HF transformers | 6.83 | 19.47 | 17.38 |
| ManuInfer, fp16 weights | 1.14 | 3.41 | 6.40 |
| ManuInfer, int8 weights | 0.90 | 2.57 | 4.31 |
| ManuInfer, int4 weights, groups of 128 | - | 2.28 | 3.17 |

At batch size 1 every weight is read once per token, so the time is set by memory bandwidth, and fewer bytes per weight means faster tokens. The LM head always stays fp16 (see [accuracy.md](accuracy.md)). For GPT-2, the full table with and without CUDA graphs is in `bench/bench_engine.py`: our kernels take 2.00 ms per token without graphs and 1.14 ms with them.

## Prefix caching

64 requests sent at once, each a shared system prompt of about 600 tokens plus a short question, 32 output tokens (`bench_models.py --only prefix`).

| | time s | TTFT p50 ms | TTFT p99 ms | prompt tokens from cache |
|---|---|---|---|---|
| Qwen2.5-0.5B, prefix caching off | 2.01 | 830 | 1677 | 0.0% |
| Qwen2.5-0.5B, prefix caching on | 0.55 | 167 | 176 | 89.7% |
| TinyLlama-1.1B, prefix caching off | 5.40 | 2405 | 4767 | 0.0% |
| TinyLlama-1.1B, prefix caching on | 1.21 | 430 | 488 | 90.0% |

The terminal chat (`pixi run chat`) shows the same effect turn by turn: every turn resends the whole conversation, and the earlier turns come from the cache.

## Chunked prefill

32 short requests are decoding 256 tokens each while 8 prompts of 1500 to 1800 tokens arrive. A gap is the time between two tokens of the same short request (`bench_models.py --only chunked`).

| | gap p50 ms | gap p99 ms | gap max ms | long prompt TTFT p50 ms |
|---|---|---|---|---|
| Qwen2.5-0.5B, chunked prefill off | 6.40 | 77.8 | 79.8 | 80 |
| Qwen2.5-0.5B, 512 tokens per step | 6.75 | 27.4 | 29.1 | 99 |
| TinyLlama-1.1B, chunked prefill off | 12.70 | 215.6 | 377.6 | 431 |
| TinyLlama-1.1B, 512 tokens per step | 13.11 | 71.8 | 73.7 | 525 |

Without chunking, a long prompt runs in one step and every running request waits for it. With chunking, the prompt is split over several steps that each also run the decodes, so the worst gap shrinks. The price is that the long prompt itself starts a little later.

## Speculative decoding

One request, greedy, 128 new tokens. N-gram speculation guesses the next 4 tokens by finding the latest earlier occurrence of the last few tokens and copying what came after it. The model then checks all guesses in one pass (`bench_models.py --only spec`).

| ms per token | Qwen2.5-0.5B | accepted | TinyLlama-1.1B | accepted |
|---|---|---|---|---|
| copy task, plain decoding | 3.50 | - | 6.46 | - |
| copy task, n-gram speculation | 1.61 | 74% | 2.37 | 86% |
| open ended, plain decoding | 3.48 | - | 6.41 | - |
| open ended, n-gram speculation | 3.57 | 8% | 6.74 | 3% |

It helps a lot when the output repeats the input (editing, extraction, quoting code) and costs a little when it does not, because the verification steps run without a CUDA graph. It is used for greedy requests only.

## Throughput against latency (GPT-2, `python bench/bench_latency.py`)

Total tokens per second is only half the story. A server also cares how long each user waits:

- **TTFT**, time to first token: from when the request arrives to its first output token.
- **TPOT**, time per output token: the average gap between its later tokens.

All runs use our kernels, CUDA graphs, the int8 KV cache and 6144 cache blocks. Median (p50) and 99th percentile (p99) over requests.

**Batch size.** 128 requests sent at once, with different limits on how many run together:

| max batch | tokens/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | TPOT p99 ms | preemptions |
|-----------|----------|-------------|-------------|-------------|-------------|-------------|
| 8         | 4531     | 1723        | 3663        | 1.67        | 1.95        | 0           |
| 16        | 7387     | 952         | 2084        | 2.01        | 2.17        | 0           |
| 32        | 10228    | 603         | 1338        | 2.78        | 3.23        | 0           |
| 64        | 11598    | 192         | 1042        | 4.61        | 5.36        | 0           |
| 128       | 13037    | 165         | 398         | 6.24        | 11.97       | 0           |

A bigger batch gives more tokens per second in total, but each step does more work, so every request gets its tokens more slowly. Here TTFT is mostly time waiting in the queue, so it falls as the batch grows.

**Load.** 512 requests arriving at random times (a Poisson process) at a set average rate, max batch 128:

| requests/s | tokens/s | TTFT p50 ms | TTFT p99 ms | TPOT p50 ms | TPOT p99 ms |
|------------|----------|-------------|-------------|-------------|-------------|
| 10         | 1318     | 4           | 8           | 1.51        | 1.67        |
| 20         | 2622     | 5           | 10          | 1.67        | 2.02        |
| 40         | 5172     | 6           | 13          | 2.00        | 2.58        |
| 60         | 7634     | 8           | 22          | 2.95        | 4.62        |
| 80         | 9355     | 26          | 186         | 11.19       | 14.07       |
| 100        | 9368     | 379         | 1480        | 13.18       | 14.28       |
| 120        | 9221     | 859         | 2528        | 13.48       | 14.76       |
| 160        | 9270     | 1342        | 3619        | 13.38       | 15.07       |

Up to 60 requests per second the engine keeps up: a new request starts right away and the extra load shows up as a higher TPOT. From 80 on, throughput stops growing and new requests wait in the queue, so TTFT jumps. For a live service, pick a latency target first and take the most throughput that stays under it.
