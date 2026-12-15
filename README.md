# ManuInfer

How fast can a small language model answer on a 2018 gaming GPU?

ManuInfer is a small inference engine for language models, like a tiny vLLM, with its own CUDA kernels. It runs GPT-2, Qwen2.5 and TinyLlama, serves many requests at once, and has an OpenAI style API. On an RTX 2070 it serves 2.42 to 8.98 times more tokens per second than Hugging Face transformers, and in fp32 it gives exactly the same tokens.

![Throughput and single request speed against Hugging Face on an RTX 2070](docs/figure.svg)

## What is in it

- CUDA kernels I wrote for attention (prompts, chunks and single tokens, all reading a paged KV cache), LayerNorm, RMSNorm, rotary embeddings, GELU, SwiGLU and softmax, plus linear layers with int8 and int4 weights. The first, slow version of each kernel is kept next to the fast one, with Nsight Compute numbers for both.
- A paged KV cache with continuous batching: requests join and leave the batch at every step, and memory is used only for real tokens.
- Chunked prefill, prefix caching and speculative decoding (n-gram guesses).
- CUDA graphs, so a decode step is one launch instead of hundreds.
- An OpenAI compatible server with streaming, and a chat in the terminal.
- Two kernels also written in Triton, to compare with the CUDA versions.
- 444 tests. In fp32 the greedy output matches Hugging Face token for token on all three models.

## Results

All on an RTX 2070 with 8 GB, in fp16.

**Throughput.** 128 requests sent at once, prompts of 32 to 512 tokens, 32 to 256 new tokens each. Hugging Face runs them in fixed batches of 32.

| output tokens per second | GPT-2 (124M) | Qwen2.5-0.5B | TinyLlama-1.1B |
| --- | ---: | ---: | ---: |
| Hugging Face transformers | 1214 | 714 | 668 |
| ManuInfer | 10904 | 3662 | 1618 |
| speedup | 8.98x | 5.13x | 2.42x |

**One request.** Prompt of 128 tokens, 256 new tokens.

| ms per token | GPT-2 | Qwen2.5-0.5B | TinyLlama-1.1B |
| --- | ---: | ---: | ---: |
| Hugging Face transformers | 6.83 | 19.47 | 17.38 |
| ManuInfer, fp16 weights | 1.14 | 3.41 | 6.40 |
| ManuInfer, int8 weights | 0.90 | 2.57 | 4.31 |
| ManuInfer, int4 weights | - | 2.28 | 3.17 |

**Engine features**, on Qwen2.5-0.5B:

- Prefix caching: 64 requests sharing a 600 token system prompt finish in 0.55 s instead of 2.01 s.
- Chunked prefill: while long prompts arrive, the worst wait between two tokens of a running request (99th percentile) drops from 77.8 ms to 27.4 ms.
- Speculative decoding: 1.61 ms per token instead of 3.50 when the answer repeats the prompt.

**Where it went wrong.**

- int4 weights are fast but not accurate enough yet. With plain rounding, the top token matches the fp16 model only 79.58% to 94.24% of the time, depending on the model and group size. Methods like AWQ or GPTQ would fix most of that.
- The int8 KV cache is fine for GPT-2 and TinyLlama, but drops Qwen2.5 to a 94.78% match, because a few of its key channels are very large.
- My first int4 kernel was no faster than int8. My first guess (slow integer to float conversion) was wrong. Nsight Compute showed too few memory loads in flight. Fixing that took TinyLlama with int4 from 4.64 to 3.02 ms per token.
- My Triton decode kernel first beat my CUDA one. The CUDA grid ran the attention heads that share data far apart, so they missed the cache. Fixing the order made it as fast as or faster than Triton, except at head size 128, where Triton still wins.
- Speculative decoding is slightly slower on normal text (3.57 vs 3.48 ms per token), where few guesses are right.
- The gain over Hugging Face shrinks as models grow, because large matrix multiplies (cuBLAS in both) take more of the time.

More numbers are in [docs/benchmarks.md](docs/benchmarks.md) and [docs/kernels.md](docs/kernels.md).

## Try it

```bash
pixi run chat                     # chat with Qwen2.5-0.5B-Instruct in the terminal
pixi run serve                    # OpenAI compatible server on http://127.0.0.1:8000
```

With the server running:

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "What is a KV cache?"}], "max_tokens": 64, "stream": true}'
```

Any OpenAI client works with `base_url="http://127.0.0.1:8000/v1"`. Server options include `--model` (a GPT-2, Llama or Qwen2 model from Hugging Face with head size 64 or 128), `--weight-bits 8` or `4`, `--int8-kv` and `--speculative ngram`.

## Run it yourself

You need Linux, an NVIDIA GPU (Turing or newer), the CUDA toolkit at `/usr/local/cuda` and [Pixi](https://pixi.sh). Pixi installs everything else.

```bash
pixi install --locked
pixi run test                     # builds the kernels the first time (a few minutes), then runs the tests
pixi run bench-kernels            # each kernel against PyTorch
pixi run bench-engine             # GPT-2 end to end
pixi run bench-models             # Qwen2.5 and engine features (add --model for others)
pixi run python bench/quant_accuracy.py --model gpt2
pixi run python bench/ncu_summary.py    # needs Nsight Compute
```

Models download from Hugging Face the first time they are used.

## More docs

- [How the engine works](docs/engine.md)
- [The kernels and what I changed in each](docs/kernels.md)
- [All benchmarks](docs/benchmarks.md)
- [Accuracy of int8 and int4](docs/accuracy.md)
- [What went wrong](docs/what-went-wrong.md)
- [Tests](docs/tests.md)
- [Similar projects I compared against](docs/related-work.md)

## Limits

It runs on one GPU, so there is no tensor parallelism. Turing has no FP8 or FP4, and mixture of experts models do not fit in 8 GB. There is no LoRA, beam search or JSON constrained output. Speculative decoding only guesses from n-grams and only for greedy requests.

## How it was made

I wrote the code myself: the kernels, the engine and the server. I used AI to write the README and the docs and to help test it, which is why the write-up looks this polished.

## License

MIT, see [LICENSE](LICENSE). Model weights come from Hugging Face under their own licenses.
