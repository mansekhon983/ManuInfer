# Similar projects I compared against

In December 2026 I searched GitHub for projects like this one by name (tinyinfer, which was this project's first name, mini-infer, nano-vllm, mini-vllm, tiny-vllm, mini-sglang, llm-inference-engine, paged-attention and a few more). 291 of the results were LLM inference engines or kernel projects, and 252 of them had a README with real content. A script counted which features those READMEs mention. I then added the ones that made sense for one 8 GB GPU.

| feature | READMEs that mention it | in ManuInfer |
|---|---:|---|
| Qwen models | 131 | yes (Qwen2.5) |
| paged KV cache | 127 | yes |
| OpenAI-compatible HTTP server | 107 | yes |
| prefix caching | 101 | yes |
| streaming output | 92 | yes |
| FlashAttention style attention | 90 | yes, written from scratch |
| continuous batching | 90 | yes |
| RoPE / grouped query attention | 88 | yes |
| custom CUDA kernels | 88 | yes |
| chat interface | 88 | yes |
| Llama models | 79 | yes (TinyLlama) |
| CUDA graphs | 78 | yes |
| tensor parallel / multi-GPU | 75 | no, one GPU |
| int8 / int4 weights | 71 | yes |
| top-p / top-k sampling | 70 | yes |
| speculative decoding | 65 | yes, n-gram only |
| chunked prefill | 64 | yes |
| Triton kernels | 62 | two, to compare with CUDA |
| TTFT / TPOT latency numbers | 54 | yes |
| preemption | 45 | yes |
| mixture of experts | 36 | no, the small ones do not fit in 8 GB |
| FP8 / FP4 | 26 | no, Turing has no hardware for them |
| Nsight profiling | 26 | yes, for every kernel |
| int8 KV cache | 25 | yes |
| LoRA adapters | 15 | no |
| JSON / grammar constrained output | 13 | no |
| beam search | 8 | no |

The most starred ones, with their own descriptions:

- [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm): "Nano vLLM". Several of the other projects are built on it.
- [sgl-project/mini-sglang](https://github.com/sgl-project/mini-sglang): a compact implementation of SGLang.
- [skyzh/tiny-llm](https://github.com/skyzh/tiny-llm): learn LLM inference on Apple Silicon by building a tiny vLLM for Qwen.
- [jmaczan/tiny-vllm](https://github.com/jmaczan/tiny-vllm): a smaller version of vLLM in C++ and CUDA.

What I wanted ManuInfer to have on top of the common features: my own kernels for every attention path (prefill, paged extend and paged decode), the first slow version of each kernel kept next to the fast one, and Nsight Compute numbers that show why each change helped.
