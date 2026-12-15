# Tests

```
pixi run test
444 passed, 37 skipped
```

- `tests/test_kernels.py`, `tests/test_llama_kernels.py`: every kernel and every version against PyTorch, in fp32 and fp16, with odd sizes, strided inputs, packed prompts, shuffled block tables, grouped query heads, head dim 128, padding rows, and int8 / int4 caches and weights. The skipped cases are version and shape pairs a kernel does not support, like the tensor core path with fp32.
- `tests/test_model.py`, `tests/test_llama_model.py`: real GPT-2, Qwen2.5-0.5B and TinyLlama-1.1B weights. Logits and greedy output match Hugging Face; CUDA graphs, preemption, prefix caching, chunked prefill and speculative decoding all give exactly the same tokens as plain decoding; sampling with a seed is repeatable; stop tokens and stop strings end the output in the right place; streamed tokens add up to the final output.
- `tests/test_server.py`: starts the server with uvicorn and checks completions, chat, streaming, stop strings, concurrent requests and bad requests over HTTP.
- `tests/test_cpu.py`: the block manager, prefix cache bookkeeping, n-gram guessing and the detokenizer, with no GPU.
