# Accuracy of the int8 and int4 options

Made with `python bench/quant_accuracy.py --model gpt2` (and the same for `Qwen/Qwen2.5-0.5B-Instruct` and `TinyLlama/TinyLlama-1.1B-Chat-v1.0`).

16 prompts, 128 greedy tokens each, in batches of up to 8 so the small batch (quantized weight) path is used. The reference is stock PyTorch in fp16.

Comparing the generated text mostly measures noise: once one token changes, the rest of the text goes another way. Even our fp16 kernels give identical text for only 9 of 16 GPT-2 prompts, just because they add numbers in a different order. So the main test feeds the reference text through each setup one token at a time (teacher forcing) and measures how often the top token is the next token of that text (top 1 match), and the perplexity:

| top 1 match (perplexity) | GPT-2 | Qwen2.5-0.5B | TinyLlama-1.1B |
|---|---|---|---|
| stock PyTorch, fp16 | 99.56% (1.8084) | 99.80% (1.6668) | 99.75% (1.7549) |
| our kernels, fp16 | 99.61% (1.8088) | 99.75% (1.6667) | 99.85% (1.7548) |
| int8 KV cache | 99.56% (1.8080) | 94.78% (1.7174) | 99.02% (1.7566) |
| int8 weights | 99.16% (1.8092) | 97.88% (1.6712) | 99.02% (1.7607) |
| int4 weights, groups of 128 | 92.62% (2.0263) | 79.58% (2.1988) | 87.80% (1.9613) |
| int4 weights, groups of 32 | 94.24% (1.8915) | 83.71% (1.9759) | 90.65% (1.8789) |
| int8 KV cache + int4 weights (32) | 94.14% (1.8903) | 81.55% (2.0892) | 90.50% (1.8802) |

What this shows:

- **int8 is safe for GPT-2 and TinyLlama**, within or close to the noise of fp16.
- **Qwen2.5-0.5B is sensitive.** Its int8 KV cache drops to 94.78%: a few key channels are very large, and with one scale per token and head they use up most of the 8 bit range. Its int8 weights drop to 97.88%.
- **int4 with plain rounding costs real accuracy** on all three models, and smaller groups only help a little. This is round to nearest with no calibration. Methods like AWQ and GPTQ choose the rounding with real activations and are what makes int4 usable in practice; they are not implemented here.

**The LM head stays fp16.** In the first int8 version on GPT-2 the LM head was quantized too, and the top 1 match was 93.26%. Simulating different choices showed that almost all of that error came from the LM head: quantizing every layer except it gave 99.11%, while even groups of 32 values with it included only reached 96.60%. The LM head picks the next token by comparing logits that are often very close, so small errors flip the winner. It still runs on the small batch kernel, which reads it faster than cuBLAS.
