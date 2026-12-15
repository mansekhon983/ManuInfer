"""Benchmarks for the Llama style models (Qwen2.5, TinyLlama) and for the engine
features: prefix caching, chunked prefill and speculative decoding.

    python bench/bench_models.py --model Qwen/Qwen2.5-0.5B-Instruct
    python bench/bench_models.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --only throughput latency

Sections (all fp16, our kernels with CUDA graphs unless a row says otherwise):
  throughput  128 requests at once, prompts 32 to 512 tokens, outputs 32 to 256,
              against Hugging Face generate() on static batches
  latency     one request (prompt 128, 256 new tokens) with fp16 / int8 / int4 weights
  prefix      64 requests that share a long system prompt, with and without prefix caching
  chunked     short requests decoding while long prompts arrive, with and without chunked prefill
  spec        n-gram speculative decoding on a copy task and on open ended text
"""

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from timing import print_table  # noqa: E402
from manuinfer.engine import Engine, SamplingParams  # noqa: E402
from manuinfer.server import load  # noqa: E402

PARAGRAPH = (
    "Paged attention stores the key and value cache in fixed size blocks, the way an operating system stores "
    "memory in pages. Each sequence keeps a table of its blocks, so it only uses memory for the tokens it "
    "really has, and finished sequences give their blocks back right away. Continuous batching rebuilds the "
    "batch at every step, so a new request can start as soon as there is room instead of waiting for the "
    "whole batch to finish. Together these two ideas let one GPU serve many requests at once."
)


def workload(n, seed, prompt_range, out_range, vocab):
    rng = random.Random(seed)
    hi = min(vocab, 30000)
    return [([rng.randrange(100, hi) for _ in range(rng.randint(*prompt_range))], rng.randint(*out_range))
            for _ in range(n)]


def run(engine, reqs, arrivals=None):
    """Run requests (arriving at the given times, or all at once). Returns
    (elapsed seconds, {seq_id: [time of each output token]})."""
    arrivals = arrivals or [0.0] * len(reqs)
    times = {}
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    i = 0
    while i < len(reqs) or engine.has_work():
        now = time.perf_counter() - t0
        while i < len(reqs) and arrivals[i] <= now:
            p, o = reqs[i]
            sid = engine.add_request(p, SamplingParams(max_new_tokens=o, ignore_eos=True),
                                     arrival_time=t0 + arrivals[i])
            times[sid] = []
            i += 1
        if engine.has_work():
            for out in engine.step():
                stamp = time.perf_counter()
                times[out.seq_id] += [stamp] * len(out.new_tokens)
        elif i < len(reqs):
            time.sleep(max(0.0, arrivals[i] - (time.perf_counter() - t0)))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return elapsed, times


def hf_model(name):
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).cuda().eval()
    eos = hf.generation_config.eos_token_id
    return hf, (eos[0] if isinstance(eos, list) else eos)


def hf_generate(hf, pad, reqs, batch_size):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(0, len(reqs), batch_size):
        batch = reqs[i:i + batch_size]
        L = max(len(p) for p, _ in batch)
        ids = torch.full((len(batch), L), pad, dtype=torch.long)
        mask = torch.zeros((len(batch), L), dtype=torch.long)
        for j, (p, _) in enumerate(batch):
            ids[j, L - len(p):] = torch.tensor(p)
            mask[j, L - len(p):] = 1
        n = max(o for _, o in batch)
        hf.generate(ids.cuda(), attention_mask=mask.cuda(), max_new_tokens=n, min_new_tokens=n, do_sample=False,
                    repetition_penalty=1.0, pad_token_id=pad)
    torch.cuda.synchronize()
    return time.perf_counter() - t0


def section_throughput(args, model, stock, vocab):
    reqs = workload(128, 0, (32, 512), (32, 256), vocab)
    warm = workload(8, 1, (16, 64), (8, 16), vocab)
    total = sum(o for _, o in reqs)
    rows = []
    hf_t = None
    if not args.skip_hf:
        hf, pad = hf_model(args.model)
        hf_generate(hf, pad, warm, 8)
        hf_t = hf_generate(hf, pad, reqs, 32)
        rows.append(["HF transformers, static batches of 32", f"{hf_t:.2f}", f"{total / hf_t:.0f}", "1.00x"])
        del hf
        torch.cuda.empty_cache()
    for name, m, graphs, kv in [("ManuInfer, stock PyTorch ops", stock, False, None),
                                ("ManuInfer, our kernels + CUDA graphs", model, True, None),
                                ("ManuInfer, our kernels + CUDA graphs + int8 KV", model, True, torch.int8)]:
        eng = Engine(m, num_blocks=args.num_blocks, max_batch=64, cuda_graphs=graphs, kv_dtype=kv)
        run(eng, warm)
        t, _ = run(eng, reqs)
        rows.append([name, f"{t:.2f}", f"{total / t:.0f}", f"{hf_t / t:.2f}x" if hf_t else "-"])
        del eng
        torch.cuda.empty_cache()
    print(f"Throughput: 128 requests at once, prompts 32 to 512 tokens, outputs 32 to 256 ({total} tokens), "
          f"up to 64 running.\n")
    print_table(["system", "time s", "output tokens/s", "vs HF"], rows)


def section_latency(args, model, vocab):
    one = workload(1, 2, (128, 128), (256, 256), vocab)
    rows = []
    if not args.skip_hf:
        hf, pad = hf_model(args.model)
        hf_generate(hf, pad, one, 1)
        t = hf_generate(hf, pad, one, 1)
        rows.append(["HF transformers", f"{1000 * t / 256:.2f}", f"{256 / t:.0f}"])
        del hf
        torch.cuda.empty_cache()
    for name, bits, group in [("ManuInfer, fp16 weights", 16, None), ("ManuInfer, int8 weights", 8, None),
                              ("ManuInfer, int4 weights, groups of 128", 4, 128),
                              ("ManuInfer, int4 weights, groups of 32", 4, 32)]:
        model.disable_quantized_weights()
        if bits != 16:
            model.enable_quantized_weights(bits, group)
        eng = Engine(model, num_blocks=256, max_batch=4, cuda_graphs=True)
        run(eng, one)
        t, _ = run(eng, one)
        rows.append([name, f"{1000 * t / 256:.2f}", f"{256 / t:.0f}"])
        del eng
    model.disable_quantized_weights()
    print("Single request: prompt 128 tokens, 256 new tokens, CUDA graphs.\n")
    print_table(["system", "ms per token", "tokens/s"], rows)


def section_prefix(args, model, tok):
    system = tok(" ".join([PARAGRAPH] * 6))["input_ids"]  # a long shared system prompt
    rng = random.Random(5)
    reqs = [(system + [rng.randrange(100, 20000) for _ in range(rng.randint(8, 32))], 32) for _ in range(64)]
    rows = []
    for name, cache in [("prefix caching off", False), ("prefix caching on", True)]:
        eng = Engine(model, num_blocks=args.num_blocks, max_batch=64, cuda_graphs=True, enable_prefix_caching=cache)
        run(eng, workload(4, 1, (16, 32), (4, 8), 20000))
        t, _ = run(eng, reqs)
        seqs = list(eng.finished.values())[-len(reqs):]
        ttft = np.array([s.t_first - s.t_arrival for s in seqs]) * 1000
        cached = sum(s.num_cached_prompt for s in seqs) / sum(s.prompt_len for s in seqs)
        rows.append([name, f"{t:.2f}", f"{np.median(ttft):.0f}", f"{np.percentile(ttft, 99):.0f}",
                     f"{100 * cached:.1f}%"])
        del eng
        torch.cuda.empty_cache()
    print(f"Prefix caching: 64 requests sent at once, each a {len(system)} token shared system prompt plus a short "
          f"question, 32 output tokens.\n")
    print_table(["setup", "time s", "TTFT p50 ms", "TTFT p99 ms", "prompt tokens from cache"], rows)


def section_chunked(args, model, vocab):
    short = workload(32, 7, (16, 64), (256, 256), vocab)
    long = workload(8, 8, (1500, 1800), (16, 16), vocab)
    reqs = short + long
    arrivals = [0.0] * len(short) + [0.3 + 0.15 * i for i in range(len(long))]
    rows = []
    for name, chunk, budget in [("chunked prefill off", False, 4096),
                                ("chunked prefill on, 512 tokens per step", True, 512)]:
        eng = Engine(model, num_blocks=args.num_blocks, max_batch=64, cuda_graphs=True, chunked_prefill=chunk,
                     max_num_batched_tokens=budget)
        run(eng, workload(4, 1, (16, 32), (4, 8), vocab))
        t, times = run(eng, reqs, arrivals)
        ids = sorted(times)[:len(short)]  # the short requests (added first)
        gaps = np.concatenate([np.diff(times[i]) for i in ids]) * 1000
        long_ids = sorted(times)[len(short):]
        seqs = [eng.finished[i] for i in long_ids]
        ttft = np.array([s.t_first - s.t_arrival for s in seqs]) * 1000
        rows.append([name, f"{np.median(gaps):.2f}", f"{np.percentile(gaps, 99):.1f}", f"{gaps.max():.1f}",
                     f"{np.median(ttft):.0f}"])
        del eng
        torch.cuda.empty_cache()
    print("Chunked prefill: 32 short requests decoding 256 tokens, while 8 prompts of 1500 to 1800 tokens arrive.\n"
          "Gaps are the time between two tokens of the same short request.\n")
    print_table(["setup", "gap p50 ms", "gap p99 ms", "gap max ms", "long prompt TTFT p50 ms"], rows)


def section_spec(args, model, tok):
    def chat(text):
        ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=True)
        return list(ids["input_ids"] if hasattr(ids, "keys") else ids)

    tasks = [("copy task", chat("Repeat the following text exactly, word for word:\n\n" + PARAGRAPH)),
             ("open ended", chat("Write a short story about a robot who learns to paint."))]
    rows = []
    for task, ids in tasks:
        for name, spec in [("plain decoding", None), ("n-gram speculation, 4 tokens", "ngram")]:
            eng = Engine(model, num_blocks=256, max_batch=4, cuda_graphs=True, speculative=spec, num_spec_tokens=4)
            run(eng, [(ids, 8)])
            eng.spec_proposed = eng.spec_accepted = 0
            t, _ = run(eng, [(ids, 128)])
            acc = f"{100 * eng.spec_accepted / eng.spec_proposed:.0f}%" if eng.spec_proposed else "-"
            rows.append([task, name, f"{1000 * t / 128:.2f}", acc])
            del eng
    print("Speculative decoding, one request, greedy, 128 new tokens.\n")
    print_table(["task", "setup", "ms per token", "guesses accepted"], rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--num-blocks", type=int, default=4096)
    ap.add_argument("--skip-hf", action="store_true")
    ap.add_argument("--only", nargs="*", default=["throughput", "latency", "prefix", "chunked", "spec"])
    args = ap.parse_args()

    import copy

    model, tok = load(args.model)
    stock = copy.copy(model)
    stock.custom = False
    if hasattr(stock, "small_batch_lm_head"):
        stock.small_batch_lm_head = False
    vocab = model.cfg.vocab_size
    print(f"GPU: {torch.cuda.get_device_name()}, PyTorch {torch.__version__}, model {args.model}\n")
    sections = {"throughput": lambda: section_throughput(args, model, stock, vocab),
                "latency": lambda: section_latency(args, model, vocab),
                "prefix": lambda: section_prefix(args, model, tok),
                "chunked": lambda: section_chunked(args, model, vocab),
                "spec": lambda: section_spec(args, model, tok)}
    for name in args.only:
        sections[name]()


if __name__ == "__main__":
    main()
