"""End to end serving benchmark on GPT-2 small, fp16.

Workload: many requests with random prompt lengths and random output lengths,
all sent at once (offline serving). EOS is ignored so every request produces
exactly the number of tokens it asked for.

Systems:
  HF static batching   transformers generate() on fixed batches, padded. Every
                       batch runs until its longest request is done.
  ManuInfer            this engine (paged KV cache + continuous batching), with
                       stock PyTorch ops or our kernels, with or without CUDA graphs.

Also measures single request latency (batch size 1).
"""

import argparse
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from timing import print_table  # noqa: E402
from manuinfer.engine import Engine, SamplingParams  # noqa: E402
from manuinfer.model import GPT2  # noqa: E402

PAD = 50256


def make_workload(n, seed, prompt_range, out_range):
    rng = random.Random(seed)
    reqs = []
    for _ in range(n):
        p = rng.randint(*prompt_range)
        o = rng.randint(*out_range)
        reqs.append(([rng.randrange(50000) for _ in range(p)], o))
    return reqs


def run_hf(hf, reqs, batch_size):
    """Static batching with left padding. Returns elapsed seconds."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(0, len(reqs), batch_size):
        batch = reqs[i:i + batch_size]
        L = max(len(p) for p, _ in batch)
        ids = torch.full((len(batch), L), PAD, dtype=torch.long)
        mask = torch.zeros((len(batch), L), dtype=torch.long)
        for j, (p, _) in enumerate(batch):
            ids[j, L - len(p):] = torch.tensor(p)
            mask[j, L - len(p):] = 1
        hf.generate(ids.cuda(), attention_mask=mask.cuda(), max_new_tokens=max(o for _, o in batch),
                    min_new_tokens=max(o for _, o in batch), do_sample=False, pad_token_id=PAD)
    torch.cuda.synchronize()
    return time.perf_counter() - t0


def run_engine(engine, reqs):
    for p, o in reqs:
        engine.add_request(p, SamplingParams(max_new_tokens=o, ignore_eos=True))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    while engine.has_work():
        engine.step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    engine.finished.clear()
    return elapsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=128)
    ap.add_argument("--max-batch", type=int, default=64)
    ap.add_argument("--hf-batch", type=int, default=32)
    ap.add_argument("--num-blocks", type=int, default=3072)
    ap.add_argument("--skip-hf", action="store_true")
    ap.add_argument("--only-best", action="store_true", help="only the two fastest ManuInfer setups")
    args = ap.parse_args()

    torch.manual_seed(0)
    reqs = make_workload(args.requests, 0, (32, 512), (32, 256))
    warm = make_workload(8, 1, (16, 64), (8, 16))
    total_out = sum(o for _, o in reqs)
    print(f"GPU: {torch.cuda.get_device_name()}, PyTorch {torch.__version__}")
    print(f"max batch {args.max_batch}, {args.num_blocks} cache blocks of 16 tokens")
    print(f"Workload: {len(reqs)} requests, prompt 32 to 512 tokens, output 32 to 256 tokens, "
          f"{total_out} output tokens in total.\n")

    custom = GPT2.from_pretrained("gpt2", dtype=torch.float16, use_custom_kernels=True)
    stock = GPT2.from_pretrained("gpt2", dtype=torch.float16, use_custom_kernels=False)
    custom_w8 = GPT2.from_pretrained("gpt2", dtype=torch.float16).enable_int8_weights()

    rows, single = [], []
    hf_time = None
    if not args.skip_hf:
        from transformers import GPT2LMHeadModel

        hf = GPT2LMHeadModel.from_pretrained("gpt2", dtype=torch.float16).cuda().eval()
        run_hf(hf, warm, args.hf_batch)
        hf_time = run_hf(hf, reqs, args.hf_batch)
        rows.append([f"HF transformers, static batches of {args.hf_batch}", f"{hf_time:.2f}",
                     f"{total_out / hf_time:.0f}", "1.00x"])
        one = make_workload(1, 2, (128, 128), (256, 256))
        run_hf(hf, one, 1)
        t = run_hf(hf, one, 1)
        single.append(["HF transformers", f"{1000 * t / 256:.2f}", f"{256 / t:.0f}"])
        del hf
        torch.cuda.empty_cache()

    configs = [
        ("ManuInfer, stock PyTorch ops", stock, False, None),
        ("ManuInfer, stock PyTorch ops + CUDA graphs", stock, True, None),
        ("ManuInfer, our kernels", custom, False, None),
        ("ManuInfer, our kernels + CUDA graphs", custom, True, None),
        ("ManuInfer, our kernels + CUDA graphs + int8 KV", custom, True, torch.int8),
        ("ManuInfer, our kernels + CUDA graphs + int8 KV + int8 weights", custom_w8, True, torch.int8),
    ]
    if args.only_best:
        configs = configs[-3:]
    for name, model, graphs, kv_dtype in configs:
        eng = Engine(model, num_blocks=args.num_blocks, max_batch=args.max_batch, cuda_graphs=graphs,
                     kv_dtype=kv_dtype)
        run_engine(eng, warm)
        t = run_engine(eng, reqs)
        speed = f"{hf_time / t:.2f}x" if hf_time else "-"
        rows.append([name, f"{t:.2f}", f"{total_out / t:.0f}", speed])
        print(f"  {name}: {total_out / t:.0f} tokens/s, {eng.num_preemptions} preemptions", flush=True)

        one = make_workload(1, 2, (128, 128), (256, 256))
        run_engine(eng, one)
        t1 = run_engine(eng, one)
        single.append([name, f"{1000 * t1 / 256:.2f}", f"{256 / t1:.0f}"])
        del eng
        torch.cuda.empty_cache()

    print("Throughput (offline, all requests sent at once):\n")
    print_table(["system", "time s", "output tokens/s", "vs HF"], rows)
    print("Single request latency (prompt 128 tokens, 256 new tokens, batch size 1):\n")
    print_table(["system", "ms per token", "tokens/s"], single)


if __name__ == "__main__":
    main()
