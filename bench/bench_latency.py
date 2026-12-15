"""Throughput against latency.

Two experiments, both with our kernels, CUDA graphs and the int8 KV cache, and
the same cache memory (--num-blocks) for every run:

1. Batch size sweep. All requests are sent at once and the max batch size
   changes. A bigger batch gives more tokens per second in total, but every
   step does more work, so each request gets its tokens more slowly.

2. Load sweep. Requests arrive over time (random gaps, a Poisson process) at a
   fixed average rate, with the max batch fixed. This is closer to a real
   server. When the rate passes what the engine can handle, requests queue up
   and the time to the first token grows quickly.

Metrics for each request:
  TTFT  time to first token: from arrival to the first output token
  TPOT  time per output token after the first one:
        (finish time - first token time) / (output tokens - 1)
The tables show the median (p50) and the 99th percentile (p99) over requests.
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

from bench_engine import make_workload  # noqa: E402
from timing import print_table  # noqa: E402
from manuinfer.engine import Engine, SamplingParams  # noqa: E402
from manuinfer.model import GPT2  # noqa: E402


def run(engine, reqs, arrivals):
    """Replay the requests. arrivals[i] is the time in seconds (from the start)
    when request i arrives. Returns the finished sequences and the total time."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    i, ids = 0, []
    while i < len(reqs) or engine.has_work():
        now = time.perf_counter() - start
        while i < len(reqs) and arrivals[i] <= now:
            p, o = reqs[i]
            ids.append(engine.add_request(p, SamplingParams(max_new_tokens=o, ignore_eos=True),
                                          arrival_time=start + arrivals[i]))
            i += 1
        if engine.has_work():
            engine.step()
        elif i < len(reqs):
            time.sleep(max(0.0, arrivals[i] - (time.perf_counter() - start)))
    total = time.perf_counter() - start
    seqs = [engine.finished.pop(j) for j in ids]
    return seqs, total


def stats(seqs, total):
    ttft = np.array([s.t_first - s.t_arrival for s in seqs]) * 1000
    tpot = np.array([(s.t_done - s.t_first) / (s.num_generated - 1) for s in seqs]) * 1000
    n_out = sum(s.num_generated for s in seqs)
    return [f"{n_out / total:.0f}", f"{np.percentile(ttft, 50):.0f}", f"{np.percentile(ttft, 99):.0f}",
            f"{np.percentile(tpot, 50):.2f}", f"{np.percentile(tpot, 99):.2f}"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-blocks", type=int, default=6144)
    ap.add_argument("--batches", type=int, nargs="+", default=[8, 16, 32, 64, 128])
    ap.add_argument("--rates", type=float, nargs="+", default=[10, 20, 40, 60, 80, 100, 120, 160])
    ap.add_argument("--online-requests", type=int, default=512)
    ap.add_argument("--online-batch", type=int, default=128)
    ap.add_argument("--skip-batch-sweep", action="store_true")
    args = ap.parse_args()

    model = GPT2.from_pretrained("gpt2", dtype=torch.float16)
    head = ["tokens/s", "TTFT p50 ms", "TTFT p99 ms", "TPOT p50 ms", "TPOT p99 ms"]
    print(f"GPU: {torch.cuda.get_device_name()}. Our kernels + CUDA graphs + int8 KV cache, "
          f"{args.num_blocks} cache blocks of 16 tokens.\n")

    # 1. batch size sweep, everything sent at once
    reqs = make_workload(128, 0, (32, 512), (32, 256))
    warm = make_workload(8, 1, (16, 64), (8, 16))
    rows = []
    for mb in ([] if args.skip_batch_sweep else args.batches):
        eng = Engine(model, num_blocks=args.num_blocks, max_batch=mb, cuda_graphs=True, kv_dtype=torch.int8)
        run(eng, warm, [0.0] * len(warm))
        seqs, total = run(eng, reqs, [0.0] * len(reqs))
        rows.append([str(mb)] + stats(seqs, total) + [str(eng.num_preemptions)])
        print(f"  batch {mb} done", flush=True)
        del eng
        torch.cuda.empty_cache()
    if rows:
        print("\n1. Batch size sweep: 128 requests sent at once (prompt 32 to 512 tokens, output 32 to 256).")
        print("   TTFT here is mostly time spent waiting in the queue.\n")
        print_table(["max batch"] + head + ["preemptions"], rows)

    # 2. load sweep, requests arrive over time
    reqs = make_workload(args.online_requests, 3, (32, 512), (32, 256))
    rows = []
    eng = Engine(model, num_blocks=args.num_blocks, max_batch=args.online_batch, cuda_graphs=True,
                 kv_dtype=torch.int8)
    run(eng, warm, [0.0] * len(warm))
    for rate in args.rates:
        rng = random.Random(4)
        t, arrivals = 0.0, []
        for _ in reqs:
            t += rng.expovariate(rate)
            arrivals.append(t)
        seqs, total = run(eng, reqs, arrivals)
        rows.append([f"{rate:g}"] + stats(seqs, total))
        print(f"  rate {rate:g} done", flush=True)
    print(f"\n2. Load sweep: {len(reqs)} requests arriving at random times, max batch {args.online_batch}.")
    print("   tokens/s is limited by the arrival rate until the engine cannot keep up.\n")
    print_table(["requests/s"] + head, rows)


if __name__ == "__main__":
    main()
