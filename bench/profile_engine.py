"""Runs the throughput workload from bench_engine.py once, for Nsight Systems.

nsys profile -t cuda,nvtx -o engine python bench/profile_engine.py
nsys stats -r nvtx_sum,cuda_gpu_kern_sum engine.nsys-rep
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_engine import make_workload, run_engine  # noqa: E402
from manuinfer.engine import Engine  # noqa: E402
from manuinfer.model import GPT2  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=128)
    ap.add_argument("--max-batch", type=int, default=64)
    ap.add_argument("--num-blocks", type=int, default=3072)
    ap.add_argument("--no-graphs", action="store_true")
    ap.add_argument("--stock", action="store_true", help="stock PyTorch ops instead of our kernels")
    ap.add_argument("--int8", action="store_true", help="int8 KV cache")
    args = ap.parse_args()
    model = GPT2.from_pretrained("gpt2", dtype=torch.float16, use_custom_kernels=not args.stock)
    eng = Engine(model, num_blocks=args.num_blocks, max_batch=args.max_batch, cuda_graphs=not args.no_graphs,
                 kv_dtype=torch.int8 if args.int8 else None)
    run_engine(eng, make_workload(8, 1, (16, 64), (8, 16)))
    reqs = make_workload(args.requests, 0, (32, 512), (32, 256))
    torch.cuda.cudart().cudaProfilerStart()
    t = run_engine(eng, reqs)
    torch.cuda.cudart().cudaProfilerStop()
    print(f"{sum(o for _, o in reqs) / t:.0f} output tokens/s")


if __name__ == "__main__":
    main()
