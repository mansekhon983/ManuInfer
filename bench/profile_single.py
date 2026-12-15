"""One request, batch size 1, for Nsight Systems.

nsys profile -t cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi -o single \
    python bench/profile_single.py
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_engine import make_workload, run_engine  # noqa: E402
from manuinfer.engine import Engine  # noqa: E402
from manuinfer.model import GPT2  # noqa: E402


def main():
    model = GPT2.from_pretrained("gpt2", dtype=torch.float16)
    eng = Engine(model, num_blocks=256, max_batch=8, cuda_graphs=True)
    one = make_workload(1, 2, (128, 128), (256, 256))
    run_engine(eng, one)
    torch.cuda.cudart().cudaProfilerStart()
    t = run_engine(eng, one)
    torch.cuda.cudart().cudaProfilerStop()
    print(f"{1000 * t / 256:.2f} ms per token")


if __name__ == "__main__":
    main()
