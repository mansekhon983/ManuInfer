"""GFLOP/s of each SGEMM version against cuBLAS (torch.matmul), fp32."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from timing import cuda_time_ms, print_table  # noqa: E402
from manuinfer import ops  # noqa: E402

NAMES = ["0 naive", "1 coalesced", "2 shared memory", "3 1d register tiling", "4 2d register tiling"]


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    sizes = [1024, 2048, 4096]
    results = {}
    for n in sizes:
        a = torch.randn(n, n, device="cuda")
        b = torch.randn(n, n, device="cuda")
        flops = 2 * n ** 3
        t = cuda_time_ms(lambda: a @ b)
        results[("cuBLAS", n)] = flops / t / 1e6
        for v in range(5):
            t = cuda_time_ms(lambda: ops.sgemm(a, b, v), warmup=2)
            results[(NAMES[v], n)] = flops / t / 1e6

    rows = []
    for name in NAMES + ["cuBLAS"]:
        r = [name]
        for n in sizes:
            g = results[(name, n)]
            r.append(f"{g:.0f} ({100 * g / results[('cuBLAS', n)]:.0f}%)")
        rows.append(r)
    print(f"GPU: {torch.cuda.get_device_name()}\n")
    print("SGEMM, square N x N, fp32. GFLOP/s (percent of cuBLAS).\n")
    print_table(["kernel"] + [f"N={n}" for n in sizes], rows)


if __name__ == "__main__":
    main()
