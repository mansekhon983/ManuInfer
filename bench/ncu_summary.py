"""Profiles every kernel in profile_kernels.py with Nsight Compute and prints one
row per kernel version: duration, DRAM throughput, SM throughput, tensor pipe use
and achieved occupancy (all as percent of peak).

Needs ncu on the PATH and access to GPU performance counters.
Usage: python bench/ncu_summary.py
"""

import csv
import io
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
METRICS = {
    "gpu__time_duration.sum": "time us",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed": "DRAM %",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": "SM %",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active": "tensor %",
    "sm__warps_active.avg.pct_of_peak_sustained_active": "occupancy %",
}

# kernel name prefix in ncu output, and the label used in the table
LABELS = [
    ("layernorm_block_kernel<half,0>", "layernorm v1 (block per row)"),
    ("layernorm_warp_kernel<half,8,8,0>", "layernorm v2 (warp per row)"),
    ("layernorm_warp_kernel<half,8,8,1>", "add + layernorm (warp per row)"),
    ("softmax_block_kernel", "softmax v1 (block per row)"),
    ("softmax_warp_kernel", "softmax v2 (warp per row)"),
    ("bias_gelu_vec_kernel", "bias + gelu"),
    ("flash_fwd_kernel", "flash attention v1 (FP32 cores)"),
    ("flash_fwd_mma_kernel", "flash attention v2 (tensor cores)"),
    ("paged_attn_kernel", "paged attention v1"),
    ("paged_attn_v2_kernel", "paged attention v2 / v3 partitions"),
    ("paged_attn_reduce_kernel", "paged attention v3 merge"),
    ("sgemm_naive", "sgemm 0 naive"),
    ("sgemm_coalesced", "sgemm 1 coalesced"),
    ("sgemm_smem", "sgemm 2 shared memory"),
    ("sgemm_1d_tiling", "sgemm 3 1d tiling"),
    ("sgemm_2d_tiling", "sgemm 4 2d tiling"),
    ("gemv_rows_kernel<half,half", "gemv, fp16 rows (lm head, 1 row)"),
    ("gemv_rows_kernel<half,signedchar", "gemv, int8 rows (mlp up, 1 row)"),
    ("gemv_int4_kernel", "gemv, int4 rows (TinyLlama gate+up, 1 row)"),
    ("rmsnorm_kernel", "rmsnorm (warp per row, Qwen 896 wide)"),
    ("extend_attn_mma_kernel", "extend attention (tensor cores, paged, GQA 14/2)"),
]


def label_for(name):
    # ncu prints bools as 0/1 and the half type in a few ways, so normalize first
    clean = name.replace(" ", "").replace("c10::Half", "half").replace("__half", "half").replace("Half", "half")
    clean = clean.replace("false", "0").replace("true", "1")
    for prefix, label in LABELS:
        if prefix in clean:
            return label
    return None


def main():
    cmd = ["ncu", "--csv", "--page", "raw", "--metrics", ",".join(METRICS), sys.executable,
           str(HERE / "profile_kernels.py")]
    out = subprocess.run(cmd, capture_output=True, text=True)
    text = out.stdout[out.stdout.find('"ID"'):]
    if not text:
        print(out.stdout[-2000:], out.stderr[-2000:])
        sys.exit(1)
    reader = csv.DictReader(io.StringIO(text))
    rows = {}
    for r in reader:
        label = label_for(r.get("Kernel Name", ""))
        if label is None or not r["ID"].isdigit():
            continue
        grid = r.get("Grid Size", "").replace(" ", "")
        if label.startswith("paged attention v2") and grid.startswith("(14,"):
            label = "paged attention v2, GQA 14/2 (Qwen shape)"
        elif label.startswith("paged attention v2") and grid.endswith(",1)"):
            label = "paged attention v2 (vectorized)"
        elif label.startswith("paged attention v2"):
            label = "paged attention v3 partitions"
        vals = []
        for m in METRICS:
            v = r.get(m, "").replace(",", "")
            try:
                f = float(v)
                vals.append(f"{f / 1000:.1f}" if m == "gpu__time_duration.sum" else f"{f:.0f}")
            except ValueError:
                vals.append("-")
        rows[label] = vals  # keep the last run of each kernel

    order = [lbl for _, lbl in LABELS]
    order.insert(order.index("paged attention v2 / v3 partitions"), "paged attention v2 (vectorized)")
    order.insert(order.index("paged attention v2 / v3 partitions"), "paged attention v3 partitions")
    order.insert(order.index("paged attention v2 / v3 partitions"), "paged attention v2, GQA 14/2 (Qwen shape)")
    order.remove("paged attention v2 / v3 partitions")

    sys.path.insert(0, str(HERE))
    from timing import print_table

    table = [[lbl] + rows[lbl] for lbl in order if lbl in rows]
    print("Nsight Compute, RTX 2070, GPT-2 shapes (see profile_kernels.py). Percent of peak.\n")
    print_table(["kernel"] + list(METRICS.values()), table)


if __name__ == "__main__":
    main()
