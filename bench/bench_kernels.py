"""Times each custom kernel against the stock PyTorch way of doing the same thing,
at GPT-2 small shapes in fp16. Prints markdown tables.

For the memory bound kernels the table also shows effective bandwidth: the
bytes the op has to read and write at least once, divided by the time.
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from timing import cuda_time_ms, print_table  # noqa: E402
from manuinfer import ops  # noqa: E402
from manuinfer import reference as ref  # noqa: E402

DT = torch.float16
BYTES = 2


def gbps(nbytes, ms):
    return f"{nbytes / ms / 1e6:.0f}"


def row(name, nbytes, t_torch, t_v1, t_ours):
    """t_v1 is the first version of our kernel (None if there is only one)."""
    return [name, f"{t_torch * 1000:.1f}", f"{t_v1 * 1000:.1f}" if t_v1 else "-", f"{t_ours * 1000:.1f}",
            f"{t_torch / t_ours:.2f}x", gbps(nbytes, t_torch), gbps(nbytes, t_ours)]


def memory_bound():
    rows = []
    R, C = 4096, 768
    x = torch.randn(R, C, device="cuda", dtype=DT)
    res = torch.randn(R, C, device="cuda", dtype=DT)
    w, b = torch.randn(C, device="cuda", dtype=DT), torch.randn(C, device="cuda", dtype=DT)

    t1 = cuda_time_ms(lambda: ops.layernorm(x, w, b, impl=2))
    t0 = cuda_time_ms(lambda: ops.layernorm(x, w, b, impl=1))
    t2 = cuda_time_ms(lambda: F.layer_norm(x, (C,), w, b))
    rows.append(row(f"layernorm {R}x{C}", 2 * R * C * BYTES, t2, t0, t1))

    r1, r2 = res.clone(), res.clone()
    t1 = cuda_time_ms(lambda: ops.fused_add_layernorm(x, r1, w, b, impl=2))
    t0 = cuda_time_ms(lambda: ops.fused_add_layernorm(x, r1, w, b, impl=1))

    def unfused():
        r2.add_(x)
        return F.layer_norm(r2, (C,), w, b)

    t2 = cuda_time_ms(unfused)
    # read x and residual, write residual and y
    rows.append(row(f"add + layernorm {R}x{C}", 4 * R * C * BYTES, t2, t0, t1))

    N = 3072
    h = torch.randn(R, N, device="cuda", dtype=DT)
    bb = torch.randn(N, device="cuda", dtype=DT)
    t1 = cuda_time_ms(lambda: ops.bias_gelu(h, bb))
    t2 = cuda_time_ms(lambda: F.gelu(h + bb, approximate="tanh"))
    rows.append(row(f"bias + gelu {R}x{N}", 2 * R * N * BYTES, t2, None, t1))

    S = torch.randn(R, 1024, device="cuda", dtype=DT)
    t1 = cuda_time_ms(lambda: ops.softmax(S, 1.0, impl=2))
    t0 = cuda_time_ms(lambda: ops.softmax(S, 1.0, impl=1))
    t2 = cuda_time_ms(lambda: torch.softmax(S, dim=-1))
    rows.append(row(f"softmax {R}x1024", 2 * R * 1024 * BYTES, t2, t0, t1))

    print("Memory bound kernels (fp16). Times in microseconds, bandwidth in GB/s.\n")
    print_table(["op", "PyTorch us", "ours v1 us", "ours us", "speedup", "PyTorch GB/s", "ours GB/s"], rows)


def attention():
    rows = []
    for B, H, T, D in [(1, 12, 256, 64), (1, 12, 1024, 64), (8, 12, 512, 64)]:
        q, k, v = (torch.randn(B, H, T, D, device="cuda", dtype=DT) for _ in range(3))
        t_v1 = cuda_time_ms(lambda: ops.flash_attn(q, k, v, True, impl=1))
        t_ours = cuda_time_ms(lambda: ops.flash_attn(q, k, v, True, impl=2))
        t_naive = cuda_time_ms(lambda: ref.naive_attention(q, k, v, True))
        t_sdpa = cuda_time_ms(lambda: ref.sdpa_attention(q, k, v, True))
        rows.append([f"B={B} H={H} T={T} D={D}", f"{t_naive:.3f}", f"{t_sdpa:.3f}", f"{t_v1:.3f}",
                     f"{t_ours:.3f}", f"{t_naive / t_ours:.2f}x", f"{t_sdpa / t_ours:.2f}x"])
    print("Prefill attention, causal, fp16. Times in ms.\n")
    print("ours v1 = FP32 cores (impl 1), ours = tensor cores (impl 2).\n")
    print_table(["shape", "naive PyTorch", "PyTorch SDPA", "ours v1", "ours", "vs naive", "vs SDPA"], rows)


def paged():
    rows = []
    H, D, bs = 12, 64, 16
    for S, ctx in [(1, 512), (16, 256), (64, 512), (64, 1024)]:
        nb = (ctx + bs - 1) // bs
        kc = torch.randn(S * nb + 1, H, bs, D, device="cuda", dtype=DT)
        vc = torch.randn_like(kc)
        tables = (torch.randperm(S * nb, device="cuda") + 1).view(S, nb).int()
        lens = torch.full((S,), ctx, dtype=torch.int32, device="cuda")
        q = torch.randn(S, H, D, device="cuda", dtype=DT)
        t = {i: cuda_time_ms(lambda: ops.paged_attention(q, kc, vc, tables, lens, 1024, impl=i))
             for i in (0, 1, 2, 3)}
        t_ref = cuda_time_ms(lambda: ref.paged_attention_batched(q, kc, vc, tables, lens))
        kv_bytes = 2 * S * ctx * H * D * BYTES
        rows.append([f"seqs={S} ctx={ctx}", f"{t_ref * 1000:.1f}", f"{t[1] * 1000:.1f}", f"{t[2] * 1000:.1f}",
                     f"{t[3] * 1000:.1f}", f"{t[0] * 1000:.1f}", f"{t_ref / t[0]:.2f}x", gbps(kv_bytes, t[0])])
    print("Decode attention over a paged KV cache, fp16. Times in microseconds.\n")
    print("Baseline: gather the blocks with indexing, then SDPA with a mask.\n")
    print("impl 1 = simple, 2 = vectorized, 3 = vectorized + split context, auto = what the engine uses.\n")
    print_table(["batch", "PyTorch us", "impl 1", "impl 2", "impl 3", "auto", "auto vs PyTorch", "auto KV GB/s"],
                rows)


def small_batch_linear():
    """Linear layers at GPT-2 small shapes with 1 row (batch size 1 decoding)."""
    rows = []
    for name, K, N in [("GPT-2 qkv 768x2304", 768, 2304), ("GPT-2 mlp down 3072x768", 3072, 768),
                       ("GPT-2 lm head 768x50257", 768, 50257), ("TinyLlama qkv 2048x2560", 2048, 2560),
                       ("TinyLlama gate+up 2048x11264", 2048, 11264), ("TinyLlama down 5632x2048", 5632, 2048)]:
        x = torch.randn(1, K, device="cuda", dtype=DT)
        w = torch.randn(K, N, device="cuda", dtype=DT) * 0.05  # [in, out], y = x @ w
        w_rows = w.t().contiguous()
        wq, scale = ops.quantize_weight(w)
        w4, s4 = ops.quantize_weight_int4(w, 128)
        t_blas = cuda_time_ms(lambda: x @ w)
        t_rows = cuda_time_ms(lambda: ops.gemv_linear(x, w_rows))
        t_q = cuda_time_ms(lambda: ops.gemv_linear(x, wq, scale))
        t_4 = cuda_time_ms(lambda: ops.gemv_linear(x, w4, s4))
        rows.append([name, f"{t_blas * 1000:.1f}", f"{t_rows * 1000:.1f}", f"{t_q * 1000:.1f}", f"{t_4 * 1000:.1f}",
                     gbps(K * N * BYTES, t_rows), gbps(K * N, t_q), gbps(K * N // 2, t_4)])
    print("Linear layer with 1 row (decoding one sequence). Times in microseconds.\n")
    print("ours fp16 / int8 / int4 = gemv_linear with fp16 / int8 / int4 (groups of 128) weight rows.\n")
    print_table(["layer", "cuBLAS us", "ours fp16", "ours int8", "ours int4", "fp16 GB/s", "int8 GB/s", "int4 GB/s"],
                rows)


def fill_cache(S, ctx, Hkv, D, bs=16):
    nb = (ctx + bs - 1) // bs
    kc = torch.randn(S * nb + 1, Hkv, bs, D, device="cuda", dtype=DT)
    vc = torch.randn_like(kc)
    tables = (torch.randperm(S * nb, device="cuda") + 1).view(S, nb).int()
    return kc, vc, tables


def triton_vs_cuda():
    from manuinfer import triton_kernels as tk

    rows = []
    R = 4096
    for C in (896, 2048):
        x = torch.randn(R, C, device="cuda", dtype=DT)
        w = torch.randn(C, device="cuda", dtype=DT)
        t_t = cuda_time_ms(lambda: ref.rmsnorm(x, w))
        t_c = cuda_time_ms(lambda: ops.rmsnorm(x, w))
        t_tr = cuda_time_ms(lambda: tk.rmsnorm(x, w))
        rows.append([f"rmsnorm {R}x{C}", f"{t_t * 1000:.1f}", f"{t_tr * 1000:.1f}", f"{t_c * 1000:.1f}"])
    for S, ctx, H, Hkv, D in [(1, 1024, 14, 2, 64), (64, 512, 14, 2, 64), (64, 512, 32, 4, 64), (32, 1024, 12, 2, 128)]:
        kc, vc, tables = fill_cache(S, ctx, Hkv, D)
        lens = torch.full((S,), ctx, dtype=torch.int32, device="cuda")
        q = torch.randn(S, H, D, device="cuda", dtype=DT)
        t_t = cuda_time_ms(lambda: ref.paged_attention_batched(q, kc, vc, tables, lens))
        t_c = cuda_time_ms(lambda: ops.paged_attention(q, kc, vc, tables, lens, 4096))
        t_tr = cuda_time_ms(lambda: tk.paged_attention(q, kc, vc, tables, lens))
        rows.append([f"paged decode S={S} ctx={ctx} H={H}/{Hkv} D={D}", f"{t_t * 1000:.1f}", f"{t_tr * 1000:.1f}",
                     f"{t_c * 1000:.1f}"])
    print("Triton against hand written CUDA, fp16. Times in microseconds.\n")
    print("H=a/b means a query heads sharing b key/value heads (grouped query attention).\n")
    print_table(["kernel", "PyTorch", "Triton", "CUDA (ours)"], rows)


def extend():
    rows = []
    for B, T, H, Hkv, D in [(1, 1024, 14, 2, 64), (4, 512, 14, 2, 64), (1, 1024, 32, 4, 64), (2, 512, 12, 2, 128)]:
        q = torch.randn(B * T, H, D, device="cuda", dtype=DT)
        kc, vc, tables = fill_cache(B, T, Hkv, D)
        cu = torch.arange(0, (B + 1) * T, T, dtype=torch.int32, device="cuda")
        ctx = torch.full((B,), T, dtype=torch.int32, device="cuda")
        qs = q.view(B, T, H, D).transpose(1, 2)
        k = torch.randn(B, Hkv, T, D, device="cuda", dtype=DT)
        v = torch.randn_like(k)
        t_sdpa = cuda_time_ms(lambda: torch.nn.functional.scaled_dot_product_attention(
            qs, k, v, is_causal=True, enable_gqa=Hkv != H))
        t_simt = cuda_time_ms(lambda: ops.extend_attention(q, kc, vc, tables, cu, ctx, T, impl=1))
        t_mma = cuda_time_ms(lambda: ops.extend_attention(q, kc, vc, tables, cu, ctx, T, impl=2))
        rows.append([f"B={B} T={T} H={H}/{Hkv} D={D}", f"{t_sdpa:.3f}", f"{t_simt:.3f}", f"{t_mma:.3f}",
                     f"{t_sdpa / t_mma:.2f}x"])
    print("Prefill attention reading keys and values from the paged cache (extend_attention), causal, fp16.\n")
    print("PyTorch SDPA gets contiguous K and V, so it does not pay for the block table. Times in ms.\n")
    print_table(["shape", "PyTorch SDPA", "ours FP32 cores", "ours tensor cores", "vs SDPA"], rows)


if __name__ == "__main__":
    print(f"GPU: {torch.cuda.get_device_name()}, PyTorch {torch.__version__}, CUDA {torch.version.cuda}\n")
    which = sys.argv[1:] or ["memory", "attention", "paged", "linear", "extend", "triton"]
    for name, fn in [("memory", memory_bound), ("attention", attention), ("paged", paged),
                     ("linear", small_batch_linear), ("extend", extend), ("triton", triton_vs_cuda)]:
        if name in which:
            fn()
