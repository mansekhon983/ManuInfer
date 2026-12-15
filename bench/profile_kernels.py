"""Small driver for Nsight Compute. Runs each kernel a few times at GPT-2 shapes so
ncu can profile them. See bench/profile.sh."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from manuinfer import ops  # noqa: E402


def main():
    DT = torch.float16
    R, C = 4096, 768
    x = torch.randn(R, C, device="cuda", dtype=DT)
    res = torch.randn(R, C, device="cuda", dtype=DT)
    w, b = torch.randn(C, device="cuda", dtype=DT), torch.randn(C, device="cuda", dtype=DT)
    h = torch.randn(R, 3072, device="cuda", dtype=DT)
    bb = torch.randn(3072, device="cuda", dtype=DT)
    s = torch.randn(R, 1024, device="cuda", dtype=DT)
    q, k, v = (torch.randn(1, 12, 1024, 64, device="cuda", dtype=DT) for _ in range(3))
    S, ctx, bs = 64, 512, 16
    nb = ctx // bs
    kc = torch.randn(S * nb + 1, 12, bs, 64, device="cuda", dtype=DT)
    vc = torch.randn_like(kc)
    tables = (torch.randperm(S * nb, device="cuda") + 1).view(S, nb).int()
    lens = torch.full((S,), ctx, dtype=torch.int32, device="cuda")
    qd = torch.randn(S, 12, 64, device="cuda", dtype=DT)
    a32, b32 = torch.randn(2048, 2048, device="cuda"), torch.randn(2048, 2048, device="cuda")
    x1 = torch.randn(1, 768, device="cuda", dtype=DT)
    # Llama style kernels at Qwen2.5-0.5B / TinyLlama shapes
    xr = torch.randn(4096, 896, device="cuda", dtype=DT)
    wr = torch.randn(896, device="cuda", dtype=DT)
    w4, s4 = ops.quantize_weight_int4(torch.randn(2048, 11264, device="cuda", dtype=DT) * 0.05, 128)
    x2k = torch.randn(1, 2048, device="cuda", dtype=DT)
    kcg = torch.randn(S * nb + 1, 2, bs, 64, device="cuda", dtype=DT)
    vcg = torch.randn_like(kcg)
    qg = torch.randn(S, 14, 64, device="cuda", dtype=DT)
    qx = torch.randn(1024, 14, 64, device="cuda", dtype=DT)
    tab1 = (torch.arange(64, device="cuda") + 1).int()[None]
    cu1 = torch.tensor([0, 1024], dtype=torch.int32, device="cuda")
    ctx1 = torch.tensor([1024], dtype=torch.int32, device="cuda")
    wte = torch.randn(50257, 768, device="cuda", dtype=DT) * 0.05
    wq, wscale = ops.quantize_weight(torch.randn(768, 3072, device="cuda", dtype=DT) * 0.05)

    for _ in range(2):
        for impl in (1, 2):
            ops.layernorm(x, w, b, impl=impl)
            ops.softmax(s, 1.0, impl=impl)
            ops.flash_attn(q, k, v, True, impl=impl)
        ops.fused_add_layernorm(x, res, w, b)
        ops.bias_gelu(h, bb)
        for impl in (1, 2, 3):
            ops.paged_attention(qd, kc, vc, tables, lens, 1024, impl=impl)
        for variant in range(5):
            ops.sgemm(a32, b32, variant)
        ops.gemv_linear(x1, wte)
        ops.rmsnorm(xr, wr)
        ops.gemv_linear(x2k, w4, s4)
        ops.paged_attention(qg, kcg, vcg, tables, lens, 1024, impl=2)
        ops.extend_attention(qx, kcg, vcg, tab1, cu1, ctx1, 1024, impl=2)
        ops.gemv_linear(x1, wq, wscale)
        torch.mm(a32, b32)
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
