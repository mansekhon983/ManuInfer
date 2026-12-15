"""Kernels for Llama style models, and attention with grouped query heads,
head dim 128 and paged extend attention. Each one is checked against the
plain PyTorch version in manuinfer.reference."""

import pytest
import torch

from manuinfer import ops
from manuinfer import reference as ref

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

DTYPES = [torch.float32, torch.float16]
TOL = {torch.float32: dict(atol=1e-4, rtol=1e-4), torch.float16: dict(atol=2e-3, rtol=2e-3)}


def rand(*shape, dtype=torch.float32, scale=1.0):
    return (torch.randn(*shape, device="cuda") * scale).to(dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("C", [896, 2048, 1536, 64, 4096, 100])
@pytest.mark.parametrize("with_residual", [False, True])
def test_rmsnorm(dtype, C, with_residual):
    x = rand(37, C, dtype=dtype, scale=3.0)
    w = rand(C, dtype=dtype)
    if with_residual:
        r1 = rand(37, C, dtype=dtype, scale=5.0)
        r2 = r1.clone()
        y = ops.rmsnorm(x, w, 1e-6, r1)
        torch.testing.assert_close(r1, r2 + x, **TOL[dtype])
        torch.testing.assert_close(y, ref.rmsnorm(x, w, 1e-6, r2), **TOL[dtype])
    else:
        torch.testing.assert_close(ops.rmsnorm(x, w, 1e-6), ref.rmsnorm(x, w, 1e-6), **TOL[dtype])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("H,Hkv,D", [(14, 2, 64), (32, 4, 64), (12, 2, 128)])
def test_rope_on_fused_qkv(dtype, H, Hkv, D):
    N = 50
    qkv = rand(N, H + 2 * Hkv, D, dtype=dtype)
    pos = torch.randint(0, 4000, (N,), device="cuda")
    table = ref.rope_table(D, 4096, 1e6)
    expect = qkv.clone()
    ref.rope(expect[:, :H + Hkv], pos, table)
    ops.rope(qkv[:, :H + Hkv], pos, table)  # strided view: q and k heads only
    torch.testing.assert_close(qkv, expect, **TOL[dtype])
    assert torch.equal(qkv[:, H + Hkv:], expect[:, H + Hkv:])  # v untouched


def test_rope_table_matches_hf():
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding, Qwen2Config

    cfg = Qwen2Config(hidden_size=896, num_attention_heads=14, max_position_embeddings=4096,
                      rope_parameters={"rope_theta": 1e6, "rope_type": "default"})
    emb = Qwen2RotaryEmbedding(cfg).to("cuda")
    pos = torch.arange(100, device="cuda")[None]
    cos, sin = emb(torch.zeros(1, device="cuda"), pos)
    table = ref.rope_table(64, 4096, 1e6)
    torch.testing.assert_close(table[:100, :32], cos[0, :, :32], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(table[:100, 32:], sin[0, :, :32], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(5, 2 * 4864), (64, 2 * 5632), (3, 2 * 20)])
def test_silu_mul(dtype, shape):
    gu = rand(*shape, dtype=dtype, scale=3.0)
    torch.testing.assert_close(ops.silu_mul(gu), ref.silu_mul(gu), **TOL[dtype])


def fill_cache(lens, H_kv, D, bs, dtype, kv_dtype=None):
    """Random keys and values for each sequence written through reshape_and_cache,
    with a shuffled block order. Block 0 stays the scratch block."""
    kv_dtype = kv_dtype or dtype
    nb = [(n + bs - 1) // bs for n in lens]
    num_blocks = sum(nb) + 1
    perm = (torch.randperm(num_blocks - 1) + 1).tolist()
    tables = torch.zeros(len(lens), max(nb), dtype=torch.int32)
    slots, i = [], 0
    for s, (n, b) in enumerate(zip(lens, nb)):
        tables[s, :b] = torch.tensor(perm[i:i + b])
        i += b
        p = torch.arange(n)
        slots.append(tables[s].long()[p // bs] * bs + p % bs)
    slots = torch.cat(slots).cuda()
    k = rand(slots.numel(), H_kv, D, dtype=dtype, scale=2.0)
    v = rand(slots.numel(), H_kv, D, dtype=dtype)
    shape = (num_blocks, H_kv, bs, D)
    kc = torch.zeros(shape, dtype=kv_dtype, device="cuda")
    vc = torch.zeros_like(kc)
    scales = (None, None)
    if kv_dtype == torch.int8:
        scales = (torch.zeros(shape[:3], device="cuda"), torch.zeros(shape[:3], device="cuda"))
    ops.reshape_and_cache(k, v, kc, vc, slots, *scales)
    return kc, vc, scales, tables.cuda(), torch.tensor(lens, dtype=torch.int32, device="cuda")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("impl", [1, 2, 3])
@pytest.mark.parametrize("H,Hkv,D", [(14, 2, 64), (32, 4, 64), (12, 2, 128), (8, 8, 128)])
def test_paged_attention_gqa(dtype, impl, H, Hkv, D):
    lens = [1, 40, 300, 17]
    kc, vc, _, tables, ctx = fill_cache(lens, Hkv, D, 16, dtype)
    q = rand(len(lens), H, D, dtype=dtype)
    out = ops.paged_attention(q, kc, vc, tables, ctx, 1024, impl=impl)
    torch.testing.assert_close(out, ref.paged_attention(q, kc, vc, tables, ctx), **TOL[dtype])
    torch.testing.assert_close(ref.paged_attention_batched(q, kc, vc, tables, ctx),
                               ref.paged_attention(q, kc, vc, tables, ctx), **TOL[dtype])


@pytest.mark.parametrize("impl", [2, 3])
@pytest.mark.parametrize("H,Hkv,D", [(14, 2, 64), (12, 2, 128)])
def test_paged_attention_gqa_int8(impl, H, Hkv, D):
    lens = [5, 200]
    kc, vc, (ks, vs), tables, ctx = fill_cache(lens, Hkv, D, 16, torch.float16, torch.int8)
    q = rand(len(lens), H, D, dtype=torch.float16)
    out = ops.paged_attention(q, kc, vc, tables, ctx, 1024, impl=impl, k_scale=ks, v_scale=vs)
    kd, vd = ref.dequantize(kc, ks, torch.float16), ref.dequantize(vc, vs, torch.float16)
    torch.testing.assert_close(out, ref.paged_attention(q, kd, vd, tables, ctx), atol=2e-3, rtol=2e-3)


# (q_len, ctx) per sequence: pure prefill (q_len == ctx), chunked prefill and
# prefix hits (q_len < ctx), and speculative verification (a few new tokens).
EXTEND_CASES = [
    [(7, 7)],
    [(100, 100), (1, 1), (64, 64)],
    [(30, 130), (5, 5), (64, 200)],
    [(5, 333), (5, 17), (5, 64)],
    [(1, 50), (130, 400)],
]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("impl", [1, 2])
@pytest.mark.parametrize("H,Hkv,D", [(14, 2, 64), (12, 12, 64), (12, 2, 128)])
@pytest.mark.parametrize("case", EXTEND_CASES)
def test_extend_attention(dtype, impl, H, Hkv, D, case):
    if impl == 2 and dtype != torch.float16:
        pytest.skip("tensor core version is fp16 only")
    q_lens = [a for a, _ in case]
    ctxs = [b for _, b in case]
    kc, vc, _, tables, ctx = fill_cache(ctxs, Hkv, D, 16, dtype)
    cu = torch.tensor([0] + torch.tensor(q_lens).cumsum(0).tolist(), dtype=torch.int32, device="cuda")
    qkv = rand(sum(q_lens), H + 2 * Hkv, D, dtype=dtype)  # q as a strided view, like in the model
    q = qkv[:, :H]
    out = ops.extend_attention(q, kc, vc, tables, cu, ctx, max(q_lens), impl=impl)
    torch.testing.assert_close(out, ref.extend_attention(q, kc, vc, tables, cu, ctx), **TOL[dtype])


@pytest.mark.parametrize("impl", [1, 2])
@pytest.mark.parametrize("D", [64, 128])
def test_extend_attention_int8(impl, D):
    case = [(30, 130), (64, 64), (3, 300)]
    q_lens = [a for a, _ in case]
    kc, vc, (ks, vs), tables, ctx = fill_cache([b for _, b in case], 2, D, 16, torch.float16, torch.int8)
    cu = torch.tensor([0] + torch.tensor(q_lens).cumsum(0).tolist(), dtype=torch.int32, device="cuda")
    q = rand(sum(q_lens), 14, D, dtype=torch.float16)
    out = ops.extend_attention(q, kc, vc, tables, cu, ctx, max(q_lens), impl=impl, k_scale=ks, v_scale=vs)
    expect = ref.extend_attention(q, kc, vc, tables, cu, ctx, k_scale=ks, v_scale=vs)
    torch.testing.assert_close(out, expect, atol=3e-3, rtol=3e-3)


def test_extend_matches_decode_for_one_token():
    # One new token per sequence must give the same answer as the decode kernel.
    lens = [9, 70, 300]
    kc, vc, _, tables, ctx = fill_cache(lens, 2, 64, 16, torch.float16)
    q = rand(3, 14, 64, dtype=torch.float16)
    cu = torch.arange(4, dtype=torch.int32, device="cuda")
    a = ops.extend_attention(q, kc, vc, tables, cu, ctx, 1)
    b = ops.paged_attention(q, kc, vc, tables, ctx, 1024)
    torch.testing.assert_close(a, b, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("M", [1, 4, 8])
@pytest.mark.parametrize("K,N,G", [(896, 1152, 128), (2048, 11264, 128), (4864, 896, 64), (128, 50, 32)])
def test_gemv_int4(dtype, M, K, N, G):
    w = rand(K, N, dtype=dtype, scale=0.05)
    x = rand(M, K, dtype=dtype)
    b = rand(N, dtype=dtype)
    packed, scale = ops.quantize_weight_int4(w, G)
    w_deq = ops.dequantize_int4(packed, scale)  # [N, K]
    # the round trip error is at most half a step of each group's scale
    err = (w_deq - w.float().t()).abs()
    assert (err <= scale.repeat_interleave(G, dim=1) * 0.5 + 1e-6).all()
    y = ops.gemv_linear(x, packed, scale, b)
    expect = x.float() @ w_deq.t() + b.float()
    tol = dict(atol=2e-2, rtol=2e-2) if dtype == torch.float16 else dict(atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(y.float(), expect, **tol)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("C", [896, 2048, 100])
@pytest.mark.parametrize("with_residual", [False, True])
def test_triton_rmsnorm(dtype, C, with_residual):
    from manuinfer import triton_kernels as tk

    x = rand(37, C, dtype=dtype, scale=3.0)
    w = rand(C, dtype=dtype)
    if with_residual:
        r1 = rand(37, C, dtype=dtype, scale=5.0)
        r2 = r1.clone()
        y = tk.rmsnorm(x, w, 1e-6, r1)
        torch.testing.assert_close(r1, r2 + x, **TOL[dtype])
        torch.testing.assert_close(y, ref.rmsnorm(x, w, 1e-6, r2), **TOL[dtype])
    else:
        torch.testing.assert_close(tk.rmsnorm(x, w, 1e-6), ref.rmsnorm(x, w, 1e-6), **TOL[dtype])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("H,Hkv,D", [(14, 2, 64), (12, 12, 64), (12, 2, 128)])
def test_triton_paged_attention(dtype, H, Hkv, D):
    from manuinfer import triton_kernels as tk

    lens = [1, 40, 300, 17]
    kc, vc, _, tables, ctx = fill_cache(lens, Hkv, D, 16, dtype)
    q = rand(len(lens), H, D, dtype=dtype)
    torch.testing.assert_close(tk.paged_attention(q, kc, vc, tables, ctx),
                               ref.paged_attention(q, kc, vc, tables, ctx), **TOL[dtype])
