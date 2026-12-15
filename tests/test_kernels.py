"""Checks every CUDA kernel against the plain PyTorch version."""

import pytest
import torch

from manuinfer import ops
from manuinfer import reference as ref

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

DTYPES = [torch.float32, torch.float16]
TOL = {torch.float32: dict(atol=1e-4, rtol=1e-4), torch.float16: dict(atol=2e-3, rtol=2e-3)}


def warp_row_ok(C, dtype):
    vec = 16 // torch.tensor([], dtype=dtype).element_size()
    return C % (32 * vec) == 0 and C // (32 * vec) <= 8


def rand(*shape, dtype=torch.float32, scale=1.0):
    return (torch.randn(*shape, device="cuda") * scale).to(dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(1, 768), (37, 768), (4, 129, 1024), (8, 100)])
@pytest.mark.parametrize("impl", [0, 1, 2])
def test_layernorm(dtype, shape, impl):
    C = shape[-1]
    if impl == 2 and not warp_row_ok(C, dtype):
        pytest.skip("warp per row version needs C to be a multiple of 32 x 16 bytes")
    x = rand(*shape, dtype=dtype, scale=3.0) + 2.0
    w, b = rand(C, dtype=dtype), rand(C, dtype=dtype)
    torch.testing.assert_close(ops.layernorm(x, w, b, impl=impl), ref.layernorm(x, w, b), **TOL[dtype])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(5, 768), (64, 1024)])
@pytest.mark.parametrize("impl", [1, 2])
def test_fused_add_layernorm(dtype, shape, impl):
    C = shape[-1]
    x = rand(*shape, dtype=dtype)
    res = rand(*shape, dtype=dtype, scale=5.0)
    w, b = rand(C, dtype=dtype), rand(C, dtype=dtype)
    res_ref = res.clone()
    y = ops.fused_add_layernorm(x, res, w, b, impl=impl)
    y_ref = ref.fused_add_layernorm(x, res_ref, w, b)
    torch.testing.assert_close(res, res_ref, **TOL[dtype])
    torch.testing.assert_close(y, y_ref, **TOL[dtype])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(3, 3072), (200, 3072), (7, 33)])
def test_bias_gelu(dtype, shape):
    x = rand(*shape, dtype=dtype, scale=2.0)
    b = rand(shape[-1], dtype=dtype)
    torch.testing.assert_close(ops.bias_gelu(x, b), ref.bias_gelu(x, b), **TOL[dtype])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(4, 10), (16, 1024), (3, 50257)])
@pytest.mark.parametrize("impl", [0, 1, 2])
def test_softmax(dtype, shape, impl):
    if impl == 2 and not warp_row_ok(shape[-1], dtype):
        pytest.skip("warp per row version needs N to be a multiple of 32 x 16 bytes")
    x = rand(*shape, dtype=dtype, scale=4.0)
    torch.testing.assert_close(ops.softmax(x, 0.5, impl=impl), ref.softmax(x, 0.5), **TOL[dtype])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("B,H,Tq,Tk,D", [(1, 1, 1, 1, 64), (2, 12, 100, 100, 64), (1, 4, 257, 257, 32),
                                         (2, 3, 17, 80, 64), (1, 12, 1024, 1024, 64)])
@pytest.mark.parametrize("impl", [1, 2])
def test_flash_attn(dtype, causal, B, H, Tq, Tk, D, impl):
    if impl == 2 and (dtype != torch.float16 or D != 64):
        pytest.skip("tensor core version is fp16 with head dim 64 only")
    q, k, v = rand(B, H, Tq, D, dtype=dtype), rand(B, H, Tk, D, dtype=dtype), rand(B, H, Tk, D, dtype=dtype)
    torch.testing.assert_close(ops.flash_attn(q, k, v, causal, impl=impl), ref.naive_attention(q, k, v, causal),
                               **TOL[dtype])


@pytest.mark.parametrize("impl", [1, 2])
def test_flash_attn_strided_qkv(impl):
    # q, k, v sliced out of a fused qkv projection, the way the model uses it.
    T, H, D = 50, 12, 64
    qkv = rand(T, 3, H, D, dtype=torch.float16)
    q, k, v = (qkv[:, i].unsqueeze(0).transpose(1, 2) for i in range(3))
    out = ops.flash_attn(q, k, v, True, impl=impl)
    torch.testing.assert_close(out, ref.naive_attention(q, k, v, True), **TOL[torch.float16])
    # The output is laid out so this reshape needs no copy.
    assert out.transpose(1, 2).is_contiguous()


def make_paged_cache(lens, H, D, block_size, dtype, num_blocks=None):
    """Fill a paged cache with random tokens, using a shuffled block order so the
    test catches any mixup in the block table."""
    blocks_needed = [(n + block_size - 1) // block_size for n in lens]
    total = sum(blocks_needed)
    num_blocks = num_blocks or total + 3
    perm = torch.randperm(num_blocks)[:total].tolist()
    max_blocks = max(blocks_needed)
    tables = torch.zeros(len(lens), max_blocks, dtype=torch.int32)
    i = 0
    for s, nb in enumerate(blocks_needed):
        tables[s, :nb] = torch.tensor(perm[i:i + nb])
        i += nb
    kc = rand(num_blocks, H, block_size, D, dtype=dtype)
    vc = rand(num_blocks, H, block_size, D, dtype=dtype)
    return kc, vc, tables.cuda(), torch.tensor(lens, dtype=torch.int32, device="cuda")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("lens,block_size", [([1], 16), ([5, 16, 17, 100], 16), ([1000, 3, 64], 16),
                                             ([31, 7], 8)])
@pytest.mark.parametrize("impl", [1, 2, 3])
@pytest.mark.parametrize("D", [64, 32])
def test_paged_attention(dtype, lens, block_size, impl, D):
    H = 12
    kc, vc, tables, ctx = make_paged_cache(lens, H, D, block_size, dtype)
    q = rand(len(lens), H, D, dtype=dtype)
    # max_context_len larger than the real lengths, as in the engine.
    out = ops.paged_attention(q, kc, vc, tables, ctx, 1024, impl=impl)
    torch.testing.assert_close(out, ref.paged_attention(q, kc, vc, tables, ctx), **TOL[dtype])
    torch.testing.assert_close(ref.paged_attention_batched(q, kc, vc, tables, ctx),
                               ref.paged_attention(q, kc, vc, tables, ctx), **TOL[dtype])


def test_paged_attention_matches_flash_attn():
    # Decoding the last token of a sequence from the paged cache must give the
    # same result as the last row of full causal attention over that sequence.
    T, H, D, bs = 77, 12, 64, 16
    k, v, q = rand(T, H, D), rand(T, H, D), rand(T, H, D)
    nb = (T + bs - 1) // bs
    kc = torch.zeros(nb + 2, H, bs, D, device="cuda")
    vc = torch.zeros_like(kc)
    table = torch.tensor([[nb + 1 - i for i in range(nb)]], dtype=torch.int32, device="cuda")
    pos = torch.arange(T, device="cuda")
    slots = (table[0].long()[pos // bs] * bs + pos % bs)
    ops.reshape_and_cache(k, v, kc, vc, slots)
    out = ops.paged_attention(q[-1:], kc, vc, table, torch.tensor([T], dtype=torch.int32, device="cuda"), T)
    full = ops.flash_attn(*(t.unsqueeze(0).transpose(1, 2) for t in (q, k, v)), True)
    torch.testing.assert_close(out[0], full[0, :, -1], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("dtype", DTYPES)
def test_reshape_and_cache(dtype):
    N, H, D, bs, nblk = 20, 12, 64, 16, 8
    qkv = rand(N, 3, H, D, dtype=dtype)
    k, v = qkv[:, 1], qkv[:, 2]  # strided views
    # Block 0 is the scratch block, so real slots start at bs.
    slots = torch.randperm((nblk - 1) * bs, device="cuda")[:N] + bs
    slots[3] = -1  # padding row
    kc = torch.zeros(nblk, H, bs, D, dtype=dtype, device="cuda")
    vc, kc_ref, vc_ref = torch.zeros_like(kc), torch.zeros_like(kc), torch.zeros_like(kc)
    ops.reshape_and_cache(k, v, kc, vc, slots)
    ref.reshape_and_cache(k, v, kc_ref, vc_ref, slots)
    assert torch.equal(kc[1:], kc_ref[1:]) and torch.equal(vc[1:], vc_ref[1:])
    assert kc[0].abs().sum() == 0  # the kernel skips padding rows completely


@pytest.mark.parametrize("variant", [0, 1, 2])
@pytest.mark.parametrize("M,N,K", [(1, 1, 1), (33, 65, 17), (256, 128, 512)])
def test_sgemm_any_size(variant, M, N, K):
    a, b = rand(M, K), rand(K, N)
    torch.testing.assert_close(ops.sgemm(a, b, variant), a @ b, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("variant", [3, 4])
@pytest.mark.parametrize("M,N,K", [(128, 128, 8), (256, 384, 520), (1024, 1024, 1024)])
def test_sgemm_tiled(variant, M, N, K):
    a, b = rand(M, K), rand(K, N)
    torch.testing.assert_close(ops.sgemm(a, b, variant), a @ b, atol=1e-3, rtol=1e-3)


def test_sgemm_rejects_bad_sizes():
    with pytest.raises(RuntimeError):
        ops.sgemm(rand(100, 64), rand(64, 128), 4)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("impl", [1, 2])
@pytest.mark.parametrize("lens", [[1], [5, 64, 1, 130], [300, 17], [64, 64, 64]])
def test_flash_attn_varlen(dtype, impl, lens):
    if impl == 2 and dtype != torch.float16:
        pytest.skip("tensor core version is fp16 only")
    H, D = 12, 64
    N = sum(lens)
    qkv = rand(N, 3, H, D, dtype=dtype)  # packed, strided views like the model uses
    q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), dtype=torch.int32, device="cuda")
    out = ops.flash_attn_varlen(q, k, v, cu, max(lens), impl=impl)
    torch.testing.assert_close(out, ref.attention_varlen(q, k, v, cu), **TOL[dtype])


def fill_cache(lens, H, D, bs, kv_dtype):
    """Random keys and values for each sequence, written through reshape_and_cache.
    Returns the caches, the scales (int8 only), the block tables and the lengths."""
    nb = [(n + bs - 1) // bs for n in lens]
    num_blocks = sum(nb) + 1
    perm = (torch.randperm(num_blocks - 1) + 1).tolist()  # block 0 stays the scratch block
    tables = torch.zeros(len(lens), max(nb), dtype=torch.int32)
    slots, i = [], 0
    for s, (n, b) in enumerate(zip(lens, nb)):
        tables[s, :b] = torch.tensor(perm[i:i + b])
        i += b
        p = torch.arange(n)
        slots.append(tables[s].long()[p // bs] * bs + p % bs)
    slots = torch.cat(slots).cuda()
    k = rand(slots.numel(), H, D, dtype=torch.float16, scale=2.0)
    v = rand(slots.numel(), H, D, dtype=torch.float16)
    shape = (num_blocks, H, bs, D)
    kc = torch.zeros(shape, dtype=kv_dtype, device="cuda")
    vc = torch.zeros_like(kc)
    scales = (None, None)
    if kv_dtype == torch.int8:
        scales = (torch.zeros(shape[:3], device="cuda"), torch.zeros(shape[:3], device="cuda"))
    ops.reshape_and_cache(k, v, kc, vc, slots, *scales)
    return kc, vc, scales, tables.cuda(), torch.tensor(lens, dtype=torch.int32, device="cuda"), (k, v, slots)


def test_reshape_and_cache_int8():
    H, D, bs = 12, 64, 16
    kc, vc, (ks, vs), tables, lens, (k, v, slots) = fill_cache([40, 7], H, D, bs, torch.int8)
    kq, kscale = ref.quantize_rows(k)
    blk, off = slots // bs, slots % bs
    assert (kc[blk, :, off].int() - kq.int()).abs().max() <= 1
    torch.testing.assert_close(ks[blk, :, off], kscale)
    # The round trip error is at most half a step of the scale.
    err = (ref.dequantize(kc, ks, torch.float32)[blk, :, off] - k.float()).abs()
    assert (err <= kscale[..., None] * 0.5 + 1e-6).all()


@pytest.mark.parametrize("impl", [2, 3])
@pytest.mark.parametrize("lens", [[1], [5, 100, 17], [1000, 64]])
def test_paged_attention_int8(impl, lens):
    H, D, bs = 12, 64, 16
    torch.manual_seed(0)
    kc, vc, (ks, vs), tables, ctx, (k, v, slots) = fill_cache(lens, H, D, bs, torch.int8)
    q = rand(len(lens), H, D, dtype=torch.float16)
    out = ops.paged_attention(q, kc, vc, tables, ctx, 1024, impl=impl, k_scale=ks, v_scale=vs)
    # Against the same math on the dequantized cache: should match closely.
    kd, vd = ref.dequantize(kc, ks, torch.float16), ref.dequantize(vc, vs, torch.float16)
    torch.testing.assert_close(out, ref.paged_attention(q, kd, vd, tables, ctx), atol=2e-3, rtol=2e-3)
    # Against the full precision cache: only the int8 rounding error is left.
    kf, vf = torch.zeros_like(kd), torch.zeros_like(vd)
    ops.reshape_and_cache(k, v, kf, vf, slots)
    torch.testing.assert_close(out, ref.paged_attention(q, kf, vf, tables, ctx), atol=3e-2, rtol=3e-2)


def test_paged_attention_int8_rejects_impl1():
    kc, vc, (ks, vs), tables, ctx, _ = fill_cache([10], 12, 64, 16, torch.int8)
    q = rand(1, 12, 64, dtype=torch.float16)
    with pytest.raises(RuntimeError):
        ops.paged_attention(q, kc, vc, tables, ctx, 1024, impl=1, k_scale=ks, v_scale=vs)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("M", [1, 3, 8])
@pytest.mark.parametrize("K,N", [(768, 2304), (3072, 768), (768, 50304), (32, 5)])
@pytest.mark.parametrize("gelu,use_bias", [(False, True), (True, True), (False, False)])
def test_gemv_linear_int8(dtype, M, K, N, gelu, use_bias):
    w = rand(K, N, dtype=dtype, scale=0.05)
    x = rand(M, K, dtype=dtype)
    b = rand(N, dtype=dtype) if use_bias else None
    wq, scale = ops.quantize_weight(w)
    y = ops.gemv_linear(x, wq, scale, b, gelu)
    # Reference: the same int8 weights, turned back to float, with a plain matmul.
    w_deq = (wq.float() * scale[:, None]).t()
    expect = x.float() @ w_deq + (b.float() if use_bias else 0)
    if gelu:
        expect = torch.nn.functional.gelu(expect, approximate="tanh")
    torch.testing.assert_close(y.float(), expect, atol=1e-2 if dtype == torch.float16 else 1e-4,
                               rtol=1e-2 if dtype == torch.float16 else 1e-4)


def test_quantize_weight_error_is_small():
    w = rand(768, 3072, scale=0.05)
    wq, scale = ops.quantize_weight(w)
    err = ((wq.float() * scale[:, None]).t() - w).abs()
    assert (err <= scale[None, :] * 0.5 + 1e-7).all()  # at most half a step per value


def test_gemv_linear_rejects_too_many_rows():
    wq, scale = ops.quantize_weight(rand(64, 64))
    with pytest.raises(RuntimeError):
        ops.gemv_linear(rand(9, 64), wq, scale)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("M", [1, 5, 8])
@pytest.mark.parametrize("N,K", [(50257, 768), (100, 64)])
def test_gemv_linear_fp(dtype, M, N, K):
    w = rand(N, K, dtype=dtype, scale=0.05)  # rows, like wte
    x = rand(M, K, dtype=dtype)
    tol = dict(atol=1e-2, rtol=1e-2) if dtype == torch.float16 else dict(atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ops.gemv_linear(x, w).float(), x.float() @ w.float().t(), **tol)
