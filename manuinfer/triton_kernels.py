"""Two kernels written again in Triton, to compare a kernel DSL with hand
written CUDA on the same problem (see bench/bench_kernels.py):

  rmsnorm           same math as ops.rmsnorm
  paged_attention   same job as ops.paged_attention (decode over the paged
                    KV cache, grouped query heads, fp16/fp32 cache)

Triton writes a kernel as operations on whole tiles. The compiler picks the
thread layout, vector widths and shared memory use, which the CUDA versions
choose by hand.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_kernel(x_ptr, res_ptr, w_ptr, y_ptr, C, eps, stride, HAS_RES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < C
    x = tl.load(x_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_RES:
        r = tl.load(res_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        x = (x + r).to(res_ptr.dtype.element_ty)  # round like the residual stored in its dtype
        tl.store(res_ptr + row * stride + cols, x, mask=mask)
        x = x.to(tl.float32)
    var = tl.sum(x * x, axis=0) / C
    h = (x * tl.rsqrt(var + eps)).to(y_ptr.dtype.element_ty).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(y_ptr + row * stride + cols, (w * h).to(y_ptr.dtype.element_ty), mask=mask)


def rmsnorm(x, weight, eps=1e-6, residual=None):
    C = x.shape[-1]
    x2 = x.reshape(-1, C)
    y = torch.empty_like(x2)
    res = residual.reshape(-1, C) if residual is not None else x2
    BLOCK = triton.next_power_of_2(C)
    _rmsnorm_kernel[(x2.shape[0],)](x2, res, weight, y, C, eps, x2.stride(0), HAS_RES=residual is not None,
                                    BLOCK=BLOCK, num_warps=4 if BLOCK <= 2048 else 8)
    return y.view_as(x)


@triton.jit
def _paged_decode_kernel(out_ptr, q_ptr, kc_ptr, vc_ptr, bt_ptr, ctx_ptr, scale,
                         q_s0, q_s1, o_s0, o_s1, bt_s0, c_s0, c_s1, c_s2,
                         GROUP: tl.constexpr, BS: tl.constexpr, TILE: tl.constexpr, D: tl.constexpr):
    s = tl.program_id(0)
    h = tl.program_id(1)
    hk = h // GROUP
    ctx = tl.load(ctx_ptr + s)
    d = tl.arange(0, D)
    q = tl.load(q_ptr + s * q_s0 + h * q_s1 + d).to(tl.float32) * scale
    m = tl.max(tl.full([TILE], float("-inf"), tl.float32), axis=0)
    denom = tl.sum(tl.zeros([TILE], tl.float32), axis=0)
    acc = tl.zeros([D], tl.float32)
    for t0 in range(0, ctx, TILE):
        j = t0 + tl.arange(0, TILE)  # token positions of this tile
        valid = j < ctx
        blk = tl.load(bt_ptr + s * bt_s0 + j // BS, mask=valid, other=0)
        row = blk.to(tl.int64) * c_s0 + hk * c_s1 + (j % BS) * c_s2
        k = tl.load(kc_ptr + row[:, None] + d[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        scores = tl.sum(k * q[None, :], axis=1)
        scores = tl.where(valid, scores, float("-inf"))
        m_new = tl.maximum(m, tl.max(scores, axis=0))
        p = tl.exp(scores - m_new)
        corr = tl.exp(m - m_new)
        v = tl.load(vc_ptr + row[:, None] + d[None, :], mask=valid[:, None], other=0.0).to(tl.float32)
        denom = denom * corr + tl.sum(p, axis=0)
        acc = acc * corr + tl.sum(p[:, None] * v, axis=0)
        m = m_new
    tl.store(out_ptr + s * o_s0 + h * o_s1 + d, (acc / denom).to(out_ptr.dtype.element_ty))


def paged_attention(q, key_cache, value_cache, block_tables, context_lens, max_context_len=None, tile=64):
    """q: [S, H, D]; caches [num_blocks, Hkv, block_size, D] in the dtype of q. Returns [S, H, D]."""
    S, H, D = q.shape
    Hkv, BS = key_cache.shape[1], key_cache.shape[2]
    out = torch.empty(S, H, D, dtype=q.dtype, device=q.device)
    _paged_decode_kernel[(S, H)](
        out, q, key_cache, value_cache, block_tables, context_lens, D ** -0.5,
        q.stride(0), q.stride(1), out.stride(0), out.stride(1), block_tables.stride(0),
        key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
        GROUP=H // Hkv, BS=BS, TILE=tile, D=D, num_warps=4)
    return out
