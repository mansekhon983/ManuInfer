"""Plain PyTorch versions of each kernel. Used by the tests and as the baseline
in the benchmarks."""

import math

import torch
import torch.nn.functional as F


def layernorm(x, weight, bias, eps=1e-5):
    return F.layer_norm(x, (x.shape[-1],), weight, bias, eps)


def fused_add_layernorm(x, residual, weight, bias, eps=1e-5):
    residual.add_(x)
    return F.layer_norm(residual, (x.shape[-1],), weight, bias, eps)


def bias_gelu(x, bias):
    return F.gelu(x + bias, approximate="tanh")


def softmax(x, scale=1.0):
    return torch.softmax(x.float() * scale, dim=-1).to(x.dtype)


def naive_attention(q, k, v, causal=True):
    """Builds the full score matrix. q: [B, H, Tq, D], k and v: [B, H, Tk, D]."""
    Tq, Tk, D = q.shape[2], k.shape[2], q.shape[3]
    s = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(D)
    if causal:
        i = torch.arange(Tq, device=q.device)[:, None]
        j = torch.arange(Tk, device=q.device)[None, :]
        s = s.masked_fill(j > i + (Tk - Tq), float("-inf"))
    return (torch.softmax(s, dim=-1) @ v.float()).to(q.dtype)


def sdpa_attention(q, k, v, causal=True):
    """PyTorch's fused attention (FlashAttention or memory efficient kernel)."""
    return F.scaled_dot_product_attention(q, k, v, is_causal=causal)


def attention_varlen(q, k, v, cu_seqlens, max_seqlen=None):
    """Causal attention for packed sequences, one SDPA call per sequence."""
    out = torch.empty_like(q)
    cu = cu_seqlens.tolist()
    for a, b in zip(cu[:-1], cu[1:]):
        qs, ks, vs = (t[a:b].transpose(0, 1).unsqueeze(0) for t in (q, k, v))  # [1, H, T, D]
        out[a:b] = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True)[0].transpose(0, 1)
    return out


def reshape_and_cache(k, v, key_cache, value_cache, slot_mapping):
    """Caches are [num_blocks, H, block_size, D].

    Padding rows (slot < 0) are sent to slot 0 instead of being skipped. The
    engine never gives block 0 to a sequence, so slot 0 is a scratch slot. This
    avoids a boolean mask, which would need a sync and break CUDA graphs."""
    _, H, bs, D = key_cache.shape
    slots = torch.where(slot_mapping >= 0, slot_mapping, torch.zeros_like(slot_mapping))
    # Row index of each (token, head) in the cache seen as [num_blocks * H * bs, D].
    heads = torch.arange(H, device=slots.device)
    rows = (((slots // bs)[:, None] * H + heads[None, :]) * bs + (slots % bs)[:, None]).flatten()
    key_cache.view(-1, D).index_copy_(0, rows, k.reshape(-1, D))
    value_cache.view(-1, D).index_copy_(0, rows, v.reshape(-1, D))


def quantize_rows(x):
    """int8 with one scale per row of the last dim, the same rule the kernel uses."""
    amax = x.float().abs().amax(-1)
    scale = amax / 127
    inv = torch.where(amax > 0, 127 / amax, torch.zeros_like(amax))
    return torch.round(x.float() * inv[..., None]).to(torch.int8), scale


def dequantize(cache, scale, dtype):
    return (cache.float() * scale[..., None]).to(dtype)


def gather_seq(cache, blocks, n, scale=None):
    """Tokens 0..n-1 of one sequence as [n, Hkv, D] (dequantized if scale is given)."""
    x = cache[blocks].transpose(1, 2).reshape(-1, cache.shape[1], cache.shape[3])[:n]
    if scale is not None:
        x = x.float() * scale[blocks].transpose(1, 2).reshape(-1, cache.shape[1])[:n, :, None]
    return x


def _attend(q, k, v, causal_offset=None):
    """q: [Lq, H, D], k and v: [Lk, Hkv, D], all float32. Query i may see keys
    j <= causal_offset + i (no mask when causal_offset is None)."""
    H, Hkv = q.shape[1], k.shape[1]
    k = k.repeat_interleave(H // Hkv, dim=1)
    v = v.repeat_interleave(H // Hkv, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(q.shape[-1])
    if causal_offset is not None:
        i = torch.arange(q.shape[0], device=q.device)[:, None]
        j = torch.arange(k.shape[0], device=q.device)[None, :]
        scores = scores.masked_fill(j > causal_offset + i, float("-inf"))
    return torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), v)


def extend_attention(q, key_cache, value_cache, block_tables, cu_seqlens_q, context_lens, max_q=None,
                     k_scale=None, v_scale=None):
    """New tokens of each sequence against its whole paged cache, one sequence
    at a time (see ops.extend_attention)."""
    out = torch.empty_like(q)
    block_size = key_cache.shape[2]
    cu = cu_seqlens_q.tolist()
    for b, (a, e) in enumerate(zip(cu[:-1], cu[1:])):
        ctx = int(context_lens[b])
        blocks = block_tables[b, :(ctx + block_size - 1) // block_size].long()
        k = gather_seq(key_cache, blocks, ctx, k_scale).float()
        v = gather_seq(value_cache, blocks, ctx, v_scale).float()
        out[a:e] = _attend(q[a:e].float(), k, v, causal_offset=ctx - (e - a)).to(q.dtype)
    return out


def rmsnorm(x, weight, eps=1e-6, residual=None):
    """Hugging Face Llama / Qwen2 RMSNorm. With residual: residual += x first."""
    if residual is not None:
        residual.add_(x)
        x = residual
    h = x.float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return weight * h.to(x.dtype)


def rope_table(head_dim, max_pos, theta, device="cuda"):
    """[max_pos, head_dim] float32: cos in the first half, sin in the second
    (the default rotary embedding of Llama and Qwen2, computed in float32)."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64, device=device).float() / head_dim))
    freqs = torch.arange(max_pos, device=device).float()[:, None] * inv_freq[None, :]
    return torch.cat([freqs.cos(), freqs.sin()], dim=1).contiguous()


def rope(x, positions, cos_sin):
    """In place, like ops.rope."""
    half = x.shape[-1] // 2
    cs = cos_sin[positions]  # [N, D]
    c, s = cs[:, None, :half], cs[:, None, half:]
    x1, x2 = x[..., :half].float(), x[..., half:].float()
    out = torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)
    x.copy_(out.to(x.dtype))


def silu_mul(gu):
    gate, up = gu.chunk(2, dim=-1)
    return (F.silu(gate.float()) * up.float()).to(gu.dtype)


def paged_attention_batched(q, key_cache, value_cache, block_tables, context_lens, max_context_len=None):
    """Same result as paged_attention, but with no Python loop, so it is a fair
    stock PyTorch baseline. Gathers every block in the table (padding
    included) and masks the extra positions."""
    S, H, D = q.shape
    Hkv = key_cache.shape[1]
    bt = block_tables.long()
    # SDPA wants each head's keys as one [L, D] matrix, so the gathered blocks
    # [S, max_blocks, Hkv, block_size, D] have to be copied into [S, Hkv, L, D].
    # This copy is the main cost of the stock version. The custom kernel reads
    # the blocks where they are.
    k = key_cache[bt].permute(0, 2, 1, 3, 4).reshape(S, Hkv, -1, D)
    v = value_cache[bt].permute(0, 2, 1, 3, 4).reshape(S, Hkv, -1, D)
    pos = torch.arange(k.shape[2], device=q.device)
    mask = pos[None, :] < context_lens[:, None]  # [S, L]
    out = F.scaled_dot_product_attention(q.unsqueeze(2), k, v, attn_mask=mask[:, None, None, :],
                                         enable_gqa=Hkv != H)
    return out.squeeze(2)


def paged_attention(q, key_cache, value_cache, block_tables, context_lens, max_context_len=None):
    """Gathers each sequence's keys and values out of the block pool, then runs
    ordinary attention. One query per sequence."""
    S, H, D = q.shape
    block_size = key_cache.shape[2]
    out = torch.empty_like(q)
    for s in range(S):
        n = int(context_lens[s])
        nb = (n + block_size - 1) // block_size
        blocks = block_tables[s, :nb].long()
        k = gather_seq(key_cache, blocks, n).float()
        v = gather_seq(value_cache, blocks, n).float()
        out[s] = _attend(q[s:s + 1].float(), k, v)[0].to(q.dtype)
    return out
