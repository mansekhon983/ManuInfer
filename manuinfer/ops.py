"""Python entry points for the CUDA kernels in csrc/.

The extension is built the first time it is needed (JIT, with ninja). If it was
already installed with `pip install -e .`, the prebuilt copy is used.
"""

import os
import sys
from pathlib import Path

import torch

# Several ops have more than one implementation. impl=0 picks the best one that
# supports the inputs. Other values force a specific one (see the .cu files).

_CSRC = Path(__file__).resolve().parent.parent / "csrc"
_SOURCES = [
    "ops.cpp",
    "layernorm.cu",
    "elementwise.cu",
    "flash_attn.cu",
    "paged_attn.cu",
    "sgemm.cu",
    "gemv.cu",
    "llama_ops.cu",
    "paged_prefill.cu",
]
_ext = None


def _load():
    global _ext
    if _ext is not None:
        return _ext
    try:
        from manuinfer import _C  # built by setup.py

        _ext = _C
        return _ext
    except ImportError:
        pass

    from torch.utils.cpp_extension import load

    if "TORCH_CUDA_ARCH_LIST" not in os.environ:
        major, minor = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    cflags = ["/O2"] if sys.platform == "win32" else ["-O3"]
    cuda_flags = ["-O3", "-lineinfo"]
    if sys.platform == "win32":
        cuda_flags.append("-allow-unsupported-compiler")
    _ext = load(
        name="manuinfer_ext",
        sources=[str(_CSRC / s) for s in _SOURCES],
        extra_cflags=cflags,
        extra_cuda_cflags=cuda_flags,
        verbose=os.environ.get("MANUINFER_VERBOSE") == "1",
    )
    return _ext


def layernorm(x, weight, bias, eps=1e-5, impl=0):
    return _load().layernorm(x, weight, bias, eps, impl)


def fused_add_layernorm(x, residual, weight, bias, eps=1e-5, impl=0):
    """Adds x into residual in place and returns layernorm(residual)."""
    return _load().fused_add_layernorm(x, residual, weight, bias, eps, impl)


def bias_gelu(x, bias):
    return _load().bias_gelu(x, bias)


def softmax(x, scale=1.0, impl=0):
    return _load().softmax(x, scale, impl)


def flash_attn(q, k, v, causal=True, impl=0):
    """q: [B, H, Tq, D], k and v: [B, H, Tk, D]. Returns [B, H, Tq, D]."""
    return _load().flash_attn(q, k, v, causal, impl)


def flash_attn_varlen(q, k, v, cu_seqlens, max_seqlen, impl=0):
    """Causal attention for sequences packed along dim 0. q, k, v: [N, H, D].
    Sequence s is rows cu_seqlens[s] to cu_seqlens[s + 1] (int32 on the GPU)."""
    return _load().flash_attn_varlen(q, k, v, cu_seqlens, max_seqlen, impl)


def reshape_and_cache(k, v, key_cache, value_cache, slot_mapping, k_scale=None, v_scale=None):
    """Caches are [num_blocks, H, block_size, D]. With int8 caches, pass the
    float32 scale tensors [num_blocks, H, block_size] too."""
    _load().reshape_and_cache(k, v, key_cache, value_cache, slot_mapping, k_scale, v_scale)


def paged_attention(q, key_cache, value_cache, block_tables, context_lens, max_context_len, impl=0,
                    k_scale=None, v_scale=None):
    """q: [S, H, D]. Returns [S, H, D]."""
    return _load().paged_attention(q, key_cache, value_cache, block_tables, context_lens, max_context_len, impl,
                                   k_scale, v_scale)


def sgemm(a, b, variant=4):
    return _load().sgemm(a, b, variant)


def gemv_linear(x, w, scale=None, bias=None, gelu=False):
    """y = act(x @ W.T + bias) for x with 1 to 8 rows. The weight W is given as
    rows [N, K] in one of three forms:
      - the same dtype as x (no scale)
      - int8 with scale [N] float32 (one per output)
      - packed int4, uint8 [N, K / 2], with scale [N, K / G] float32 (see quantize_weight_int4)
    act is GELU when gelu=True."""
    return _load().gemv_linear(x, w, scale, bias, gelu)


def quantize_weight(w):
    """Turn an [in, out] weight (y = x @ w) into int8 rows [out, in] with one
    float32 scale per output channel."""
    wt = w.t().float()
    amax = wt.abs().amax(1)
    scale = amax / 127
    inv = torch.where(amax > 0, 127 / amax, torch.zeros_like(amax))
    wq = torch.round(wt * inv[:, None]).to(torch.int8).contiguous()
    return wq, scale.contiguous()


def rmsnorm(x, weight, eps=1e-6, residual=None):
    """RMSNorm (Llama, Qwen, T5). With residual, adds x into residual in place
    first and returns rmsnorm(residual)."""
    return _load().rmsnorm(x, weight, eps, residual)


def rope(x, positions, cos_sin):
    """Rotary embeddings in place. x: [N, heads, D] (strided rows are fine),
    positions: [N] int64, cos_sin: [max_pos, D] float32 (cos, then sin)."""
    _load().rope(x, positions, cos_sin)


def silu_mul(gu):
    """silu(gate) * up, where gu = [gate, up] along the last dim."""
    return _load().silu_mul(gu)


def extend_attention(q, key_cache, value_cache, block_tables, cu_seqlens_q, context_lens, max_q, impl=0,
                     k_scale=None, v_scale=None):
    """Causal attention for new tokens over the paged cache (prefill, chunked
    prefill, prefix cache hits, speculative verification). q: [N, H, D] packed,
    sequence b owns rows cu_seqlens_q[b] to cu_seqlens_q[b + 1]. context_lens[b]
    counts its cached tokens, new ones included. Returns [N, H, D]."""
    return _load().extend_attention(q, key_cache, value_cache, block_tables, cu_seqlens_q, context_lens,
                                    max_q, impl, k_scale, v_scale)


def quantize_weight_int4(w, group_size=128):
    """Turn an [in, out] weight (y = x @ w) into packed int4 rows [out, in / 2]
    (uint8, low nibble first, value + 8) with one float32 scale per group of
    group_size inputs: scale [out, in / group_size]. Symmetric, absmax / 7."""
    wt = w.t().float()  # [out, in]
    N, K = wt.shape
    assert K % group_size == 0, "in features must be a multiple of the group size"
    g = wt.reshape(N, K // group_size, group_size)
    amax = g.abs().amax(-1, keepdim=True)
    scale = amax / 7
    q = torch.round(g / torch.where(scale > 0, scale, torch.ones_like(scale))).clamp(-8, 7).to(torch.int16) + 8
    q = q.reshape(N, K).to(torch.uint8)
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous()
    return packed, scale.reshape(N, K // group_size).contiguous()


def dequantize_int4(packed, scale):
    """Back to float [out, in], for tests."""
    lo = (packed & 0xF).to(torch.int16) - 8
    hi = (packed >> 4).to(torch.int16) - 8
    q = torch.stack([lo, hi], dim=-1).reshape(packed.shape[0], -1).float()
    G = q.shape[1] // scale.shape[1]
    return q * scale.repeat_interleave(G, dim=1)
