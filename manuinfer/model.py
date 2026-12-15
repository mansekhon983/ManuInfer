"""GPT-2 written as plain tensor code so each step can run on our own kernels.

There are two forward passes:

  prefill(...)      runs the prompts of several sequences in one pass with
                    flash_attn_varlen, and writes their keys and values into
                    the paged cache.
  decode(...)       runs one new token for each of a batch of sequences, reading
                    past keys and values from the paged cache with
                    paged_attention.

With use_custom_kernels=False the same code runs on stock PyTorch ops instead.
That is the baseline for the benchmarks and the reference for the tests.

The big matmuls (qkv, attention output, MLP, lm head) stay on cuBLAS through
torch.addmm / torch.matmul. The custom kernels cover the parts around them.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from manuinfer import ops
from manuinfer import reference as ref


@dataclass
class GPTConfig:
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    vocab_size: int = 50257
    n_positions: int = 1024
    eps: float = 1e-5

    @property
    def head_dim(self):
        return self.n_embd // self.n_head

    @property
    def n_kv_head(self):
        return self.n_head  # GPT-2 has one key/value head per query head


class Layer:
    def __init__(self, sd, prefix):
        g = lambda name: sd[f"{prefix}.{name}"]
        self.ln1_w, self.ln1_b = g("ln_1.weight"), g("ln_1.bias")
        self.ln2_w, self.ln2_b = g("ln_2.weight"), g("ln_2.bias")
        # HF GPT-2 stores linear weights as [in, out], so y = x @ W + b.
        self.attn_w, self.attn_b = g("attn.c_attn.weight"), g("attn.c_attn.bias")
        self.proj_w, self.proj_b = g("attn.c_proj.weight"), g("attn.c_proj.bias")
        self.fc_w, self.fc_b = g("mlp.c_fc.weight"), g("mlp.c_fc.bias")
        self.fc2_w, self.fc2_b = g("mlp.c_proj.weight"), g("mlp.c_proj.bias")
        self.q = None  # int8 copies of the four weights, see GPT2.enable_int8_weights


class GPT2:
    def __init__(self, cfg, sd, use_custom_kernels=True):
        self.cfg = cfg
        self.custom = use_custom_kernels
        self.wte = sd["transformer.wte.weight"]
        self.wpe = sd["transformer.wpe.weight"]
        self.lnf_w, self.lnf_b = sd["transformer.ln_f.weight"], sd["transformer.ln_f.bias"]
        self.layers = [Layer(sd, f"transformer.h.{i}") for i in range(cfg.n_layer)]
        self.dtype = self.wte.dtype
        self.device = self.wte.device
        # The LM head reuses the token embedding. h @ wte.t() is slow: the
        # transposed view and a vocab of 50257 (not a multiple of 8) push cuBLAS
        # onto an unaligned kernel. So keep a contiguous [C, V] copy, padded to a
        # multiple of 128 columns, and slice the padding off the logits.
        V = cfg.vocab_size
        Vp = (V + 127) // 128 * 128
        self.lm_head = torch.zeros(cfg.n_embd, Vp, dtype=self.dtype, device=self.device)
        self.lm_head[:, :V] = self.wte.t()
        # With 8 rows or fewer, run the LM head with our small batch kernel, which
        # reads wte faster than cuBLAS does at this shape.
        self.small_batch_lm_head = use_custom_kernels
        self.eos_token_ids = [50256]

    # Steps with this many rows or fewer use the int8 weight kernel (when enabled).
    W8_MAX_ROWS = 8

    def enable_quantized_weights(self, bits=8, group_size=128):
        """Like enable_int8_weights, with bits=4 for int4 weights (one scale per
        group of group_size inputs)."""
        if bits == 8:
            return self.enable_int8_weights()
        assert self.custom and bits == 4, "quantized weights need the custom kernels"
        for layer in self.layers:
            layer.q = {name: ops.quantize_weight_int4(getattr(layer, f"{name}_w"), group_size)
                       for name in ("attn", "proj", "fc", "fc2")}
        return self

    def disable_quantized_weights(self):
        for layer in self.layers:
            layer.q = None
        return self

    def enable_int8_weights(self):
        """Keep an int8 copy of every linear layer, with one scale per output
        channel. Decode steps with up to 8 rows then read the int8 copy, which
        halves the weight bytes per token. Prefill and larger batches keep using
        the fp16 weights with cuBLAS.

        The LM head stays fp16: in int8 it changes the top token too often (see
        bench/int8_accuracy.py)."""
        assert self.custom, "int8 weights need the custom kernels"
        for layer in self.layers:
            layer.q = {name: ops.quantize_weight(getattr(layer, f"{name}_w"))
                       for name in ("attn", "proj", "fc", "fc2")}
        return self

    def _linear(self, h, layer, name, gelu=False):
        """h @ W + b for one of the layer's weights, with an optional GELU."""
        w, b = getattr(layer, f"{name}_w"), getattr(layer, f"{name}_b")
        if layer.q is not None and h.shape[0] <= self.W8_MAX_ROWS:
            wq, scale = layer.q[name]
            return ops.gemv_linear(h, wq, scale, b, gelu)
        if gelu:
            if self.custom:
                return ops.bias_gelu(h @ w, b)
            return F.gelu(torch.addmm(b, h, w), approximate="tanh")
        return torch.addmm(b, h, w)

    @classmethod
    def from_pretrained(cls, name="gpt2", device="cuda", dtype=torch.float16, use_custom_kernels=True):
        from transformers import GPT2LMHeadModel

        hf = GPT2LMHeadModel.from_pretrained(name)
        c = hf.config
        cfg = GPTConfig(c.n_layer, c.n_head, c.n_embd, c.vocab_size, c.n_positions, c.layer_norm_epsilon)
        sd = {k: v.to(device=device, dtype=dtype).contiguous() for k, v in hf.state_dict().items()}
        del hf
        return cls(cfg, sd, use_custom_kernels)

    # small helpers that pick custom or stock kernels

    def _ln(self, x, w, b):
        if self.custom:
            return ops.layernorm(x, w, b, self.cfg.eps)
        return ref.layernorm(x, w, b, self.cfg.eps)

    def _add_ln(self, x, residual, w, b):
        if self.custom:
            return ops.fused_add_layernorm(x, residual, w, b, self.cfg.eps)
        return ref.fused_add_layernorm(x, residual, w, b, self.cfg.eps)

    def _mlp(self, h, layer):
        return self._linear(self._linear(h, layer, "fc", gelu=True), layer, "fc2")

    def _cache_write(self, k, v, cache, slots):
        kc, vc, ks, vs = cache
        if self.custom:
            ops.reshape_and_cache(k, v, kc, vc, slots, ks, vs)
        else:
            assert ks is None, "the stock PyTorch path does not support an int8 cache"
            ref.reshape_and_cache(k, v, kc, vc, slots)

    def _blocks(self, x, attn_fn):
        """The transformer stack. attn_fn(i, h) returns the attention output of layer i.

        Each residual add is fused into the LayerNorm that follows it:
            h = ln1(r); r += attn(h); h = ln2(r); r += mlp(h); h = next ln1(r)
        """
        r = x
        L = self.layers
        h = self._ln(r, L[0].ln1_w, L[0].ln1_b)
        for i, layer in enumerate(L):
            a = attn_fn(i, h)
            h = self._add_ln(a, r, layer.ln2_w, layer.ln2_b)
            m = self._mlp(h, layer)
            if i + 1 < len(L):
                h = self._add_ln(m, r, L[i + 1].ln1_w, L[i + 1].ln1_b)
            else:
                h = self._add_ln(m, r, self.lnf_w, self.lnf_b)
        return h

    def _logits(self, h):
        if h.shape[0] == 0:  # a prompt chunk that needs no logits yet
            return h.new_empty(0, self.cfg.vocab_size)
        if self.small_batch_lm_head and h.shape[0] <= self.W8_MAX_ROWS:
            # wte is already [vocab, C], one row per output, which is the layout
            # the small batch kernel reads.
            return ops.gemv_linear(h, self.wte)
        return (h @ self.lm_head)[:, :self.cfg.vocab_size]

    @torch.inference_mode()
    def prefill(self, tokens, positions, kv_caches, slot_mapping, cu_seqlens, max_seqlen, last_idx):
        """Run the prompts of several sequences in one pass.

        The prompts are packed one after another with no padding.
        tokens, positions, slot_mapping: [N] for all N prompt tokens.
        cu_seqlens: [B + 1] int32, sequence s is tokens cu_seqlens[s] to cu_seqlens[s + 1].
        max_seqlen: longest prompt. last_idx: [B], index of each prompt's last token.
        kv_caches: list of (key_cache, value_cache, key_scale, value_scale) per
        layer. The scales are None unless the cache is int8.
        Returns logits for the last token of each prompt, [B, V].
        """
        cfg = self.cfg
        N = tokens.shape[0]
        H, D = cfg.n_head, cfg.head_dim
        x = self.wte[tokens] + self.wpe[positions]

        def attn(i, h):
            layer = self.layers[i]
            qkv = self._linear(h, layer, "attn").view(N, 3, H, D)
            q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
            self._cache_write(k, v, kv_caches[i], slot_mapping)
            if self.custom:
                o = ops.flash_attn_varlen(q, k, v, cu_seqlens, max_seqlen)
            else:
                o = ref.attention_varlen(q, k, v, cu_seqlens)
            return self._linear(o.reshape(N, cfg.n_embd), layer, "proj")

        h = self._blocks(x, attn)
        return self._logits(h[last_idx])

    def prefill_one(self, tokens, kv_caches, slot_mapping):
        """Convenience wrapper for a single prompt. Returns logits [V]."""
        T = tokens.shape[0]
        dev = tokens.device
        cu = torch.tensor([0, T], dtype=torch.int32, device=dev)
        pos = torch.arange(T, device=dev)
        last = torch.tensor([T - 1], device=dev)
        return self.prefill(tokens, pos, kv_caches, slot_mapping, cu, T, last)[0]

    @torch.inference_mode()
    def extend(self, tokens, positions, kv_caches, slot_mapping, block_tables, cu_seqlens_q, context_lens, max_q,
               logits_idx):
        """New tokens for B sequences whose earlier tokens may already be in the
        paged cache (prefill, chunked prefill, prefix cache hits, speculative
        verification). The new keys and values are written first, then attention
        reads everything from the cache (see ops.extend_attention). Returns
        logits for the rows in logits_idx."""
        cfg = self.cfg
        N = tokens.shape[0]
        H, D = cfg.n_head, cfg.head_dim
        x = self.wte[tokens] + self.wpe[positions]

        def attn(i, h):
            layer = self.layers[i]
            qkv = self._linear(h, layer, "attn").view(N, 3, H, D)
            q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
            kc, vc, ks, vs = kv_caches[i]
            self._cache_write(k, v, kv_caches[i], slot_mapping)
            if self.custom:
                o = ops.extend_attention(q, kc, vc, block_tables, cu_seqlens_q, context_lens, max_q,
                                         k_scale=ks, v_scale=vs)
            else:
                o = ref.extend_attention(q, kc, vc, block_tables, cu_seqlens_q, context_lens)
            return self._linear(o.reshape(N, cfg.n_embd), layer, "proj")

        h = self._blocks(x, attn)
        return self._logits(h[logits_idx])

    @torch.inference_mode()
    def decode(self, tokens, positions, kv_caches, slot_mapping, block_tables, context_lens):
        """Run one step for a batch of S sequences.

        tokens, positions, slot_mapping: [S]. block_tables: [S, max_blocks] int32.
        context_lens: [S] int32, the cache length including this new token.
        Returns logits [S, V].
        """
        cfg = self.cfg
        S = tokens.shape[0]
        H, D = cfg.n_head, cfg.head_dim
        x = self.wte[tokens] + self.wpe[positions]

        def attn(i, h):
            layer = self.layers[i]
            qkv = self._linear(h, layer, "attn").view(S, 3, H, D)
            q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
            kc, vc, ks, vs = kv_caches[i]
            self._cache_write(k, v, kv_caches[i], slot_mapping)
            if self.custom:
                o = ops.paged_attention(q, kc, vc, block_tables, context_lens, cfg.n_positions,
                                        k_scale=ks, v_scale=vs)
            else:
                o = ref.paged_attention_batched(q, kc, vc, block_tables, context_lens)
            return self._linear(o.reshape(S, cfg.n_embd), layer, "proj")

        h = self._blocks(x, attn)
        return self._logits(h)
