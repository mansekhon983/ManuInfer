"""Llama style decoder models (Llama, TinyLlama, Qwen2 / Qwen2.5) as plain tensor
code, so each step can run on our kernels.

Compared to GPT-2 these models use:
  - RMSNorm instead of LayerNorm
  - rotary position embeddings (RoPE) instead of learned positions
  - grouped query attention (GQA): several query heads share one key/value head,
    which makes the KV cache several times smaller
  - a SwiGLU MLP: down(silu(gate(x)) * up(x))
Qwen2 also has a bias on the q, k and v projections, and the small Qwen2.5
models share the embedding with the LM head.

The q, k and v projections are fused into one matmul, and so are gate and up.
Attention always reads keys and values from the paged cache after the new ones
are written, so the same forward pass serves prefill, chunked prefill, prefix
cache hits and speculative verification (see engine.py).
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from manuinfer import ops
from manuinfer import reference as ref


@dataclass
class LlamaConfig:
    n_layer: int
    n_head: int
    n_kv_head: int
    head_dim: int
    hidden: int
    intermediate: int
    vocab_size: int
    n_positions: int  # longest context the engine will allow
    eps: float
    rope_theta: float
    attn_bias: bool
    tied_embeddings: bool


class LlamaLayer:
    def __init__(self, sd, i, cfg, dtype, device):
        p = f"model.layers.{i}."
        g = lambda n: sd[p + n].to(device=device, dtype=dtype)
        self.ln1_w = g("input_layernorm.weight").contiguous()
        self.ln2_w = g("post_attention_layernorm.weight").contiguous()
        # nn.Linear weights are [out, in]; F.linear(x, W) = x @ W.T
        self.qkv_w = torch.cat([g("self_attn.q_proj.weight"), g("self_attn.k_proj.weight"),
                                g("self_attn.v_proj.weight")]).contiguous()
        self.qkv_b = None
        if cfg.attn_bias:
            self.qkv_b = torch.cat([g("self_attn.q_proj.bias"), g("self_attn.k_proj.bias"),
                                    g("self_attn.v_proj.bias")]).contiguous()
        self.o_w = g("self_attn.o_proj.weight").contiguous()
        self.gu_w = torch.cat([g("mlp.gate_proj.weight"), g("mlp.up_proj.weight")]).contiguous()
        self.down_w = g("mlp.down_proj.weight").contiguous()
        self.q = None  # int8 copies, see Llama.enable_int8_weights


class Llama:
    W8_MAX_ROWS = 8  # steps with this many rows or fewer use the small batch kernel

    def __init__(self, cfg, sd, dtype=torch.float16, device="cuda", use_custom_kernels=True):
        self.cfg = cfg
        self.custom = use_custom_kernels
        self.dtype = dtype
        self.device = torch.device(device)
        self.embed = sd["model.embed_tokens.weight"].to(device=device, dtype=dtype).contiguous()
        self.layers = [LlamaLayer(sd, i, cfg, dtype, device) for i in range(cfg.n_layer)]
        self.norm_w = sd["model.norm.weight"].to(device=device, dtype=dtype).contiguous()
        if cfg.tied_embeddings:
            self.lm_head = self.embed
        else:
            self.lm_head = sd["lm_head.weight"].to(device=device, dtype=dtype).contiguous()
        self.rope_table = ref.rope_table(cfg.head_dim, cfg.n_positions, cfg.rope_theta, device)
        self.eos_token_ids = []

    @classmethod
    def from_pretrained(cls, name, device="cuda", dtype=torch.float16, use_custom_kernels=True, max_len=4096):
        from transformers import AutoConfig, AutoModelForCausalLM

        hc = AutoConfig.from_pretrained(name)
        rope = getattr(hc, "rope_parameters", None) or {}
        rope_type = rope.get("rope_type", "default")
        if rope_type != "default":
            raise NotImplementedError(f"rope type {rope_type!r} is not supported, only 'default'")
        theta = rope.get("rope_theta", getattr(hc, "rope_theta", 10000.0))
        head_dim = getattr(hc, "head_dim", None) or hc.hidden_size // hc.num_attention_heads
        cfg = LlamaConfig(
            n_layer=hc.num_hidden_layers, n_head=hc.num_attention_heads,
            n_kv_head=getattr(hc, "num_key_value_heads", hc.num_attention_heads), head_dim=head_dim,
            hidden=hc.hidden_size, intermediate=hc.intermediate_size, vocab_size=hc.vocab_size,
            n_positions=min(hc.max_position_embeddings, max_len), eps=hc.rms_norm_eps, rope_theta=theta,
            attn_bias=hc.model_type == "qwen2" or getattr(hc, "attention_bias", False),
            tied_embeddings=bool(getattr(hc, "tie_word_embeddings", False)),
        )
        hf = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
        model = cls(cfg, hf.state_dict(), dtype, device, use_custom_kernels)
        eos = hf.generation_config.eos_token_id
        model.eos_token_ids = [eos] if isinstance(eos, int) else list(eos or [])
        del hf
        return model

    def enable_quantized_weights(self, bits=8, group_size=128):
        """Quantized copies of the layer weights for decode steps with up to 8
        rows: int8 with one scale per output, or int4 with one scale per group
        of group_size inputs. Larger steps keep the fp16 weights. The LM head
        stays fp16, since rounding it changes the top token too often."""
        assert self.custom, "quantized weights need the custom kernels"
        assert bits in (8, 4)
        for L in self.layers:
            # the quantizers take [in, out]; our weights are [out, in], so pass the transpose
            L.q = {n: (ops.quantize_weight(getattr(L, n + "_w").t()) if bits == 8 else
                       ops.quantize_weight_int4(getattr(L, n + "_w").t(), group_size))
                   for n in ("qkv", "o", "gu", "down")}
        return self

    def enable_int8_weights(self):
        return self.enable_quantized_weights(8)

    def disable_quantized_weights(self):
        for L in self.layers:
            L.q = None
        return self

    # building blocks: custom or stock

    def _linear(self, h, layer, name):
        w = getattr(layer, name + "_w")
        b = layer.qkv_b if name == "qkv" else None
        small = self.custom and h.shape[0] <= self.W8_MAX_ROWS
        if small and layer.q is not None:
            wq, scale = layer.q[name]
            return ops.gemv_linear(h, wq, scale, b)
        if small:
            return ops.gemv_linear(h, w, None, b)
        return F.linear(h, w, b)

    def _norm(self, x, w, residual=None):
        if self.custom:
            return ops.rmsnorm(x, w, self.cfg.eps, residual)
        return ref.rmsnorm(x, w, self.cfg.eps, residual)

    def _logits(self, h):
        if h.shape[0] == 0:  # a prompt chunk that needs no logits yet
            return h.new_empty(0, self.cfg.vocab_size)
        if self.custom and h.shape[0] <= self.W8_MAX_ROWS:
            return ops.gemv_linear(h, self.lm_head)
        return F.linear(h, self.lm_head)

    def _forward(self, tokens, positions, kv_caches, slot_mapping, attend):
        """The decoder stack. attend(i, q, kc, vc, ks, vs) returns the attention
        output [N, H, D] of layer i. Each residual add is fused into the next norm."""
        cfg = self.cfg
        N = tokens.shape[0]
        H, Hkv, D = cfg.n_head, cfg.n_kv_head, cfg.head_dim
        r = self.embed[tokens]
        h = self._norm(r, self.layers[0].ln1_w)
        for i, L in enumerate(self.layers):
            qkv = self._linear(h, L, "qkv").view(N, H + 2 * Hkv, D)
            if self.custom:
                ops.rope(qkv[:, :H + Hkv], positions, self.rope_table)
            else:
                ref.rope(qkv[:, :H + Hkv], positions, self.rope_table)
            q, k, v = qkv[:, :H], qkv[:, H:H + Hkv], qkv[:, H + Hkv:]
            kc, vc, ks, vs = kv_caches[i]
            if self.custom:
                ops.reshape_and_cache(k, v, kc, vc, slot_mapping, ks, vs)
            else:
                assert ks is None, "the stock PyTorch path does not support an int8 cache"
                ref.reshape_and_cache(k, v, kc, vc, slot_mapping)
            o = attend(i, q, kc, vc, ks, vs)
            a = self._linear(o.reshape(N, H * D), L, "o")
            h = self._norm(a, L.ln2_w, r)  # r += a
            gu = self._linear(h, L, "gu")
            m = self._linear(ops.silu_mul(gu) if self.custom else ref.silu_mul(gu), L, "down")
            nxt = self.layers[i + 1].ln1_w if i + 1 < len(self.layers) else self.norm_w
            h = self._norm(m, nxt, r)  # r += m
        return h

    @torch.inference_mode()
    def decode(self, tokens, positions, kv_caches, slot_mapping, block_tables, context_lens):
        """One new token for each of S sequences. Returns logits [S, V]."""

        def attend(i, q, kc, vc, ks, vs):
            if self.custom:
                return ops.paged_attention(q, kc, vc, block_tables, context_lens, self.cfg.n_positions,
                                           k_scale=ks, v_scale=vs)
            return ref.paged_attention_batched(q, kc, vc, block_tables, context_lens)

        return self._logits(self._forward(tokens, positions, kv_caches, slot_mapping, attend))

    @torch.inference_mode()
    def extend(self, tokens, positions, kv_caches, slot_mapping, block_tables, cu_seqlens_q, context_lens, max_q,
               logits_idx):
        """New tokens for B sequences, packed (see ops.extend_attention). Returns
        logits for the rows in logits_idx."""

        def attend(i, q, kc, vc, ks, vs):
            if self.custom:
                return ops.extend_attention(q, kc, vc, block_tables, cu_seqlens_q, context_lens, max_q,
                                            k_scale=ks, v_scale=vs)
            return ref.extend_attention(q, kc, vc, block_tables, cu_seqlens_q, context_lens)

        h = self._forward(tokens, positions, kv_caches, slot_mapping, attend)
        return self._logits(h[logits_idx])
