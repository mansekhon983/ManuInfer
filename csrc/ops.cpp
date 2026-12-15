#include <torch/extension.h>

namespace py = pybind11;

torch::Tensor layernorm(torch::Tensor x, torch::Tensor w, torch::Tensor b, double eps, int64_t impl);
torch::Tensor fused_add_layernorm(torch::Tensor x, torch::Tensor residual, torch::Tensor w,
                                  torch::Tensor b, double eps, int64_t impl);
torch::Tensor bias_gelu(torch::Tensor x, torch::Tensor b);
torch::Tensor softmax(torch::Tensor x, double scale, int64_t impl);
torch::Tensor flash_attn(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool causal, int64_t impl);
torch::Tensor flash_attn_varlen(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor cu_seqlens,
                                int64_t max_seqlen, int64_t impl);
void reshape_and_cache(torch::Tensor k, torch::Tensor v, torch::Tensor key_cache, torch::Tensor value_cache,
                       torch::Tensor slot_mapping, c10::optional<torch::Tensor> k_scale,
                       c10::optional<torch::Tensor> v_scale);
torch::Tensor paged_attention(torch::Tensor q, torch::Tensor key_cache, torch::Tensor value_cache,
                              torch::Tensor block_tables, torch::Tensor context_lens, int64_t max_context_len,
                              int64_t impl, c10::optional<torch::Tensor> k_scale,
                              c10::optional<torch::Tensor> v_scale);
torch::Tensor sgemm(torch::Tensor A, torch::Tensor B, int64_t variant);
torch::Tensor rmsnorm(torch::Tensor x, torch::Tensor w, double eps, c10::optional<torch::Tensor> residual);
void rope(torch::Tensor x, torch::Tensor positions, torch::Tensor cos_sin);
torch::Tensor silu_mul(torch::Tensor gu);
torch::Tensor extend_attention(torch::Tensor q, torch::Tensor key_cache, torch::Tensor value_cache,
                               torch::Tensor block_tables, torch::Tensor cu_seqlens_q, torch::Tensor context_lens,
                               int64_t max_q, int64_t impl, c10::optional<torch::Tensor> k_scale,
                               c10::optional<torch::Tensor> v_scale);
torch::Tensor gemv_linear(torch::Tensor x, torch::Tensor w, c10::optional<torch::Tensor> scale,
                          c10::optional<torch::Tensor> bias, bool gelu);

// For the ops with more than one implementation, impl = 0 picks the best one
// that supports the inputs. The other values force one, for tests and benchmarks.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("layernorm", &layernorm, "LayerNorm over the last dim", py::arg("x"), py::arg("w"),
        py::arg("b"), py::arg("eps"), py::arg("impl") = 0);
  m.def("fused_add_layernorm", &fused_add_layernorm, "residual += x in place, then LayerNorm(residual)",
        py::arg("x"), py::arg("residual"), py::arg("w"), py::arg("b"), py::arg("eps"), py::arg("impl") = 0);
  m.def("bias_gelu", &bias_gelu, "gelu_tanh(x + bias)");
  m.def("softmax", &softmax, "softmax(x * scale) over the last dim", py::arg("x"), py::arg("scale"),
        py::arg("impl") = 0);
  m.def("flash_attn", &flash_attn, "Tiled attention with online softmax", py::arg("q"), py::arg("k"),
        py::arg("v"), py::arg("causal"), py::arg("impl") = 0);
  m.def("flash_attn_varlen", &flash_attn_varlen, "Causal attention over sequences packed along the token dim",
        py::arg("q"), py::arg("k"), py::arg("v"), py::arg("cu_seqlens"), py::arg("max_seqlen"),
        py::arg("impl") = 0);
  m.def("reshape_and_cache", &reshape_and_cache, "Write k and v into the paged cache (fp16, fp32 or int8)",
        py::arg("k"), py::arg("v"), py::arg("key_cache"), py::arg("value_cache"), py::arg("slot_mapping"),
        py::arg("k_scale") = py::none(), py::arg("v_scale") = py::none());
  m.def("paged_attention", &paged_attention, "Decode attention over a paged KV cache", py::arg("q"),
        py::arg("key_cache"), py::arg("value_cache"), py::arg("block_tables"), py::arg("context_lens"),
        py::arg("max_context_len"), py::arg("impl") = 0, py::arg("k_scale") = py::none(),
        py::arg("v_scale") = py::none());
  m.def("sgemm", &sgemm, "FP32 matmul, variant 0 to 4");
  m.def("rmsnorm", &rmsnorm, "RMSNorm, optionally residual += x first", py::arg("x"), py::arg("w"),
        py::arg("eps"), py::arg("residual") = py::none());
  m.def("rope", &rope, "Rotary position embeddings in place (rotate half layout)");
  m.def("silu_mul", &silu_mul, "silu(gate) * up for gu = [gate, up] along the last dim");
  m.def("extend_attention", &extend_attention, "Attention for new tokens over a paged KV cache",
        py::arg("q"), py::arg("key_cache"), py::arg("value_cache"), py::arg("block_tables"),
        py::arg("cu_seqlens_q"), py::arg("context_lens"), py::arg("max_q"), py::arg("impl") = 0,
        py::arg("k_scale") = py::none(), py::arg("v_scale") = py::none());
  m.def("gemv_linear", &gemv_linear, "Linear layer for 1 to 8 rows, weights as [N, K] rows, int8 or fp",
        py::arg("x"), py::arg("w"), py::arg("scale") = py::none(), py::arg("bias") = py::none(),
        py::arg("gelu") = false);
}
