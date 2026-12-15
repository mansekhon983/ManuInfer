"""End to end checks on real GPT-2 weights (downloaded from Hugging Face on the
first run)."""

import copy

import pytest
import torch

from manuinfer.engine import Engine, SamplingParams
from manuinfer.model import GPT2

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "In a shocking finding, scientists discovered a herd of unicorns living in",
    "GPUs are fast because",
    "Once upon a time",
]


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("gpt2")


@pytest.fixture(scope="module")
def hf32():
    from transformers import GPT2LMHeadModel

    return GPT2LMHeadModel.from_pretrained("gpt2").cuda().eval()


@pytest.fixture(scope="module")
def model32():
    return GPT2.from_pretrained("gpt2", dtype=torch.float32)


@pytest.fixture(scope="module")
def model16():
    return GPT2.from_pretrained("gpt2", dtype=torch.float16)


def hf_greedy(hf, ids, n):
    x = torch.tensor([ids], device="cuda")
    out = hf.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=n, do_sample=False,
                      pad_token_id=50256)
    return out[0, len(ids):].tolist()


def test_prefill_logits_match_hf(tok, hf32, model32):
    ids = tok(PROMPTS[2])["input_ids"]
    eng = Engine(model32, num_blocks=64)
    slots = torch.arange(len(ids), device="cuda") + eng.block_size  # blocks 1.. in order
    logits = model32.prefill_one(torch.tensor(ids, device="cuda"), eng.kv_caches, slots)
    with torch.no_grad():
        ref = hf32(torch.tensor([ids], device="cuda")).logits[0, -1]
    torch.testing.assert_close(logits, ref, atol=1e-3, rtol=1e-3)


def test_engine_matches_hf_greedy(tok, hf32, model32):
    prompts = [tok(p)["input_ids"] for p in PROMPTS]
    params = SamplingParams(max_new_tokens=24, ignore_eos=True)
    out = Engine(model32, num_blocks=256).generate(prompts, params)
    for ids, got in zip(prompts, out):
        assert got == hf_greedy(hf32, ids, 24)


def test_custom_kernels_match_stock_pytorch(tok, model16):
    # Same weights, run once on our kernels and once on stock PyTorch ops.
    stock = copy.copy(model16)
    stock.custom = False
    prompts = [tok(p)["input_ids"] for p in PROMPTS]
    e1, e2 = Engine(model16, num_blocks=128), Engine(stock, num_blocks=128)
    for ids in prompts:
        t = torch.tensor(ids, device="cuda")
        slots = torch.arange(len(ids), device="cuda") + 16
        torch.testing.assert_close(model16.prefill_one(t, e1.kv_caches, slots),
                                   stock.prefill_one(t, e2.kv_caches, slots), atol=0.05, rtol=0.01)


def test_cuda_graphs_give_same_tokens(tok, model32):
    prompts = [tok(p)["input_ids"] for p in PROMPTS * 3]  # 15 requests, so graph padding is used
    params = SamplingParams(max_new_tokens=20, ignore_eos=True)
    plain = Engine(model32, num_blocks=256, max_batch=16).generate(prompts, params)
    graphs = Engine(model32, num_blocks=256, max_batch=16, cuda_graphs=True).generate(prompts, params)
    assert plain == graphs


def test_preemption_gives_same_tokens(tok, model32):
    prompts = [tok(p)["input_ids"] for p in PROMPTS]
    params = SamplingParams(max_new_tokens=40, ignore_eos=True)
    roomy = Engine(model32, num_blocks=256).generate(prompts, params)
    # Each request needs about 4 blocks of 16 tokens by the end, so 10 blocks
    # cannot hold all five and the engine has to preempt and recompute.
    tight = Engine(model32, num_blocks=10)
    assert tight.generate(prompts, params) == roomy
    assert tight.num_preemptions > 0


def test_sampling_runs_and_stops(tok, model16):
    eng = Engine(model16, num_blocks=128, cuda_graphs=True, max_batch=8)
    prompts = [tok(p)["input_ids"] for p in PROMPTS]
    out = eng.generate(prompts, SamplingParams(max_new_tokens=30, temperature=0.8, top_k=40))
    assert all(1 <= len(o) <= 30 for o in out)
    assert eng.allocator.num_free == 127  # every block came back


def test_int8_weights(tok):
    model = GPT2.from_pretrained("gpt2", dtype=torch.float16).enable_int8_weights()
    fp16 = GPT2.from_pretrained("gpt2", dtype=torch.float16)
    prompts = [tok(p)["input_ids"] for p in PROMPTS]
    params = SamplingParams(max_new_tokens=20, ignore_eos=True)
    # The int8 path must be deterministic and work with CUDA graphs.
    a = Engine(model, num_blocks=128, max_batch=8).generate(prompts, params)
    b = Engine(model, num_blocks=128, max_batch=8, cuda_graphs=True).generate(prompts, params)
    assert a == b
    # The decode logits stay close to the fp16 model's.
    e1, e2 = Engine(model, num_blocks=64), Engine(fp16, num_blocks=64)
    ids = torch.tensor(prompts[2], device="cuda")
    T = len(ids)
    cache_slots = torch.arange(T, device="cuda") + 16
    for m, e in ((model, e1), (fp16, e2)):
        m.prefill_one(ids[:-1], e.kv_caches, cache_slots[:-1])
    args = (ids[-1:], torch.tensor([T - 1], device="cuda"))
    tables = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32, device="cuda")
    ctx = torch.tensor([T], dtype=torch.int32, device="cuda")
    l1 = model.decode(*args, e1.kv_caches, cache_slots[-1:], tables, ctx).float()
    l2 = fp16.decode(*args, e2.kv_caches, cache_slots[-1:], tables, ctx).float()
    assert torch.nn.functional.cosine_similarity(l1, l2).item() > 0.999
    assert l1.argmax() == l2.argmax()
