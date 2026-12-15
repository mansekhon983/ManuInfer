"""End to end checks for Llama style models (Qwen2.5, TinyLlama) and for the
engine features: prefix caching, chunked prefill, speculative decoding,
sampling options and stop conditions. Weights come from Hugging Face on the
first run."""

import pytest
import torch

from manuinfer.engine import Engine, SamplingParams, ngram_proposal
from manuinfer.llama import Llama

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

QWEN = "Qwen/Qwen2.5-0.5B-Instruct"
TINYLLAMA = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "List three uses of a GPU:",
    "Once upon a time",
]


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(QWEN)


@pytest.fixture(scope="module")
def qwen32():
    return Llama.from_pretrained(QWEN, dtype=torch.float32, max_len=2048)


@pytest.fixture(scope="module")
def qwen16():
    return Llama.from_pretrained(QWEN, dtype=torch.float16, max_len=2048)


def hf_greedy(name, prompts, n):
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).cuda().eval()
    eos = hf.generation_config.eos_token_id
    pad = eos[0] if isinstance(eos, list) else eos
    out = []
    for ids in prompts:
        x = torch.tensor([ids], device="cuda")
        g = hf.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=n, min_new_tokens=n,
                        do_sample=False, pad_token_id=pad, repetition_penalty=1.0)
        # (Qwen's generation_config.json sets repetition_penalty 1.05, which
        # generate() applies even with do_sample=False. Plain greedy is wanted here.)
        out.append(g[0, len(ids):].tolist())
    del hf
    torch.cuda.empty_cache()
    return out


def test_qwen_logits_match_hf(tok, qwen32):
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(QWEN, dtype=torch.float32).cuda().eval()
    ids = tok("A short sentence about graphics cards and memory bandwidth.")["input_ids"]
    eng = Engine(qwen32, num_blocks=64)
    seq_id = eng.add_request(ids, SamplingParams(max_new_tokens=1))
    T = len(ids)
    bs = eng.block_size
    blocks = list(range(1, (T + bs - 1) // bs + 1))
    dev = "cuda"
    slots = torch.tensor([blocks[p // bs] * bs + p % bs for p in range(T)], device=dev)
    logits = qwen32.extend(torch.tensor(ids, device=dev), torch.arange(T, device=dev), eng.kv_caches, slots,
                           torch.tensor([blocks], dtype=torch.int32, device=dev),
                           torch.tensor([0, T], dtype=torch.int32, device=dev),
                           torch.tensor([T], dtype=torch.int32, device=dev), T,
                           torch.arange(T, device=dev))
    with torch.no_grad():
        expect = hf(torch.tensor([ids], device=dev)).logits[0]
    torch.testing.assert_close(logits, expect, atol=2e-3, rtol=2e-3)
    del hf, seq_id


@pytest.mark.parametrize("name", [QWEN, TINYLLAMA])
def test_greedy_matches_hf(name):
    from transformers import AutoTokenizer

    t = AutoTokenizer.from_pretrained(name)
    prompts = [t(p)["input_ids"] for p in PROMPTS]
    expect = hf_greedy(name, prompts, 20)
    model = Llama.from_pretrained(name, dtype=torch.float32, max_len=2048)
    got = Engine(model, num_blocks=128).generate(prompts, SamplingParams(max_new_tokens=20, ignore_eos=True))
    assert got == expect


def test_fp16_custom_matches_stock(tok, qwen16):
    import copy

    stock = copy.copy(qwen16)
    stock.custom = False
    prompts = [tok(p)["input_ids"] for p in PROMPTS]
    params = SamplingParams(max_new_tokens=12, ignore_eos=True)
    a = Engine(qwen16, num_blocks=128).generate(prompts, params)
    b = Engine(stock, num_blocks=128).generate(prompts, params)
    # fp16 rounding differs between the two, so allow a late divergence
    same_start = sum(x[:6] == y[:6] for x, y in zip(a, b))
    assert same_start >= len(prompts) - 1


def long_prompts(tok):
    shared = tok("You are a helpful assistant that answers in one short sentence. " * 8)["input_ids"]
    return [shared + tok(q)["input_ids"] for q in ("What is a GPU?", "What is a CPU?", "What is RAM?")]


def test_prefix_caching_gives_same_tokens(tok, qwen32):
    prompts = long_prompts(tok)
    params = SamplingParams(max_new_tokens=16, ignore_eos=True)
    plain = Engine(qwen32, num_blocks=256, enable_prefix_caching=False).generate(prompts, params)
    eng = Engine(qwen32, num_blocks=256, enable_prefix_caching=True)
    first = eng.generate(prompts[:1], params)
    rest = eng.generate(prompts[1:], params)  # these share the long prefix with the first
    assert first + rest == plain
    assert eng.allocator.hits > 0
    assert eng.allocator.num_free == 255


def test_chunked_prefill_gives_same_tokens(tok, qwen32):
    prompts = long_prompts(tok) + [tok(p)["input_ids"] for p in PROMPTS]
    params = SamplingParams(max_new_tokens=16, ignore_eos=True)
    big = Engine(qwen32, num_blocks=256, max_num_batched_tokens=4096).generate(prompts, params)
    small = Engine(qwen32, num_blocks=256, max_num_batched_tokens=24).generate(prompts, params)
    assert small == big


def test_ngram_proposal():
    assert ngram_proposal([1, 2, 3, 4, 9, 1, 2, 3], 3) == [4, 9, 1]
    assert ngram_proposal([5, 6, 7], 2) == []


def test_speculative_gives_same_tokens(tok, qwen32):
    # Text that repeats, so the n-gram guesses are often right.
    text = "Copy this list exactly: apple, banana, cherry, apple, banana, cherry, apple, banana,"
    prompts = [tok(text)["input_ids"]] + [tok(p)["input_ids"] for p in PROMPTS]
    params = SamplingParams(max_new_tokens=24, ignore_eos=True)
    plain = Engine(qwen32, num_blocks=256).generate(prompts, params)
    eng = Engine(qwen32, num_blocks=256, speculative="ngram", num_spec_tokens=4)
    assert eng.generate(prompts, params) == plain
    assert eng.spec_accepted > 0


def test_cuda_graphs_and_int8_cache_run(tok, qwen16):
    prompts = [tok(p)["input_ids"] for p in PROMPTS * 3]
    params = SamplingParams(max_new_tokens=16, ignore_eos=True)
    plain = Engine(qwen16, num_blocks=256, max_batch=16).generate(prompts, params)
    graphs = Engine(qwen16, num_blocks=256, max_batch=16, cuda_graphs=True).generate(prompts, params)
    assert plain == graphs
    q8 = Engine(qwen16, num_blocks=256, max_batch=16, kv_dtype=torch.int8).generate(prompts, params)
    # The int8 cache is lossier on Qwen2.5 than on GPT-2 (some key channels are
    # very large, see the README), so only check that most outputs start the same.
    assert sum(a[:4] == b[:4] for a, b in zip(q8, plain)) >= len(prompts) // 2


def test_sampling_options(tok, qwen16):
    ids = [tok("Write a word:")["input_ids"]] * 4
    eng = Engine(qwen16, num_blocks=128)
    p = SamplingParams(max_new_tokens=10, temperature=0.9, top_p=0.9, top_k=50, seed=7, ignore_eos=True)
    a = eng.generate(ids[:1], p)
    b = eng.generate(ids[:1], p)
    assert a == b  # same seed, same tokens
    # A strong repetition penalty stops the model from repeating any earlier token.
    rp = SamplingParams(max_new_tokens=12, repetition_penalty=100.0, ignore_eos=True)
    out = eng.generate(ids[:1], rp)[0]
    assert len(set(out)) == len(out)
    # Penalized and plain rows can share a batch.
    mixed = [eng.add_request(ids[0], rp), eng.add_request(ids[0], SamplingParams(max_new_tokens=12, ignore_eos=True))]
    while eng.has_work():
        eng.step()
    assert len(eng.finished.pop(mixed[0]).output) == 12


def test_stop_conditions(tok, qwen16):
    ids = tok("Count: 1, 2, 3,")["input_ids"]
    eng = Engine(qwen16, num_blocks=128, tokenizer=tok)
    full = eng.generate([ids], SamplingParams(max_new_tokens=20, ignore_eos=True))[0]
    stop_id = full[3]
    sid = eng.add_request(ids, SamplingParams(max_new_tokens=20, stop_token_ids=(stop_id,), ignore_eos=True))
    while eng.has_work():
        eng.step()
    seq = eng.finished.pop(sid)
    assert seq.output == full[:full.index(stop_id) + 1] and seq.finish_reason == "stop"
    text = tok.decode(full)
    stop_str = text[len(text) // 2:len(text) // 2 + 2]
    sid = eng.add_request(ids, SamplingParams(max_new_tokens=20, stop=(stop_str,), ignore_eos=True))
    while eng.has_work():
        eng.step()
    seq = eng.finished.pop(sid)
    assert seq.finish_reason == "stop" and stop_str in tok.decode(seq.output)
    assert tok.decode(seq.output)[:seq.stop_text_len] == text[:seq.stop_text_len]


def test_streaming_outputs(tok, qwen16):
    eng = Engine(qwen16, num_blocks=128)
    sid = eng.add_request(tok("Hello")["input_ids"], SamplingParams(max_new_tokens=8, ignore_eos=True))
    streamed, done = [], False
    while eng.has_work():
        for o in eng.step():
            assert o.seq_id == sid
            streamed += o.new_tokens
            done = o.finished
    assert done and streamed == eng.finished.pop(sid).output
