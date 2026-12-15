"""The OpenAI-compatible server, run for real with uvicorn on a free port and
called with urllib."""

import json
import socket
import threading
import time
import urllib.error
import urllib.request

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

QWEN = "Qwen/Qwen2.5-0.5B-Instruct"


@pytest.fixture(scope="module")
def server():
    import uvicorn

    from manuinfer.engine import Engine
    from manuinfer.server import AsyncEngine, build_app, load

    model, tok = load(QWEN, max_len=2048)
    engine = Engine(model, num_blocks=512, max_batch=16, cuda_graphs=True, tokenizer=tok)
    app = build_app(AsyncEngine(engine), tok, QWEN)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=srv.run, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            urllib.request.urlopen(base + "/health")
            break
        except OSError:
            time.sleep(0.1)
    yield base, model, tok
    srv.should_exit = True


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def post_stream(url, body):
    req = urllib.request.Request(url, data=json.dumps({**body, "stream": True}).encode(),
                                 headers={"Content-Type": "application/json"})
    chunks = []
    with urllib.request.urlopen(req) as r:
        for line in r:
            line = line.decode().strip()
            if line.startswith("data: ") and line != "data: [DONE]":
                chunks.append(json.loads(line[6:]))
            elif line == "data: [DONE]":
                chunks.append("DONE")
    return chunks


def test_models(server):
    base, _, _ = server
    with urllib.request.urlopen(base + "/v1/models") as r:
        assert json.loads(r.read())["data"][0]["id"] == QWEN


def test_completion_matches_engine(server):
    from manuinfer.engine import Engine, SamplingParams

    base, model, tok = server
    prompt = "The three primary colors are"
    out = post(base + "/v1/completions", {"prompt": prompt, "max_tokens": 16, "temperature": 0, "ignore_eos": True})
    ids = Engine(model, num_blocks=64).generate([tok(prompt)["input_ids"]],
                                               SamplingParams(max_new_tokens=16, ignore_eos=True))[0]
    assert out["choices"][0]["text"] == tok.decode(ids, skip_special_tokens=True)
    assert out["usage"]["completion_tokens"] == 16 and out["choices"][0]["finish_reason"] == "length"


def test_streaming_adds_up(server):
    base, _, _ = server
    body = {"prompt": "Write a haiku about memory bandwidth:", "max_tokens": 24, "temperature": 0}
    full = post(base + "/v1/completions", body)["choices"][0]["text"]
    chunks = post_stream(base + "/v1/completions", body)
    assert chunks[-1] == "DONE"
    assert "".join(c["choices"][0]["text"] for c in chunks[:-1]) == full
    assert len(chunks) > 3  # it really streamed


def test_chat(server):
    base, _, _ = server
    body = {"messages": [{"role": "user", "content": "Say hello in French."}], "max_tokens": 20, "temperature": 0}
    out = post(base + "/v1/chat/completions", body)
    text = out["choices"][0]["message"]["content"]
    assert out["choices"][0]["message"]["role"] == "assistant" and text
    chunks = post_stream(base + "/v1/chat/completions", body)
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks[1:-1]) == text


def test_stop_string(server):
    base, _, _ = server
    body = {"prompt": "Count from one to ten: one, two, three,", "max_tokens": 30, "temperature": 0,
            "ignore_eos": True}
    full = post(base + "/v1/completions", body)["choices"][0]["text"]
    word = "six" if "six" in full else full.split()[2]
    out = post(base + "/v1/completions", {**body, "stop": [word]})["choices"][0]
    assert out["finish_reason"] == "stop" and out["text"] == full[:full.index(word)]


def test_concurrent_requests(server):
    base, _, _ = server
    results = [None] * 8

    def go(i):
        results[i] = post(base + "/v1/completions", {"prompt": f"Fact number {i}:", "max_tokens": 12,
                                                     "temperature": 0.7, "seed": i})

    threads = [threading.Thread(target=go, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert all(r and r["choices"][0]["text"] is not None for r in results)


def test_bad_request(server):
    base, _, _ = server
    with pytest.raises(urllib.error.HTTPError) as e:
        post(base + "/v1/completions", {"prompt": {"not": "valid"}})
    assert e.value.code == 400
