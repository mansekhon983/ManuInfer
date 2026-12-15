"""OpenAI-compatible HTTP server: /v1/completions, /v1/chat/completions and
/v1/models, with streaming (server-sent events).

    python -m manuinfer.server --model Qwen/Qwen2.5-0.5B-Instruct --port 8000

The engine runs in one background thread that owns the GPU. HTTP handlers hand
it requests through a queue, and it sends the new tokens of every step back to
each request's asyncio queue. Text is detokenized incrementally: each update
sends only the new characters, and holds back a trailing partial UTF-8
character until the next token completes it.
"""

import argparse
import asyncio
import json
import queue
import threading
import time
import uuid

import torch
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from manuinfer.engine import Engine, SamplingParams


class AsyncEngine:
    """Runs Engine.step() in a background thread and routes results to asyncio queues."""

    def __init__(self, engine):
        self.engine = engine
        self.commands = queue.Queue()
        self.listeners = {}  # seq_id -> (event loop, asyncio.Queue)
        self.wake = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while True:
            if not self.engine.has_work():
                self.wake.wait()
                self.wake.clear()
            while not self.commands.empty():
                cmd = self.commands.get()
                if cmd[0] == "add":
                    _, ids, params, loop, q, reply = cmd
                    sid = self.engine.add_request(ids, params)
                    self.listeners[sid] = (loop, q)
                    reply.put(sid)
                else:
                    sid = cmd[1]
                    self.engine.abort(sid)
                    self.listeners.pop(sid, None)
            if not self.engine.has_work():
                continue
            with torch.inference_mode():
                outputs = self.engine.step()
            for o in outputs:
                target = self.listeners.get(o.seq_id)
                if target is None:
                    continue
                loop, q = target
                if o.finished:
                    seq = self.engine.finished.pop(o.seq_id)
                    self.listeners.pop(o.seq_id, None)
                    o = (o, seq)
                loop.call_soon_threadsafe(q.put_nowait, o)

    async def submit(self, ids, params):
        loop = asyncio.get_running_loop()
        q = asyncio.Queue()
        reply = queue.Queue()
        self.commands.put(("add", ids, params, loop, q, reply))
        self.wake.set()
        sid = await loop.run_in_executor(None, reply.get)
        return sid, q

    def abort(self, sid):
        self.commands.put(("abort", sid))
        self.wake.set()


class Detokenizer:
    """Turns a growing list of tokens into text deltas."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.tokens = []
        self.sent = 0  # characters already sent

    def add(self, new_tokens, final=False, stop_text_len=None):
        self.tokens += new_tokens
        text = self.tok.decode(self.tokens, skip_special_tokens=True)
        if stop_text_len is not None:
            text = text[:stop_text_len]
        elif not final and text.endswith("�"):
            text = text[:-1]  # wait for the rest of a multi-byte character
        delta = text[self.sent:]
        self.sent = max(self.sent, len(text))
        return delta


def sampling_from_request(body, default_max):
    stop = body.get("stop") or ()
    if isinstance(stop, str):
        stop = (stop,)
    return SamplingParams(
        max_new_tokens=int(body.get("max_tokens") or body.get("max_completion_tokens") or default_max),
        temperature=float(body.get("temperature", 1.0) if body.get("temperature") is not None else 1.0),
        top_p=float(body.get("top_p", 1.0) or 1.0),
        top_k=int(body.get("top_k", 0) or 0),
        frequency_penalty=float(body.get("frequency_penalty", 0.0) or 0.0),
        presence_penalty=float(body.get("presence_penalty", 0.0) or 0.0),
        repetition_penalty=float(body.get("repetition_penalty", 1.0) or 1.0),
        stop=tuple(stop),
        stop_token_ids=tuple(body.get("stop_token_ids") or ()),
        ignore_eos=bool(body.get("ignore_eos", False)),
        seed=body.get("seed"),
    )


def build_app(async_engine, tokenizer, model_name, default_max_tokens=256):
    app = FastAPI(title="ManuInfer")

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "ManuInfer"}]}

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    async def run(ids, params, chat, stream):
        rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
        created = int(time.time())
        kind = "chat.completion" if chat else "text_completion"
        max_len = async_engine.engine.max_len
        if len(ids) + 1 >= max_len:
            return JSONResponse({"error": {"message": f"prompt is {len(ids)} tokens, the limit is {max_len - 1}"}},
                                status_code=400)
        sid, q = await async_engine.submit(ids, params)
        detok = Detokenizer(tokenizer)

        def choice(delta_text, finish):
            if chat:
                body = {"delta": {"content": delta_text}} if delta_text or finish is None else {"delta": {}}
                return {"index": 0, **body, "finish_reason": finish}
            return {"index": 0, "text": delta_text, "finish_reason": finish}

        if stream:
            async def events():
                done = False
                try:
                    if chat:
                        first = {"id": rid, "object": kind + ".chunk", "created": created, "model": model_name,
                                 "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}
                        yield f"data: {json.dumps(first)}\n\n"
                    while True:
                        item = await q.get()
                        out, seq = item if isinstance(item, tuple) else (item, None)
                        delta = detok.add(out.new_tokens, final=out.finished,
                                          stop_text_len=seq.stop_text_len if seq else None)
                        finish = out.finish_reason if out.finished else None
                        if delta or finish:
                            chunk = {"id": rid, "object": kind + (".chunk" if chat else ""), "created": created,
                                     "model": model_name, "choices": [choice(delta, finish)]}
                            yield f"data: {json.dumps(chunk)}\n\n"
                        if out.finished:
                            done = True
                            break
                    yield "data: [DONE]\n\n"
                finally:
                    if not done:  # the client went away before the end
                        async_engine.abort(sid)

            return StreamingResponse(events(), media_type="text/event-stream")

        while True:
            item = await q.get()
            if isinstance(item, tuple):
                out, seq = item
                break
        text = tokenizer.decode(seq.output, skip_special_tokens=True)
        if seq.stop_text_len is not None:
            text = text[:seq.stop_text_len]
        usage = {"prompt_tokens": len(ids), "completion_tokens": seq.num_generated,
                 "total_tokens": len(ids) + seq.num_generated}
        if chat:
            ch = {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": seq.finish_reason}
        else:
            ch = {"index": 0, "text": text, "finish_reason": seq.finish_reason}
        return {"id": rid, "object": kind, "created": created, "model": model_name, "choices": [ch], "usage": usage}

    @app.post("/v1/completions")
    async def completions(request: Request):
        body = await request.json()
        prompt = body.get("prompt", "")
        if isinstance(prompt, list) and prompt and isinstance(prompt[0], int):
            ids = prompt
        elif isinstance(prompt, str):
            ids = tokenizer(prompt)["input_ids"]
        else:
            return JSONResponse({"error": {"message": "prompt must be a string or a list of token ids"}},
                                status_code=400)
        if not ids:
            return JSONResponse({"error": {"message": "empty prompt"}}, status_code=400)
        return await run(ids, sampling_from_request(body, default_max_tokens), chat=False,
                         stream=bool(body.get("stream", False)))

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        messages = body.get("messages") or []
        ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
        return await run(list(ids), sampling_from_request(body, default_max_tokens), chat=True,
                         stream=bool(body.get("stream", False)))

    return app


def load(model_name, dtype=torch.float16, max_len=4096, use_custom_kernels=True):
    """Load a GPT-2 or Llama style model by Hugging Face name."""
    from transformers import AutoConfig, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if AutoConfig.from_pretrained(model_name).model_type == "gpt2":
        from manuinfer.model import GPT2
        model = GPT2.from_pretrained(model_name, dtype=dtype, use_custom_kernels=use_custom_kernels)
    else:
        from manuinfer.llama import Llama
        model = Llama.from_pretrained(model_name, dtype=dtype, max_len=max_len, use_custom_kernels=use_custom_kernels)
    return model, tokenizer


def main():
    ap = argparse.ArgumentParser(description="OpenAI-compatible server for ManuInfer")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--num-blocks", type=int, default=2048)
    ap.add_argument("--max-batch", type=int, default=64)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--int8-kv", action="store_true", help="int8 KV cache")
    ap.add_argument("--weight-bits", type=int, choices=[16, 8, 4], default=16,
                    help="8 or 4 for quantized weights in small decode batches")
    ap.add_argument("--speculative", choices=["ngram"], default=None)
    ap.add_argument("--no-cuda-graphs", action="store_true")
    ap.add_argument("--no-prefix-caching", action="store_true")
    args = ap.parse_args()

    import uvicorn

    model, tokenizer = load(args.model, max_len=args.max_len)
    if args.weight_bits != 16:
        model.enable_quantized_weights(args.weight_bits)
    engine = Engine(model, num_blocks=args.num_blocks, max_batch=args.max_batch,
                    cuda_graphs=not args.no_cuda_graphs, kv_dtype=torch.int8 if args.int8_kv else None,
                    enable_prefix_caching=not args.no_prefix_caching, speculative=args.speculative,
                    tokenizer=tokenizer)
    app = build_app(AsyncEngine(engine), tokenizer, args.model)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
