"""Chat in the terminal with streaming output.

    pixi run python examples/chat.py --model Qwen/Qwen2.5-0.5B-Instruct

Every turn sends the whole conversation again. With prefix caching the earlier
turns are already in the KV cache, so only the new message is computed: the
line after each reply shows how many prompt tokens came from the cache.
Type /reset to clear the history, /quit to leave.
"""

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from manuinfer.engine import Engine, SamplingParams  # noqa: E402
from manuinfer.server import Detokenizer, load  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--system", default="You are a helpful assistant.")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--weight-bits", type=int, choices=[16, 8, 4], default=16)
    args = ap.parse_args()

    model, tok = load(args.model)
    if args.weight_bits != 16:
        model.enable_quantized_weights(args.weight_bits)
    engine = Engine(model, num_blocks=1024, max_batch=4, cuda_graphs=True, tokenizer=tok)
    params = SamplingParams(max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=args.top_p)
    history = [{"role": "system", "content": args.system}]
    print(f"{args.model} ready. /reset clears the history, /quit leaves.")

    while True:
        try:
            user = input("\nyou> ").strip()
        except EOFError:
            break
        if user == "/quit":
            break
        if user == "/reset":
            history = history[:1]
            continue
        if not user:
            continue
        history.append({"role": "user", "content": user})
        ids = tok.apply_chat_template(history, add_generation_prompt=True, tokenize=True)
        ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
        sid = engine.add_request(ids, params)
        detok = Detokenizer(tok)
        print("bot> ", end="", flush=True)
        t0 = time.perf_counter()
        n = 0
        with torch.inference_mode():
            while engine.has_work():
                for out in engine.step():
                    n += len(out.new_tokens)
                    seq = engine.finished.get(sid) if out.finished else None
                    print(detok.add(out.new_tokens, final=out.finished,
                                    stop_text_len=seq.stop_text_len if seq else None), end="", flush=True)
        seq = engine.finished.pop(sid)
        dt = time.perf_counter() - t0
        reply = tok.decode(seq.output, skip_special_tokens=True)
        history.append({"role": "assistant", "content": reply})
        print(f"\n[{n} tokens, {n / dt:.0f} tokens/s, {seq.num_cached_prompt} of {len(ids)} prompt tokens "
              f"from the prefix cache]")


if __name__ == "__main__":
    main()
