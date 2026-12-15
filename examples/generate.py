"""Generate text from a few prompts with the engine.

python examples/generate.py "The meaning of life is" "GPUs are fast because" --max-new-tokens 40
"""

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from manuinfer.engine import Engine, SamplingParams  # noqa: E402
from manuinfer.model import GPT2  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompts", nargs="*", default=["The meaning of life is", "GPUs are fast because"])
    ap.add_argument("--model", default="gpt2", help="gpt2, gpt2-medium, gpt2-large or gpt2-xl")
    ap.add_argument("--max-new-tokens", type=int, default=50)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--no-graphs", action="store_true")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    model = GPT2.from_pretrained(args.model, dtype=torch.float16)
    engine = Engine(model, num_blocks=512, max_batch=16, cuda_graphs=not args.no_graphs)
    params = SamplingParams(max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_k=args.top_k)

    prompts = [tok(p)["input_ids"] for p in args.prompts]
    t0 = time.perf_counter()
    outputs = engine.generate(prompts, params)
    elapsed = time.perf_counter() - t0
    for text, out in zip(args.prompts, outputs):
        print(f"\n>>> {text}{tok.decode(out)}")
    n = sum(len(o) for o in outputs)
    print(f"\n{n} tokens in {elapsed:.2f} s")


if __name__ == "__main__":
    main()
