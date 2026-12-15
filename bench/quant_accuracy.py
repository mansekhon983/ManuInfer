"""How much do the int8 KV cache and int8 / int4 weights change the output?

    python bench/quant_accuracy.py --model gpt2
    python bench/quant_accuracy.py --model Qwen/Qwen2.5-0.5B-Instruct

Runs the same prompts with greedy decoding and compares the generated tokens to
stock PyTorch with an fp16 cache:
  - our kernels, fp16 (shows the normal amount of fp16 rounding noise)
  - our kernels, int8 cache
  - our kernels, int8 weights, and int4 weights (used for decode steps of up to 8 rows)

All runs use batches of up to 8 sequences, so the int8 weight path is used.

Greedy decoding amplifies tiny differences: once one token differs, the rest of
the text goes a different way. So the table reports how many outputs are
identical, and how far the outputs agree on average before the first
difference.
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from timing import print_table  # noqa: E402
from manuinfer.engine import Engine, SamplingParams  # noqa: E402
from manuinfer.server import load  # noqa: E402

PROMPTS = [
    "The history of the Roman Empire",
    "In computer science, a hash table is",
    "The best way to learn a new language is",
    "Scientists announced today that",
    "Once upon a time in a small village",
    "The main causes of the French Revolution were",
    "To make a good cup of coffee, you need",
    "The stock market fell sharply on Monday after",
    "Photosynthesis is the process by which",
    "My favourite memory from childhood is",
    "The new phone comes with a larger screen and",
    "Climate change affects the oceans by",
    "The recipe calls for two cups of flour,",
    "In the final minutes of the game,",
    "A neural network is trained by",
    "The city council voted to",
]


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


@torch.inference_mode()
def teacher_forced(model, kv_dtype, seqs, n_prompt):
    """Feed each sequence through the decode path one token at a time (batch
    size 1, so the int8 weight kernel is used when enabled). Returns how often
    the model's top token equals the next token of the sequence, and the
    perplexity of the sequences under the model."""
    eng = Engine(model, num_blocks=128, kv_dtype=kv_dtype)
    bs = eng.block_size
    hits, total, nll = 0, 0, 0.0
    dev = "cuda"
    for toks, P in zip(seqs, n_prompt):
        T = len(toks)
        blocks = list(range(1, (T + bs - 1) // bs + 1))
        table = torch.tensor([blocks], dtype=torch.int32, device=dev)
        ids = torch.tensor(toks, device=dev)
        slots = torch.arange(T, device=dev) + bs  # blocks 1, 2, ... in order
        model.extend(ids[:P], torch.arange(P, device=dev), eng.kv_caches, slots[:P], table,
                     torch.tensor([0, P], dtype=torch.int32, device=dev),
                     torch.tensor([P], dtype=torch.int32, device=dev), P, torch.tensor([P - 1], device=dev))
        for p in range(P, T - 1):
            logits = model.decode(ids[p:p + 1], torch.tensor([p], device="cuda"), eng.kv_caches,
                                  slots[p:p + 1], table, torch.tensor([p + 1], dtype=torch.int32, device="cuda"))
            lp = torch.log_softmax(logits[0].float(), -1)
            hits += int(lp.argmax() == ids[p + 1])
            nll -= float(lp[ids[p + 1]])
            total += 1
    return hits / total, float(torch.exp(torch.tensor(nll / total)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    args = ap.parse_args()

    import copy

    # One copy of the weights: the stock model is a shallow copy that runs on
    # PyTorch ops, and the quantized setups switch int8 / int4 copies on and off.
    model, tok = load(args.model)
    stock = copy.copy(model)
    stock.custom = False
    if hasattr(stock, "small_batch_lm_head"):
        stock.small_batch_lm_head = False
    prompts = [tok(p)["input_ids"] for p in PROMPTS]
    n_new = 128
    params = SamplingParams(max_new_tokens=n_new, ignore_eos=True)
    # (name, weight bits, int4 group size, kv cache dtype)
    setups = [("our kernels, fp16", 16, None, None), ("our kernels, int8 cache", 16, None, torch.int8),
              ("our kernels, int8 weights", 8, None, None), ("our kernels, int4 weights, groups of 128", 4, 128, None),
              ("our kernels, int4 weights, groups of 32", 4, 32, None),
              ("our kernels, int8 cache + int4 weights (32)", 4, 32, torch.int8)]

    def set_bits(bits, group):
        model.disable_quantized_weights()
        if bits != 16:
            model.enable_quantized_weights(bits, group or 128)

    base = Engine(stock, num_blocks=512, max_batch=8).generate(prompts, params)
    runs = {}
    for name, bits, group, kv in setups:
        set_bits(bits, group)
        runs[name] = Engine(model, num_blocks=512, max_batch=8, kv_dtype=kv).generate(prompts, params)
        torch.cuda.empty_cache()
    rows = []
    for name, out in runs.items():
        same = sum(o == b for o, b in zip(out, base))
        agree = sum(first_diff(o, b) for o, b in zip(out, base)) / len(base)
        rows.append([name, f"{same} / {len(base)}", f"{agree:.1f} / {n_new}"])
    print(f"{args.model}: {len(prompts)} prompts, {n_new} greedy tokens each, compared to stock PyTorch, fp16.\n")
    print_table(["setup", "identical outputs", "avg tokens before first difference"], rows)

    # Teacher forcing on the reference text (prompt + the stock fp16 output), so
    # one changed token does not change everything after it.
    seqs = [p + o for p, o in zip(prompts, base)]
    n_prompt = [len(p) for p in prompts]
    rows = []
    set_bits(16, None)
    for name, bits, group, kv in [("stock PyTorch, fp16", 16, None, None)] + setups:
        set_bits(bits, group)
        top1, ppl = teacher_forced(stock if name.startswith("stock") else model, kv, seqs, n_prompt)
        rows.append([name, f"{100 * top1:.2f}%", f"{ppl:.4f}"])
        torch.cuda.empty_cache()
    print("Teacher forced on the stock fp16 output, decoding one token at a time.")
    print("top 1 match = how often the model's top token is the next token of that text.\n")
    print_table(["setup", "top 1 match", "perplexity"], rows)


if __name__ == "__main__":
    main()
