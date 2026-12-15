"""Draws docs/figure.svg for the README from benchmark results.

The numbers are copied from the output of:
  python bench/bench_engine.py                        (GPT-2)
  python bench/bench_models.py --model Qwen/Qwen2.5-0.5B-Instruct
  python bench/bench_models.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0
on an RTX 2070. Rerun those and update the numbers here if anything changes.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MODELS = ["GPT-2\n124M", "Qwen2.5\n0.5B", "TinyLlama\n1.1B"]
# output tokens/s, 128 requests at once (ManuInfer: our kernels + CUDA graphs, fp16 KV cache)
THROUGHPUT = {"Hugging Face": [1214, 714, 668], "ManuInfer": [10904, 3662, 1618]}
# ms per token, one request (ManuInfer: fp16 weights)
LATENCY = {"Hugging Face": [6.83, 19.47, 17.38], "ManuInfer": [1.14, 3.41, 6.40]}
COLORS = {"Hugging Face": "#9aa5b1", "ManuInfer": "#2f6fdf"}


def panel(ax, data, title, fmt):
    width = 0.38
    for k, (name, vals) in enumerate(data.items()):
        xs = [i + (k - 0.5) * width for i in range(len(MODELS))]
        bars = ax.bar(xs, vals, width, label=name, color=COLORS[name])
        for b, v in zip(bars, vals):
            ax.annotate(fmt(v), (b.get_x() + b.get_width() / 2, b.get_height()), ha="center", va="bottom",
                        fontsize=8, xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels(MODELS, fontsize=9)
    ax.set_title(title, fontsize=10, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=8)


def main():
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4))
    panel(a, THROUGHPUT, "Throughput, 128 requests (tokens/s, higher is better)", lambda v: f"{v:,}")
    panel(b, LATENCY, "One request (ms per token, lower is better)", lambda v: f"{v:.2f}")
    a.legend(frameon=False, fontsize=9)
    fig.suptitle("RTX 2070, fp16", fontsize=9, x=0.99, ha="right", color="#555555")
    fig.tight_layout()
    out = Path(__file__).resolve().parent.parent / "docs" / "figure.svg"
    plt.rcParams["svg.hashsalt"] = "manuinfer"  # stable output between runs
    fig.savefig(out, format="svg", metadata={"Date": None})
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
