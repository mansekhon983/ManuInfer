import torch


def cuda_time_ms(fn, warmup=10, iters=None, target_ms=300):
    """Median time of fn() in milliseconds, measured with CUDA events.

    A short kernel can finish before the CPU has launched the next one, and then
    the events measure the launch overhead instead of the kernel. So when one
    call takes under 0.1 ms, each measurement times a run of back to back calls
    and divides by their number. If iters is not given, it is picked so the run
    takes about target_ms."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    torch.cuda.synchronize()
    one = max(start.elapsed_time(end), 1e-3)
    inner = 1 if one >= 0.1 else 20
    if iters is None:
        iters = max(3, min(200, int(target_ms / (one * inner))))
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(inner):
            fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / inner)
    times.sort()
    return times[len(times) // 2]


def print_table(headers, rows):
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
    line = "| " + " | ".join(str(h).ljust(w) for h, w in zip(headers, widths)) + " |"
    print(line)
    print("|" + "|".join("-" * (w + 2) for w in widths) + "|")
    for r in rows:
        print("| " + " | ".join(str(c).ljust(w) for c, w in zip(r, widths)) + " |")
    print()
