"""Predict a batching experiment without the model: scheduling depends only on each request's output length.

Every running request makes exactly one token per step (the prefill step makes the first), so a request with m
outputs occupies m steps. From the lengths alone this gives steps, mean batch (= total tokens / steps) and
latency in steps. Times then follow from a fitted step-time model t(b) = a + c*b:  total = a*steps + c*tokens.

Usage:
    uv run python experiments/simulate.py               # the batching.py workload: modes, then admission orders
"""
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from experiments.batching import workload       # noqa: E402


def static(lengths, batch):
    """Batches of `batch` in order; each lasts as long as its longest request. Returns steps, finish step of each."""
    steps, finish = 0, []
    for i in range(0, len(lengths), batch):
        group = lengths[i:i + batch]
        finish += [steps + m for m in group]
        steps += max(group)
    return steps, finish


def continuous(lengths, batch):
    """Refill free places every step from the front of the queue, as Scheduler does when only max_num_seqs binds."""
    waiting, running, steps, finish = list(lengths), [], 0, []
    while waiting or running:
        while waiting and len(running) < batch:
            running.append(waiting.pop(0))
        steps += 1
        running = [r - 1 for r in running]
        finish += [steps] * running.count(0)
        running = [r for r in running if r > 0]
    return steps, finish


def summary(name, steps, finish, tokens):
    finish = sorted(finish)
    print(f"{name:32} {steps:5} steps  mean batch {tokens / steps:5.1f}  latency mean {statistics.mean(finish):4.0f}"
          f"  p90 {finish[int(0.9 * len(finish))]:4}  max {finish[-1]:4}  (in steps)")


def main(batch=16):
    requests = workload(64)
    lengths = [m for _, m in requests]
    tokens = sum(lengths)
    print(f"{len(lengths)} requests, {tokens} output tokens, batch {batch}; lower bound {tokens / batch:.0f} steps\n")

    print("Batching mode:")
    summary("static", *static(lengths, batch), tokens)
    summary("continuous", *continuous(lengths, batch), tokens)

    print("\nAdmission order, continuous (the sorted orders use the true output length, unknown to a real server):")
    orders = {
        "arrival order (FCFS)": lengths,
        "shortest output first": sorted(lengths),
        "longest output first": sorted(lengths, reverse=True),
        "shortest prompt first": [m for _, m in sorted(requests, key=lambda r: len(r[0]))],
    }
    for name, order in orders.items():
        summary(name, *continuous(order, batch), tokens)


if __name__ == "__main__":
    main()
