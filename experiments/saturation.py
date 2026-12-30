"""Is a serving run saturated? True when work piled up during the run.

An overloaded server falls behind in one of two places, and the test checks both:

1. The waiting queue. When the server can't admit requests as fast as they arrive (the naive server runs one at a
   time), late arrivals wait longer and longer for their first token. Split the arrivals into quarters by arrival
   time and take each quarter's median time to first token, q1..q4. Saturated if it climbs in both halves:
       q3 > 2 q1 + 0.5 s  and  q4 > 2 q2 + 1 s
   (Both halves, because with few requests one burst near the end lifts q4 on its own.)
   Also saturated if the queue jumped early and stayed up: q2, q3 and q4 all above 2 q1 + 1 s. A server overloaded
   from the start grows its queue in the first half, and then q4 > 2 q2 + 1 s fails (multi-turn chat at 8
   conversations/s on our engine: 0.44, 18.7, 27.2, 23.5 s).
2. The backlog. When the server admits everything (fewer than max-num-seqs in flight), the queue stays empty and
   the overload shows up as a growing batch instead: every step gets slower and requests take longer to finish. The
   backlog is the number of requests in the system (arrived, not finished). A server that keeps up holds it level;
   an overloaded one finishes fewer requests than arrive, and the difference piles up. Over the arrival window
   after its first quarter (the system starts empty), saturated if the backlog grew by more than 20% of the requests
   that arrived in that time, and by at least 10 requests (so a tiny run isn't judged on noise):
       backlog(end) - backlog(1/4) > max(10, 0.2 x arrivals)
   In the final run, servers that kept up grew it by under 17%; overloaded ones by 21-76%.

Also saturated: more than 5% of the requests failed, or the run left no results.

Why not "completed at under 80% of the offered rate": that measures the run's tail as much as its queue. The run
lasts until its last request finishes, and a long output that arrives near the end adds tens of seconds, so a server
with no queue at all can complete at 75% of the offered rate (session "final", graphs at 8 req/s: 73% completed,
median TTFT by quarter 0.08, 0.14, 0.16, 0.29 s).

    python3 experiments/saturation.py results/raw/final/sweep-graphs-8.json    # exit 0 if saturated, 1 if not
Standard library only: the session scripts call it with the pod's system python.
"""
import json
import statistics
import sys
from pathlib import Path


def queue_growth(run):
    """Median TTFT of each quarter of the arrivals, in arrival order, in seconds."""
    ok = sorted((r for r in run["requests"] if r["error"] is None), key=lambda r: r["start"])
    ttft = [r["first_token"] - r["start"] for r in ok]
    q = max(1, len(ttft) // 4)
    return [statistics.median(ttft[i * q:(i + 1) * q] if i < 3 else ttft[3 * q:]) for i in range(4)]


def backlog_growth(run):
    """(backlog at a quarter of the arrival window, backlog at its end, requests that arrived in between)"""
    ok = [r for r in run["requests"] if r["error"] is None]
    t0, t1 = min(r["start"] for r in ok), max(r["start"] for r in ok)
    t = t0 + (t1 - t0) / 4
    backlog = lambda when: sum(r["start"] <= when < r["end"] for r in ok)       # noqa: E731
    return backlog(t), backlog(t1), sum(t < r["start"] <= t1 for r in ok)


def saturated(path):
    try:
        run = json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return True
    s = run["summary"]
    if s["completed"] == 0 or s["failed"] > 0.05 * (s["completed"] + s["failed"]):
        return True
    q1, q2, q3, q4 = queue_growth(run)
    if q3 > 2 * q1 + 0.5 and q4 > 2 * q2 + 1.0:
        return True
    if min(q2, q3, q4) > 2 * q1 + 1.0:      # the queue jumped within the first half and never came back down
        return True
    start, end, arrivals = backlog_growth(run)
    return end - start > max(10, 0.2 * arrivals)


if __name__ == "__main__":
    path = sys.argv[1]
    sat = saturated(path)
    try:
        run = json.loads(Path(path).read_text())
        qs, (start, end, arrivals) = queue_growth(run), backlog_growth(run)
        print(f"{Path(path).stem}: median TTFT by quarter {' '.join(f'{x:.2f}' for x in qs)} s; backlog {start} -> "
              f"{end} over {arrivals} arrivals -> {'saturated' if sat else 'keeps up'}")
    except Exception:
        print(f"{Path(path).stem}: no usable results -> saturated")
    sys.exit(0 if sat else 1)
