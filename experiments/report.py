"""Turn bench.py's JSON files into a results.md table, one row per run.

    uv run python experiments/report.py results/raw/session2/*.json
"""
import json
import sys
from pathlib import Path


def ms(v):
    return "-" if v is None else f"{v * 1e3:.0f}"


def main(paths):
    print("| Run | Workload | Rate (req/s) | Done | req/s | Output tok/s | TTFT p50, p99 (ms) | TPOT p50, p99 (ms) "
          "| ITL p99 (ms) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for path in sorted(paths, key=lambda p: Path(p).stat().st_mtime):
        with open(path) as f:
            run = json.load(f)
        a, s = run["args"], run["summary"]
        workload = a["workload"] + (f" ({a['prefix_len']})" if a["workload"] == "shared-prefix" else "")
        done = f"{s['completed']}/{s['completed'] + s['failed']}"
        print(f"| {Path(path).stem} | {workload} | {a['rate']} | {done} | {s['request_throughput']:.2f} | "
              f"{s['output_throughput']:.0f} | {ms(s['ttft']['p50'])}, {ms(s['ttft']['p99'])} | "
              f"{ms(s['tpot']['p50'])}, {ms(s['tpot']['p99'])} | {ms(s['itl']['p99'])} |")


if __name__ == "__main__":
    main(sys.argv[1:])
