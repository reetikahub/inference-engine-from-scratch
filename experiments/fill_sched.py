"""Turn scripts/scheduler.sh's results into the scheduler post's numbers: rewrites the "sched:" block of the
website's _variables.yml (read as {{< var sched.prefix.hit_pct >}}). No number in the post is typed by hand.

    uv run python experiments/fill_sched.py results/raw/scheduler ~/website/_variables.yml
    uv run python experiments/fill_sched.py results/raw/scheduler -          # print the block instead

Definitions:
    prefix     at the comparison rate (the first rate of each sweep, COMPARE_CONV_RATE conversations/s):
               TTFT p50 and p99 over turns 2 and later (turn 1 has nothing cached to reuse); prompt tokens skipped
               = prompt tokens found in the prefix cache / all prompt tokens, from the server's counters (ours:
               /stats; vLLM: its prefix_cache_hits / prefix_cache_queries). Capacity in conversations/s: the
               highest rate whose queue didn't grow, below the first that saturated (experiments/saturation.py)
    chunked    for the chat requests: each request's worst gap between tokens (the longest pause its user sees),
               p90 across requests (stall_p90), and the p99 ITL of all their gaps pooled. p99 alone misleads here:
               chunking turns a few long stalls into more, shorter ones, which can raise p99 while the worst
               pause falls. Plus p99 TTFT of chat and of long prompts, and mean tokens per step
    preempt    sequences per step (mean), preemptions, output tok/s, p50/p99 TTFT, p50 TPOT and engine steps, from the run and /stats
A value that's missing from the results stays TBD, so a partial run still renders.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from experiments.fill_post import TBD, load, ratio, sweep, to_yaml        # noqa: E402


def runs_named(out, prefix):
    """{rate: run} for sweep-<prefix>-<rate>.json"""
    found = {}
    for path in out.glob(f"sweep-{prefix}-*.json"):
        run = load(path)
        if run:
            found[float(path.stem.rsplit("-", 1)[1])] = run
    return found


def later_turn_ttft(run):
    """(p50, p99) TTFT in ms over turns 2 and later, pooling their per-class samples."""
    import numpy as np
    xs = [r["first_token"] - r["start"] for r in run["requests"]
          if r["error"] is None and r["cls"] != "turn1"]
    if not xs:
        return None, None
    return float(np.percentile(xs, 50)) * 1e3, float(np.percentile(xs, 99)) * 1e3


def hit_pct(run):
    s = run.get("server_stats") or {}
    if "prompt_tokens" in s:                            # ours
        return 100 * s["cached_prompt_tokens"] / s["prompt_tokens"] if s["prompt_tokens"] else None
    hits = s.get("vllm:prefix_cache_hits_total")            # names from vLLM 0.35.0's /metrics (not the
    queries = s.get("vllm:prefix_cache_queries_total")      # external_prefix_cache_* ones, for a KV connector)
    if hits is None:
        return None
    return 100 * hits / queries if queries else None


def ms(x):
    return None if x is None else x * 1e3


def cls_stat(run, cls, metric, q="p99"):
    if not run or cls not in run.get("by_class", {}):
        return None
    return ms(run["by_class"][cls][metric][q])


def worst_pause_p90(run):
    """p90 over chat requests of each request's longest gap between streamed chunks, in ms."""
    import numpy as np
    if not run:
        return None
    worst = [max(b - a for a, b in zip(r["chunk_times"], r["chunk_times"][1:])) for r in run["requests"]
             if r["error"] is None and r["cls"] == "chat" and len(r["chunk_times"]) > 1]
    return float(np.percentile(worst, 90)) * 1e3 if worst else None


def tokens_per_step(run):
    s = (run or {}).get("server_stats") or {}
    if s.get("steps"):
        return s.get("tokens_per_step_sum", 0) / s["steps"] if "tokens_per_step_sum" in s else None
    n = s.get("vllm:iteration_tokens_total_count")
    return s["vllm:iteration_tokens_total_sum"] / n if n else None


def collect(out):
    v = {"prefix": {}, "chunked": {}, "preempt": {}}
    p = v["prefix"]
    for engine in ("ours", "vllm"):
        for side in ("on", "off"):
            runs = runs_named(out, f"prefix-{engine}-{side}")
            first = runs[min(runs)] if runs else None
            p50, p99 = later_turn_ttft(first) if first else (None, None)
            p[f"ttft_p50_{side}_{engine}"] = p50
            p[f"ttft_p99_{side}_{engine}"] = p99
            p[f"capacity_{side}_{engine}"] = sweep(out, f"prefix-{engine}-{side}")["capacity_req_s"]
            if side == "on" and first:
                p["hit_pct" if engine == "ours" else "hit_pct_vllm"] = hit_pct(first)
            if engine == "ours" and side == "on" and first:
                p["conversations"] = first["args"]["num_requests"]
                p["turns"] = first["args"]["turns"]
                p["rate"] = min(runs)
        p[f"ttft_x_{engine}"] = ratio(p[f"ttft_p50_off_{engine}"], p[f"ttft_p50_on_{engine}"])
    p.setdefault("hit_pct", None)
    p.setdefault("hit_pct_vllm", None)
    for k in ("conversations", "turns", "rate"):
        p.setdefault(k, None)

    c = v["chunked"]
    for engine, suffix in (("ours", "ms"), ("vllm", "vllm")):
        for side in ("on", "off"):
            run = load(out / f"feat-chunked-{engine}-{side}.json")
            c[f"itl_p99_{side}_{suffix}"] = cls_stat(run, "chat", "itl")
            c[f"stall_p90_{side}_{suffix}"] = worst_pause_p90(run)
            c[f"tok_per_step_{side}_{engine}"] = tokens_per_step(run)
            c[f"ttft_long_{side}_{suffix}"] = cls_stat(run, "long", "ttft")
            c[f"ttft_chat_{side}_{suffix}"] = cls_stat(run, "chat", "ttft")
            if engine == "ours" and side == "on" and run:
                c["long_prompt"] = run["args"]["long_len"]
                c["long_frac_pct"] = 100 * run["args"]["long_frac"]
                c["rate"] = run["args"]["rate"]
    for k in ("long_prompt", "long_frac_pct", "rate"):
        c.setdefault(k, None)
    on_log = out / "server-chunked-ours-on.log"
    m = re.search(r"max (\d+) sequences and (\d+) tokens per step", on_log.read_text()) if on_log.exists() else None
    c["budget"] = int(m.group(2)) if m else None

    r = v["preempt"]
    for side in ("off", "on"):
        run = load(out / f"feat-preempt-{side}.json")
        s = (run or {}).get("server_stats") or {}
        r[f"running_{side}"] = s["seqs_per_step_sum"] / s["steps"] if s.get("steps") else None
        r[f"tok_s_{side}"] = run["summary"]["output_throughput"] if run else None
        r[f"ttft_p99_{side}"] = ms(run["summary"]["ttft"]["p99"]) if run and run["summary"]["ttft"]["p99"] else None
        r[f"ttft_p50_{side}"] = ms(run["summary"]["ttft"]["p50"]) if run else None
        r[f"tpot_p50_{side}"] = ms(run["summary"]["tpot"]["p50"]) if run else None
        r[f"steps_{side}"] = s.get("steps")
        if side == "on":
            r["count"] = s.get("num_preemptions")
            r["rate"] = run["args"]["rate"] if run else None
            r["reserve"] = run["args"]["reserve_max_tokens"] if run else None
    r["running_x"] = ratio(r["running_on"], r["running_off"])
    log = out / "server-preempt-on.log"
    m = re.search(r"(\d+) blocks of (\d+) tokens", log.read_text()) if log.exists() else None
    r["blocks"] = int(m.group(1)) if m else None
    return v


def main(out, target):
    block = "sched:\n" + "\n".join(to_yaml(collect(Path(out)))) + "\n"
    if target == "-":
        print(block, end="")
        return
    path = Path(target).expanduser()
    text = path.read_text()
    m = re.search(r"^sched:\n(?:[ #].*\n|\n)*", text, flags=re.M)
    text = text[:m.start()] + block + text[m.end():] if m else text + block
    path.write_text(text)
    print(f"wrote the sched block of {path}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
