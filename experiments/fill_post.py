"""Turn the final run's results into the blog post's numbers: rewrites the "ie:" block of the website's
_variables.yml, which the post reads as {{< var ie.triton-v2.capacity_req_s >}}. No number in the post is typed by hand.

    uv run python experiments/fill_post.py results/raw/final ~/website/_variables.yml
    uv run python experiments/fill_post.py results/raw/final -          # print the block instead

Definitions (the post's "How it's measured" section says the same):
    capacity       the highest offered rate whose queue didn't grow (experiments/saturation.py), below the first
                   rate that saturated (sweep-<rung>-<rate>.json)
    goodput        the highest such rate that also meets the latency targets: p99 TTFT <= SLO_TTFT_S and
                   median TPOT <= SLO_TPOT_S
    peak out tok/s the highest output tok/s of any run in that sweep
    TPOT p50       at the capacity rate
    offline tok/s  profile_engine at 256 in flight: tokens per second over the timed steps
    decode ms      profile_engine: mean time of the steps with no prefill tokens (pure decode), at 256 in flight
A value that's missing from the results stays TBD, so a partial run still renders.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from experiments.ladder import RUNGS        # noqa: E402
from experiments.saturation import saturated        # noqa: E402

# Qwen3-8B: 36 layers, 8 KV heads of 128 dimensions, bf16 K and V
KV_BYTES_PER_TOKEN = 36 * 2 * 8 * 128 * 2
# name match -> (label, peak HBM TB/s, peak dense bf16 TFLOP/s), from NVIDIA's data sheets
GPUS = [("H100 NVL", ("H100 NVL 94GB", 3.9, 835)), ("H200", ("H200 141GB", 4.8, 989)),
        ("H100", ("H100 SXM 80GB", 3.35, 989))]
TBD = "TBD"
SLO_TTFT_S = 2.0            # p99 time to first token
SLO_TPOT_S = 0.1            # median time per output token: 10 tokens/s, faster than anyone reads


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def fmt(v, digits=1):
    """A number as the post prints it: thousands separated, `digits` decimals (fewer for big numbers)."""
    if v is None:
        return TBD
    if abs(v) >= 100:
        return f"{v:,.0f}"
    if abs(v) < 1:
        return f"{v:.3g}"                       # 0.221 ms, 0.15 req/s
    text = f"{v:,.{digits}f}"
    return text[:-2] if text.endswith(".0") else text


def sweep(out, prefix):
    """capacity, peak output tok/s and TPOT p50 at capacity, from sweep-<prefix>-<rate>.json"""
    runs = []
    for path in out.glob(f"sweep-{prefix}-*.json"):
        rate = float(path.stem.rsplit("-", 1)[1])
        s = load(path)["summary"]
        runs.append((rate, s, saturated(path)))
    if not runs:
        return {"capacity_req_s": None, "achieved_req_s": None, "goodput_req_s": None, "peak_out_tok_s": None,
                "tpot_p50_ms": None}
    first_sat = min((r for r, _, sat in runs if sat), default=float("inf"))
    ok = [(r, s) for r, s, sat in runs if not sat and r < first_sat]
    cap = max(ok, key=lambda x: x[0]) if ok else None
    good = [r for r, s in ok if s["ttft"]["p99"] is not None and s["ttft"]["p99"] <= SLO_TTFT_S
            and s["tpot"]["p50"] is not None and s["tpot"]["p50"] <= SLO_TPOT_S]
    return {"capacity_req_s": cap[0] if cap else None,
            "achieved_req_s": cap[1]["request_throughput"] if cap else None,
            "goodput_req_s": max(good) if good else ("none" if cap else None),   # swept, but no rate met the targets
            "peak_out_tok_s": max(s["output_throughput"] for _, s, _ in runs),
            "tpot_p50_ms": cap[1]["tpot"]["p50"] * 1e3 if cap and cap[1]["tpot"]["p50"] else None}


def summary(out, name):
    d = load(out / f"{name}.json")
    return d["summary"] if d else None


def ratio(a, b):
    return a / b if a is not None and b else None


def collect(out):
    env = load(out / "env.json") or {}
    v = {}
    label, hbm, tflops = next((spec for key, spec in GPUS if key in env.get("gpu", "")), (None, None, None))
    v["gpu"] = label or env.get("gpu")
    v["hbm_tb_s"] = f"{hbm:g}" if hbm else None                     # 3.35, not 3.4
    v["measured_hbm_tb_s"] = f"{env['measured_hbm_gb_s'] / 1e3:.2f}" if "measured_hbm_gb_s" in env else None
    vllm_version = (out / "vllm-version.log").read_text().strip() if (out / "vllm-version.log").exists() else None
    v["vllm_version"] = vllm_version
    v["torch_version"] = env.get("torch")

    w = env.get("weight_bytes")
    v["slo"] = {"ttft_p99_s": SLO_TTFT_S, "tpot_p50_ms": SLO_TPOT_S * 1e3}
    v["roofline"] = {
        "weight_gb": w / 1e9 if w else None,
        "weight_floor_ms": w / (hbm * 1e12) * 1e3 if w and hbm else None,
        "kv_kb_per_token": KV_BYTES_PER_TOKEN / 1e3,
        "crossover_tokens": round(w / KV_BYTES_PER_TOKEN, -3) if w else None,
        "ridge_flop_per_byte": tflops / hbm if hbm else None,
    }

    for rung in list(RUNGS) + ["vllm"]:
        r = sweep(out, rung)
        if rung != "vllm":
            prof = load(out / f"profile-{rung}.json") or {}
            overall = prof.get("overall") or {}
            r["offline_tok_s"] = overall.get("tok_s")
            r["decode_ms"] = overall.get("decode_ms")
            r["decode_batch"] = overall.get("decode_batch")
        v[rung] = r
    cap = lambda name: v[name].get("capacity_req_s")             # noqa: E731
    v["gap_x"] = ratio(cap("vllm"), cap("triton-v2"))
    v["ladder_x"] = ratio(cap("triton-v2"), cap("naive"))

    rows = load(out / "bench-attn.json") or []
    at = lambda method: next((r for r in rows if r["batch"] == 256 and r["method"] == method), None)   # noqa: E731
    g, v1, v2 = at("gather compiled"), at("triton"), at("v2 t128 w4 s2")
    v["kernel"] = {"gather_ms": g and g["ms"], "v1_ms": v1 and v1["ms"], "v2_ms": v2 and v2["ms"],
                   "gather_gb_s": g and g["gb_s"], "v1_gb_s": v1 and v1["gb_s"], "v2_gb_s": v2 and v2["gb_s"],
                   "v2_pct_peak": v2["gb_s"] / (hbm * 1e3) * 100 if v2 and hbm else None,
                   "v2_vs_v1_x": ratio(v1 and v1["ms"], v2 and v2["ms"]),
                   "v2_vs_gather_x": ratio(g and g["ms"], v2 and v2["ms"])}
    for batch in (1, 64):                       # the same, at the smaller batches
        at_b = lambda method: next((r for r in rows if r["batch"] == batch and r["method"] == method), None)  # noqa
        for key, method in (("gather", "gather compiled"), ("v1", "triton"), ("v2", "v2 t128 w4 s2")):
            r = at_b(method)
            v["kernel"][f"{key}_ms_b{batch}"] = r and r["ms"]
            v["kernel"][f"{key}_gb_s_b{batch}"] = r and r["gb_s"]
    ctx = next((r["mean_ctx"] for r in rows if r["batch"] == 256), None)
    v["kernel"]["mean_ctx_b256"] = ctx
    v["kernel"]["needed_gb_b256"] = ctx * 256 * 8 * 128 * 2 * 2 * 36 / 1e9 if ctx else None   # real K+V, all layers

    p = (load(out / "profile-triton-v2.json") or {}).get("profiled") or {}
    v["profile"] = {"step_ms": p.get("wall_ms"), "gpu_busy_ms": p.get("gpu_busy_ms"),
                    "gpu_idle_ms": p["wall_ms"] - p["gpu_busy_ms"] if "gpu_busy_ms" in p else None,
                    "launches_per_step": p.get("launches")}
    timed = (load(out / "profile-triton-v2.json") or {}).get("timed") or {}
    if timed:
        total = sum(k["time_s"] for k in timed.values())
        split = timed.get("split") or {}
        v["profile"]["mixed_step_ms"] = split.get("mean_ms")
        v["profile"]["mixed_share_pct"] = 100 * split.get("steps", 0) / sum(k["steps"] for k in timed.values())
        v["profile"]["mixed_time_pct"] = 100 * split.get("time_s", 0) / total if total else None
    # per-phase CPU time and the prompt-attention calls, from the log (the JSON's phase dict drops repeated names)
    plog = out / "profile-triton-v2.log"
    if plog.exists():
        import re
        text = plog.read_text()
        for key, name in (("eager_cpu_ms", "eager_forward"), ("graph_cpu_ms", r"decode_forward \(graph\)"),
                          ("postprocess_cpu_ms", "postprocess"), ("schedule_cpu_ms", "schedule")):
            vals = [float(m[1]) for m in re.finditer(rf"^{name}\s+[\d.]+\s+([\d.]+)$", text, re.M)]
            v["profile"][key] = max(vals) if vals else None
        steps = sum((p.get("kinds") or {}).values()) or 20
        def row(name):                         # the profiler table's 10 numeric columns for an op
            line = next((ln for ln in text.splitlines() if ln.strip().startswith(name)), None)
            return line.split()[-10:] if line else None
        def us(x):
            return float(x[:-2]) * 1e3 if x.endswith("ms") else float(x[:-2]) if x.endswith("us") else None
        r = row("aten::_cudnn_attention_forward")
        if r:
            calls = int(r[9])
            v["profile"]["attn_calls_per_step"] = calls / steps
            v["profile"]["attn_cpu_us"] = us(r[3]) / calls                        # CPU total per call
            v["profile"]["attn_gpu_us"] = us(r[8])                                                  # CUDA avg
        r = row("aten::mul")
        v["profile"]["mul_calls_per_step"] = int(r[9]) / steps if r else None

    f = {f"{k}_{e}": None for e in ("ours", "vllm") for k in (
        "prefix_ttft_p50_on_ms", "prefix_ttft_p50_off_ms", "prefix_ttft_x", "chunked_itl_p99_on_ms",
        "chunked_itl_p99_off_ms", "chunked_ttft_p99_on_ms", "chunked_ttft_p99_off_ms")}
    f.update({f"preempt_{n}_{k}": None for n in ("on", "off") for k in ("req_s", "ttft_p99_ms", "completed")})
    for engine in ("ours", "vllm"):
        on, off = summary(out, f"feat-{engine}-prefix-on"), summary(out, f"feat-{engine}-prefix-off")
        if on and off:
            f[f"prefix_ttft_p50_on_ms_{engine}"] = on["ttft"]["p50"] * 1e3
            f[f"prefix_ttft_p50_off_ms_{engine}"] = off["ttft"]["p50"] * 1e3
            f[f"prefix_ttft_x_{engine}"] = ratio(off["ttft"]["p50"], on["ttft"]["p50"])
        on, off = summary(out, f"feat-{engine}-chunked-on"), summary(out, f"feat-{engine}-chunked-off")
        if on and off:
            for metric in ("itl", "ttft"):
                f[f"chunked_{metric}_p99_on_ms_{engine}"] = on[metric]["p99"] * 1e3
                f[f"chunked_{metric}_p99_off_ms_{engine}"] = off[metric]["p99"] * 1e3
    on, off = summary(out, "feat-ours-preempt-on"), summary(out, "feat-ours-preempt-off")
    if on and off:
        for name, s in (("on", on), ("off", off)):
            f[f"preempt_{name}_req_s"] = s["request_throughput"]
            f[f"preempt_{name}_ttft_p99_ms"] = s["ttft"]["p99"] * 1e3
            f[f"preempt_{name}_completed"] = s["completed"]
    v["features"] = f

    c = load(out / "check.json") or {}
    v["drift"] = {"compiled_vs_eager": c.get("identical"), "n": c.get("n"),
                  "eager_vs_eager": (c.get("drift") or {}).get("identical")}
    log = (out / "check.log").read_text() if (out / "check.log").exists() else ""
    import re
    m = re.search(r"mean common prefix ([\d.]+) of ([\d.]+) tokens; differ by token 1: (\d+)", log)
    if m:
        v["drift"]["prefix_compiled"], v["drift"]["mean_len"] = float(m[1]), float(m[2])
        v["drift"]["differ_at_first"] = int(m[3])
    pre = (c.get("drift") or {}).get("common_prefix")
    if pre:
        v["drift"]["prefix_control"] = sum(pre) / len(pre)
    return v


def to_yaml(v, indent=1):
    lines = []
    for key, value in v.items():
        pad = "  " * indent
        if isinstance(value, dict):
            lines.append(f"{pad}{key}:")
            lines.extend(to_yaml(value, indent + 1))
        elif isinstance(value, float):
            lines.append(f"{pad}{key}: \"{fmt(value)}\"")
        elif value is None:
            lines.append(f"{pad}{key}: {TBD}")
        else:
            lines.append(f"{pad}{key}: \"{value}\"" if isinstance(value, str) else f"{pad}{key}: \"{value:,}\"")
    return lines


def main(out, target):
    block = "ie:\n" + "\n".join(to_yaml(collect(Path(out)))) + "\n"
    if target == "-":
        print(block, end="")
        return
    path = Path(target).expanduser()
    text = path.read_text()
    m = re.search(r"^ie:\n(?:[ #].*\n|\n)*", text, flags=re.M)
    text = text[:m.start()] + block + text[m.end():] if m else text + block
    path.write_text(text)
    print(f"wrote the ie block of {path}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
