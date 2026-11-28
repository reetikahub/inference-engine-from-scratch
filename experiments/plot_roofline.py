"""Day 10: plot the Day 9 roofline sweep. Achieved FLOP/s against arithmetic intensity, under the H100's roof.

Reads the sweep's text logs, since they're the one record that has both implementations' valid rows (see
results/raw/README.md): the engine rows from day9-roofline-engine.log, the transformers rows from day9-roofline.log.
The FLOPs and bytes behind each point are the ideal ones (experiments/common.py), so a point below the roof is
time lost to something the ideal doesn't count: launch gaps, extra copies, kernels below peak.

Usage:
    uv run python experiments/plot_roofline.py          # writes results/roofline-h100-qwen3-8b.png, prints a table
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402

ROOT = Path(__file__).parent.parent
RAW = ROOT / "results" / "raw"
SOURCES = [("engine", RAW / "day9-roofline-engine.log"), ("hf-sdpa", RAW / "day9-roofline.log")]
ROW = re.compile(r"^\s*(\S+)\s+(prefill|decode) len\s+(\d+) batch\s+(\d+):\s+([\d.]+) ms\s+([\d.]+) TFLOP/s\s+"
                 r"([\d.]+) GB/s\s+intensity\s+([\d.]+)\s+(\d+) tok/s\s+MFU\s+([\d.]+)%\s+MBU\s+([\d.]+)%")
PEAKS = re.compile(r"peaks ([\d.]+) TFLOP/s, ([\d.]+) TB/s")

# Reference palette (dataviz skill), light mode: slot 1 blue, slot 2 orange; ink and grid are neutral
STYLE = {"engine": dict(color="#2a78d6", marker="o", label="Your engine"),
         "hf-sdpa": dict(color="#eb6834", marker="s", label="transformers (sdpa)")}
INK, MUTED, GRID, SURFACE = "#1f1f1d", "#6b6a63", "#e4e3dd", "#fcfcfb"


def read_rows():
    rows, peaks = [], None
    for impl, path in SOURCES:
        for line in path.read_text().splitlines():
            if m := PEAKS.search(line):
                peaks = float(m[1]) * 1e12, float(m[2]) * 1e12
            m = ROW.match(line)
            if m and m[1] == impl:
                rows.append(dict(impl=impl, phase=m[2], length=int(m[3]), batch=int(m[4]), ms=float(m[5]),
                                 tflops=float(m[6]), gbs=float(m[7]), intensity=float(m[8]), tok_s=int(m[9]),
                                 mfu=float(m[10]), mbu=float(m[11])))
    if not peaks or not rows:
        sys.exit("no rows or peaks found: check results/raw/")
    return rows, peaks


def label(r):
    return f"prefill {r['length']}" if r["phase"] == "prefill" else f"decode b{r['batch']}"


def plot(rows, peaks, out):
    flops, bw = peaks
    ridge = flops / bw
    fig, ax = plt.subplots(figsize=(9, 6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    xs = [0.5, 20_000]
    roof = [min(flops, bw * x) / 1e12 for x in xs + [ridge]]
    ax.plot([xs[0], ridge, xs[1]], [roof[0], flops / 1e12, flops / 1e12], color=INK, lw=2, zorder=2,
            label=f"Peak roof: {flops / 1e12:.0f} TFLOP/s, {bw / 1e12:.2f} TB/s")
    real = [min(0.6 * flops, 0.7 * bw * x) / 1e12 for x in (xs[0], 0.6 / 0.7 * ridge, xs[1])]
    ax.plot([xs[0], 0.6 / 0.7 * ridge, xs[1]], real, color=MUTED, lw=1.5, ls="--", zorder=2,
            label="Realistic roof: 60% FLOP/s, 70% bandwidth (Day 6, Q6)")
    ax.axvline(ridge, color=GRID, lw=1, zorder=1)
    ax.annotate(f"ridge {ridge:.0f} FLOP/byte", (ridge, 0.13), xytext=(4, 0), textcoords="offset points",
                color=MUTED, fontsize=9)

    for impl, style in STYLE.items():
        pts = [r for r in rows if r["impl"] == impl]
        ax.scatter([r["intensity"] for r in pts], [r["tflops"] for r in pts], s=70, color=style["color"],
                   marker=style["marker"], edgecolors=SURFACE, linewidths=2, label=style["label"], zorder=4)
        for r in pts:                                    # name each point; text in ink, not the series colour
            dy = 9 if impl == "hf-sdpa" else -15
            ax.annotate(label(r), (r["intensity"], r["tflops"]), xytext=(7, dy), textcoords="offset points",
                        fontsize=8.5, color=MUTED, zorder=5)

    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlim(*xs), ax.set_ylim(0.1, 2000)
    ax.set_xlabel("Arithmetic intensity (FLOP per byte, ideal bytes)", color=INK)
    ax.set_ylabel("Achieved TFLOP/s", color=INK)
    ax.set_title("Qwen3-8B bf16 on one H100 SXM: Day 9 sweep against the roofline", color=INK, loc="left")
    ax.grid(True, which="major", color=GRID, lw=0.8), ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.legend(loc="upper left", frameon=False, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)


def main():
    rows, peaks = read_rows()
    out = ROOT / "results" / "roofline-h100-qwen3-8b.png"
    plot(rows, peaks, out)
    print("| Point | Impl | Time (ms) | tok/s | TFLOP/s | GB/s (ideal bytes) | Intensity | MFU | MBU |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda r: (r["phase"] != "prefill", r["length"] if r["phase"] == "prefill" else 0,
                                         r["batch"], r["impl"])):
        print(f"| {label(r)} | {r['impl']} | {r['ms']:.1f} | {r['tok_s']:,} | {r['tflops']:.2f} | {r['gbs']:.0f} | "
              f"{r['intensity']:.1f} | {r['mfu']:.1f}% | {r['mbu']:.1f}% |")
    print(f"\nsaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
