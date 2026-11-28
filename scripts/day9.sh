#!/usr/bin/env bash
# GPU session 1 (Day 9), in one go: correctness check, profiles, roofline sweep. About 15-20 minutes on an H100.
# Every output is also saved to results/raw/, so nothing is lost when the pod stops. Run from the repo root.
# Dry run on the M1 first:  MODEL=Qwen3-0.6B QUICK=1 bash scripts/day9.sh
set -euo pipefail
MODEL=${MODEL:-Qwen3-8B}
if [ -n "${QUICK:-}" ]; then BATCHES="1 4"; CONTEXT=256; SWEEP=--quick; else BATCHES="1 8 64"; CONTEXT=2048; SWEEP=; fi
export PATH="$HOME/.local/bin:$PATH"
# /workspace on RunPod is a network filesystem: keep the venv (thousands of small files) on local disk
[ -d /workspace ] && export UV_PROJECT_ENVIRONMENT=/root/venv-engine
mkdir -p results/raw
run() { local name=$1; shift; echo "=== $name"; uv run python "$@" 2>&1 | tee "results/raw/day9-$name.log"; }

run check-hf       experiments/check_hf.py --model "$MODEL"
for b in $BATCHES; do
  run profile-b$b  experiments/profile_step.py --model "$MODEL" --batch "$b" --context "$CONTEXT"
done
run roofline       experiments/roofline.py --model "$MODEL" $SWEEP

# Optional: the same decode step under Nsight Systems, if the image has it (open the .nsys-rep on the M1)
if command -v nsys >/dev/null; then
  nsys profile -o traces/decode-b8 --force-overwrite true \
    uv run python experiments/profile_step.py --model "$MODEL" --batch 8 --context "$CONTEXT" > /dev/null
fi

command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,clocks.max.sm,power.limit --format=csv | tee results/raw/day9-gpu.log
echo "done: rsync results/ (and traces/ if you want them) back to the M1, then STOP THE POD"
