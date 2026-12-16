#!/usr/bin/env bash
# GPU session 3 (Day 24): CUDA graphs, int8 weights, vLLM quantization and EAGLE, on Qwen3-8B. The last pod session.
# Run from the repo root, after scripts/pod_setup.sh:
#
#     bash scripts/session3.sh                  # everything below, in order (about 45 minutes after setup)
#     bash scripts/session3.sh engine-graphs    # or one phase at a time
#
# Phases (logs and JSON go to results/raw/session3/):
#     engine-graphs   decode step time at batch 1, 8, 32: eager vs a hand-captured CUDA graph vs
#                     torch.compile(mode="reduce-overhead")
#     engine-int8     the same with int8 weights (eager and compiled), plus int8 vs bf16 perplexity on 8B
#     vllm-setup      vLLM in its own venv (same as session 2; skipped if it's there)
#     vllm-smoke      a 2-minute vLLM run with tiny settings: fails fast if vLLM's API differs from the script's
#     vllm-quant      bf16 vs FP8 (quantized on load) vs AWQ int4 (Qwen/Qwen3-8B-AWQ): weight memory, perplexity,
#                     decode tok/s at batch 1, 8, 32, 128
#     vllm-eagle      EAGLE-3 (RedHatAI/Qwen3-8B-speculator.eagle3, 3 draft tokens) at batch 1 and 32, against
#                     vllm-bf16's rows at the same batch sizes and prompts
#
# Dry run on the M1 first (0.6B on the CPU, the engine phases only; compile runs as a tracing check):
#     MODEL=Qwen3-0.6B QUICK=1 bash scripts/session3.sh
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
[ -d /workspace ] && export UV_PROJECT_ENVIRONMENT=/root/venv-engine     # see pod_setup.sh
MODEL=${MODEL:-Qwen3-8B}
WEIGHTS=weights/$MODEL
OUT=${OUT:-results/raw/session3}
VLLM_VENV=${VLLM_VENV:-/root/venv-vllm}
mkdir -p "$OUT"

if [ -n "${QUICK:-}" ]; then
  BATCHES="1 2"; MODES="eager compile"; QUALITY_TOKENS=1024
else
  BATCHES="1 8 32"; MODES="eager graph compile"; QUALITY_TOKENS=16384
fi

phase_engine_graphs() {
  uv run python experiments/decode_speed.py --model "$MODEL" --batch $BATCHES --mode $MODES 2>&1 \
    | tee "$OUT/engine-graphs.log"
}
phase_engine_int8() {
  local modes=${MODES/graph /}                    # the hand-captured graph adds nothing new here
  uv run python experiments/decode_speed.py --model "$MODEL" --int8 --batch $BATCHES --mode $modes 2>&1 \
    | tee "$OUT/engine-int8.log"
  local device=cpu; command -v nvidia-smi > /dev/null && device=cuda
  uv run python experiments/quant_quality.py --model "$MODEL" --device "$device" --tokens "$QUALITY_TOKENS" \
    --out "$OUT/engine-int8-quality.json" 2>&1 | tee "$OUT/engine-int8-quality.log"
}
phase_vllm_setup() {
  [ -x "$VLLM_VENV/bin/vllm" ] && { echo "vLLM already in $VLLM_VENV"; return; }
  uv venv "$VLLM_VENV" --python 3.12
  uv pip install --python "$VLLM_VENV/bin/python" vllm
  "$VLLM_VENV/bin/python" -c "import vllm; print('vllm', vllm.__version__)" | tee "$OUT/vllm-version.log"
}
# vllm_run NAME ARGS...: one model load; its log gives the weight memory
vllm_run() {
  local name=$1; shift
  echo "=== vllm $name: $*"
  "$VLLM_VENV/bin/python" experiments/vllm_offline.py --name "$name" --out "$OUT" "$@" 2>&1 | tee "$OUT/vllm-$name.log"
  grep -h "Model loading took" "$OUT/vllm-$name.log" | tail -1 || true
}
phase_vllm_smoke() {
  vllm_run smoke --model "$WEIGHTS" --batch 1 2 --max-tokens 16 --ppl-tokens 2048
}
phase_vllm_quant() {
  vllm_run bf16 --model "$WEIGHTS"
  vllm_run fp8 --model "$WEIGHTS" --quantization fp8
  vllm_run awq --model Qwen/Qwen3-8B-AWQ
}
phase_vllm_eagle() {
  vllm_run eagle3 --model "$WEIGHTS" --no-ppl --batch 1 32 --speculative \
    '{"method": "eagle3", "model": "RedHatAI/Qwen3-8B-speculator.eagle3", "num_speculative_tokens": 3}'
}

if [ $# -gt 0 ]; then
  PHASES="$*"
elif [ -n "${QUICK:-}" ] || ! command -v nvidia-smi > /dev/null; then
  PHASES="engine-graphs engine-int8"                 # no vLLM on the M1
else
  PHASES="engine-graphs engine-int8 vllm-setup vllm-smoke vllm-quant vllm-eagle"
fi
for p in $PHASES; do
  "phase_$(echo "$p" | tr - _)"
done
echo
echo "weight memory per vLLM run:"
grep -H "Model loading took" "$OUT"/vllm-*.log 2>/dev/null || true
echo "done: rsync results/ back to the M1, then STOP THE POD"
