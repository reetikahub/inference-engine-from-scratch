#!/usr/bin/env bash
# The final run for the blog post: every rung of experiments/ladder.py, vLLM, the scheduler features and the
# correctness checks, on one pod, one GPU, one workload. Then experiments/fill_post.py turns the results into the
# post's numbers. Run from the repo root, after scripts/pod_setup.sh:
#
#     bash scripts/final.sh                     # everything below, in order
#     bash scripts/final.sh ladder vllm         # or some phases
#
# Phases (logs and JSON go to results/raw/final/; traces to results/raw/final/traces/, gitignored):
#     env        GPU name, driver, versions, measured HBM bandwidth, weight bytes -> env.json
#     kernel     the kernel tests on the GPU (stop here if one fails), then one layer of decode attention:
#                gather, Triton v1, Triton v2 (tile 128, 4 warps, 2 stages) at batch 1, 64, 256
#     check      compiled engine (Triton v2) vs the eager engine, offline, plus the eager-vs-eager drift control
#     profile    profile_engine at 256 in flight for every rung: step times, tok/s, pure-decode step time.
#                torch.profiler traces at three rungs only: batched-decode, sdpa, triton-v2
#     ladder     a serving sweep per rung: rates in order, stopping after the first saturated one (work piling
#                up: see experiments/saturation.py). The triton-v2 server also runs the "on" side of the feature
#                comparisons (shared-prefix workload; sharegpt at the feature rate)
#     vllm-setup vLLM in its own venv
#     vllm       the same sweep on vLLM, plus its feature "on" runs, then its prefix-off and chunked-off servers
#     features   our "off" servers: prefix caching off, chunked prefill off; then preemption on vs off with a
#                small KV cache (memory pressure)
#
# Workload (every rung, vLLM too): ShareGPT-like lengths (prompt mean 512, output mean 128, each capped at 1024),
# Poisson arrivals, ~60 s of arrivals per rate. Engine: 20,000 KV blocks, max 256 sequences, chunked prefill with a
# 2,048-token budget, prefix caching on, --max-blocks-per-seq 128.
#
# Dry run on the M1 (0.6B on the CPU, tiny workloads, no vLLM; Triton rungs use part A's PyTorch version):
#     MODEL=Qwen3-0.6B QUICK=1 bash scripts/final.sh
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
[ -d /workspace ] && export UV_PROJECT_ENVIRONMENT=/root/venv-engine     # see pod_setup.sh
[ -f /root/pod_env.sh ] && . /root/pod_env.sh                            # CUDA forward compat, if needed
MODEL=${MODEL:-Qwen3-8B}
WEIGHTS=weights/$MODEL
OUT=${OUT:-results/raw/final}
PORT=${PORT:-8000}
URL=http://127.0.0.1:$PORT
VLLM_VENV=${VLLM_VENV:-/root/venv-vllm}
VLLM_VERSION=${VLLM_VERSION:-0.35.0}
RUNGS=${RUNGS:-"naive batching batched-decode graphs split sdpa triton-v1 triton-v2"}
TRACED="batched-decode sdpa triton-v2"
mkdir -p "$OUT"

# Rates per rung, low to high (~1.25-1.5x apart). From sessions 4-7: the compiled gather saturated near 5-8 req/s,
# Triton v1 near 9-12, v2 untested in serving, vLLM ~45 (on the SXM). Each sweep stops at its first saturated rate (its queue grew);
# if the first rate is already saturated, it also runs half of it.
rates_for() {
  case $1 in
    naive)          echo "0.15 0.2 0.3 0.4 0.6" ;;
    batching)       echo "0.5 0.75 1 1.5 2 3" ;;
    batched-decode) echo "2 3 4 5 6 8 10" ;;
    graphs|split)   echo "3 4 5 6 8 10 12 16" ;;
    sdpa)           echo "4 5 6 8 10 12 16" ;;
    triton-v1)      echo "6 8 10 12 16 20 24" ;;
    triton-v2)      echo "8 10 12 16 20 24 32 40" ;;
    vllm)           echo "24 32 40 48 56 64 80 96" ;;
  esac
}
# profile_engine steps per rung: the eager rungs with per-sequence attention take seconds per step at 256 sequences
steps_for() {
  case $1 in
    naive)    echo "--settle-steps 100 --timed-steps 300" ;;
    batching) echo "--settle-steps 100 --timed-steps 40" ;;
    *)        echo "--settle-steps 300 --timed-steps 500" ;;
  esac
}

if [ -n "${QUICK:-}" ]; then
  PROMPT=32; OUTPUT=8; MAXLEN=64; SEQS=8
  ENGINE="--num-blocks 256 --max-blocks-per-seq 8"; BUDGET=256
  SMALL_BLOCKS=24; FEAT_RATE=1; PREEMPT_RATE=2
  DURATION=6; MIN_N=4; MAX_N=8; BENCH_TIMEOUT=600
  quick_rates() { echo "1 2"; }
  CHECK="--quick --drift-seqs 2"
  PROFILE="--quick"
  steps_for() { echo "--settle-steps 5 --timed-steps 10"; }
else
  PROMPT=512; OUTPUT=128; MAXLEN=1024; SEQS=256
  ENGINE="--num-blocks 20000 --max-blocks-per-seq 128"; BUDGET=2048
  SMALL_BLOCKS=3000; FEAT_RATE=4; PREEMPT_RATE=8
  DURATION=60; MIN_N=30; MAX_N=4000; BENCH_TIMEOUT=1500
  CHECK="--num-requests 64 --max-tokens 128 --max-num-seqs 64 --decode-attention triton2 --drift-seqs 16"
  PROFILE="--model $MODEL --max-num-seqs $SEQS --concurrency 256"
fi

# a time limit per benchmark run: coreutils' timeout on Linux, gtimeout (brew coreutils) or none on the M1
TIMEOUT=$(command -v timeout || command -v gtimeout || true)

SERVER=
SERVER_CMD=()
SERVER_NAME=
stop_server() {
  if [ -n "$SERVER" ]; then kill "$SERVER" 2>/dev/null || true; wait "$SERVER" 2>/dev/null || true; SERVER=; fi
}
trap stop_server EXIT

# start_server NAME COMMAND...: start it in the background and wait until /health answers (the compiled engine
# answers 503 until warmup has compiled and captured every bucket)
start_server() {
  SERVER_NAME=$1; shift
  SERVER_CMD=("$@")
  echo "=== $SERVER_NAME: $*"
  "$@" >> "$OUT/server-$SERVER_NAME.log" 2>&1 &
  SERVER=$!
  for _ in $(seq 1800); do
    if curl -sf "$URL/health" > /dev/null; then
      # one request first, so CUDA warmup (kernel selection, allocator growth) isn't in the first run's p99
      curl -sf "$URL/v1/completions" -H 'Content-Type: application/json' \
        -d "{\"model\": \"$MODEL\", \"prompt\": [1000, 1001, 1002], \"max_tokens\": 4}" > /dev/null
      grep -h "^warmup:" "$OUT/server-$SERVER_NAME.log" | tail -1 || true
      return 0
    fi
    if ! kill -0 "$SERVER" 2>/dev/null; then
      echo "server $SERVER_NAME died:"; tail -20 "$OUT/server-$SERVER_NAME.log"; SERVER=; return 1
    fi
    sleep 1
  done
  echo "server $SERVER_NAME not ready after 30 minutes"; stop_server; return 1
}
restart_server() { stop_server; start_server "$SERVER_NAME" "${SERVER_CMD[@]}"; }

# engine NAME RUNG [EXTRA FLAGS...]: our server for one rung, with the shared scheduler settings
engine() {
  local name=$1 rung=$2; shift 2
  local flags; flags=$(uv run python experiments/ladder.py --flags "$rung" "$SEQS")
  if [ -n "${QUICK:-}" ]; then flags="${flags//triton2/online}"; flags="${flags//triton/online}"; fi   # no Triton on the M1
  # shellcheck disable=SC2086
  start_server "$name" uv run python -m engine.server --model "$MODEL" --port "$PORT" $ENGINE \
    --max-num-tokens "$BUDGET" --chunked-prefill $flags "$@"
}
vllm() {
  local name=$1; shift
  start_server "$name" "$VLLM_VENV/bin/vllm" serve "$WEIGHTS" --served-model-name "$MODEL" --port "$PORT" \
    --max-model-len 4096 --max-num-seqs "$SEQS" "$@"
}

# bench NAME RATE [WORKLOAD]: about DURATION seconds of arrivals (MIN_N to MAX_N requests). A run that doesn't
# finish within BENCH_TIMEOUT leaves no JSON and counts as saturated.
bench() {
  local name=$1 rate=$2 workload=${3:-sharegpt}
  local n; n=$(awk -v r="$rate" -v d="$DURATION" -v lo="$MIN_N" -v hi="$MAX_N" \
               'BEGIN { n = int(r * d); print (n < lo ? lo : (n > hi ? hi : n)) }')
  local prompt=$PROMPT extra=""
  if [ "$workload" = shared-prefix ]; then prompt=$((PROMPT / 4)); extra="--prefix-len $((PROMPT * 2))"; fi
  if [ -f "$OUT/$name.json" ]; then echo "--- $name: have it already"; return 0; fi      # resumable
  echo "--- $name: $n $workload requests at $rate req/s"
  # shellcheck disable=SC2086
  ${TIMEOUT:+$TIMEOUT "$BENCH_TIMEOUT"} uv run python -m engine.bench --url "$URL" --rate "$rate" --num-requests "$n" \
    --workload "$workload" $extra --prompt-mean "$prompt" --output-mean "$OUTPUT" --max-len "$MAXLEN" \
    --out "$OUT/$name.json" 2>&1 | tee "$OUT/$name.log" || echo "(bench $name did not finish)"
}

# saturated NAME RATE: true when the run's queue grew (experiments/saturation.py), or it didn't finish
saturated() {
  python3 experiments/saturation.py "$OUT/$1.json"
}

# sweep PREFIX "RATES": the rates in order on the running server, stopping after the first saturated one
sweep() {
  local prefix=$1 first=1
  for r in $2; do
    bench "$prefix-$r" "$r"
    if saturated "$prefix-$r" "$r"; then
      echo "saturated at $r req/s"
      if [ $first = 1 ]; then
        local half; half=$(awk -v r="$r" 'BEGIN { print r / 2 }')
        [ -f "$OUT/$prefix-$r.json" ] || restart_server       # a run cut off by the timeout leaves work queued
        bench "$prefix-$half" "$half"
      fi
      break
    fi
    first=0
  done
}

phase_env() {
  if command -v nvidia-smi > /dev/null; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv | tee "$OUT/nvidia-smi.log"
  fi
  uv run python - "$OUT/env.json" "$WEIGHTS" <<'EOF'
import json, sys, time
from pathlib import Path
import torch
out, weights = sys.argv[1], Path(sys.argv[2])
env = {"torch": torch.__version__, "weight_bytes": sum(f.stat().st_size for f in weights.glob("*.safetensors"))}
try:
    import triton
    env["triton"] = triton.__version__
except ImportError:
    pass
if torch.cuda.is_available():
    env["gpu"] = torch.cuda.get_device_name()
    env["cuda"] = torch.version.cuda
    # measured HBM bandwidth: a 4 GB device-to-device copy reads and writes every byte
    x = torch.empty(2 * 1024**3, dtype=torch.bfloat16, device="cuda")
    y = torch.empty_like(x)
    for _ in range(3):
        y.copy_(x)
    torch.cuda.synchronize()
    n, start = 20, time.perf_counter()
    for _ in range(n):
        y.copy_(x)
    torch.cuda.synchronize()
    env["measured_hbm_gb_s"] = 2 * x.numel() * x.element_size() * n / (time.perf_counter() - start) / 1e9
print(json.dumps(env, indent=2))
Path(out).write_text(json.dumps(env, indent=2))
EOF
}
phase_kernel() {
  # pipefail: a failing test stops the script (set -e), before any 8B work
  uv run pytest tests/test_paged_attention.py tests/test_ladder.py -q 2>&1 | tee "$OUT/kernel-tests.log"
  if [ -n "${QUICK:-}" ]; then echo "(no GPU: microbenchmark skipped)"; return 0; fi
  uv run python experiments/bench_decode_attention.py --tiles 128 --warps 4 --stages 2 \
    --out "$OUT/bench-attn.json" 2>&1 | tee "$OUT/bench-attn.log"
}
phase_check() {
  # shellcheck disable=SC2086
  uv run python experiments/graphed_check.py --model "$MODEL" $CHECK --out "$OUT/check.json" 2>&1 \
    | tee "$OUT/check.log"
}
phase_profile() {
  for rung in $RUNGS; do
    local profiler="--steps 0"
    case " $TRACED " in *" $rung "*) profiler="--steps 20" ;; esac
    echo "=== profile $rung"
    # shellcheck disable=SC2086,SC2046
    uv run python experiments/profile_engine.py $PROFILE --rung "$rung" $(steps_for "$rung") $profiler \
      --out "$OUT" --name "profile-$rung" 2>&1 | tee "$OUT/profile-$rung.log"
  done
}
phase_ladder() {
  for rung in $RUNGS; do
    engine "$rung" "$rung"
    if [ "$rung" = triton-v2 ]; then           # the final engine: the "on" side of the feature comparisons
      bench "feat-ours-prefix-on" "$FEAT_RATE" shared-prefix
      bench "feat-ours-chunked-on" "$FEAT_RATE"
    fi
    if [ -n "${QUICK:-}" ]; then sweep "sweep-$rung" "$(quick_rates)"; else sweep "sweep-$rung" "$(rates_for "$rung")"; fi
    stop_server
    grep -h "steps {" "$OUT/server-$rung.log" | tail -1 || true      # graphed / split / eager steps
  done
}
phase_vllm_setup() {
  if [ -x "$VLLM_VENV/bin/vllm" ]; then
    echo "vLLM already in $VLLM_VENV"
  else
    uv venv "$VLLM_VENV" --python 3.12
    uv pip install --python "$VLLM_VENV/bin/python" "vllm==$VLLM_VERSION"
  fi
  "$VLLM_VENV/bin/python" -c "import vllm; print(vllm.__version__)" | tee "$OUT/vllm-version.log"
}
phase_vllm() {
  vllm vllm
  bench "feat-vllm-prefix-on" "$FEAT_RATE" shared-prefix
  bench "feat-vllm-chunked-on" "$FEAT_RATE"
  sweep "sweep-vllm" "$(rates_for vllm)"
  stop_server
  vllm vllm-prefix-off --no-enable-prefix-caching
  bench "feat-vllm-prefix-off" "$FEAT_RATE" shared-prefix
  stop_server
  vllm vllm-chunked-off --no-enable-chunked-prefill --max-num-batched-tokens 4096
  bench "feat-vllm-chunked-off" "$FEAT_RATE"
  stop_server
}
phase_features() {
  engine prefix-off triton-v2 --no-prefix-caching
  bench "feat-ours-prefix-off" "$FEAT_RATE" shared-prefix
  stop_server
  # chunked prefill off: whole prompts in one step (a prompt is at most MAXLEN tokens, within the budget)
  local flags; flags=$(uv run python experiments/ladder.py --flags triton-v2 "$SEQS")
  [ -n "${QUICK:-}" ] && flags="${flags//triton2/online}"
  # shellcheck disable=SC2086
  start_server chunked-off uv run python -m engine.server --model "$MODEL" --port "$PORT" $ENGINE \
    --max-num-tokens "$BUDGET" $flags
  bench "feat-ours-chunked-off" "$FEAT_RATE"
  stop_server
  # memory pressure: a small KV cache, at a rate the full cache handles easily
  local small; small=$(echo "$ENGINE" | sed "s/--num-blocks [0-9]*/--num-blocks $SMALL_BLOCKS/")
  # shellcheck disable=SC2086
  start_server preempt-on uv run python -m engine.server --model "$MODEL" --port "$PORT" $small \
    --max-num-tokens "$BUDGET" --chunked-prefill --preemption $flags
  bench "feat-ours-preempt-on" "$PREEMPT_RATE"
  stop_server
  # shellcheck disable=SC2086
  start_server preempt-off uv run python -m engine.server --model "$MODEL" --port "$PORT" $small \
    --max-num-tokens "$BUDGET" --chunked-prefill $flags
  bench "feat-ours-preempt-off" "$PREEMPT_RATE"
  stop_server
}

if [ $# -gt 0 ]; then
  PHASES="$*"
elif [ -n "${QUICK:-}" ] || ! command -v nvidia-smi > /dev/null; then
  PHASES="env kernel check profile ladder features"            # no vLLM on the M1
else
  PHASES="env kernel check profile ladder vllm-setup vllm features"
fi
for p in $PHASES; do
  echo "##### phase $p ($(date -u +%H:%M:%S))"
  "phase_$(echo "$p" | tr - _)"
done
echo
RUNS=$(ls "$OUT"/sweep-*.json "$OUT"/feat-*.json 2>/dev/null || true)
# shellcheck disable=SC2086
[ -n "$RUNS" ] && uv run python experiments/report.py $RUNS | tee "$OUT/report.md"
echo "final run done: rsync results/ back to the M1, then STOP THE POD"
