#!/usr/bin/env bash
# GPU session 4: graphed decode in the serving engine, against vLLM, end to end on Qwen3-8B.
# Run from the repo root, after scripts/pod_setup.sh:
#
#     bash scripts/session4.sh                  # everything below, in order (about 75 minutes after setup)
#     bash scripts/session4.sh check            # or one phase at a time
#
# Phases (logs and JSON go to results/raw/session4/):
#     check          compiled vs eager engine, offline: identical greedy tokens? warmup time, offline tok/s
#     engine-sweep   session 2's request-rate sweep, same workload and settings, now with --compile-decode
#     vllm-setup     vLLM 0.35.0 in its own venv (the version session 3 measured)
#     vllm-sweep     the same sweep on vLLM, in the same pod, so both sides share the GPU and the day
#     engine-eager   optional, not in the default list: the eager engine at a few rates, if session 2b's numbers
#                    need a same-pod "before"
#
# Same as session 2's sweep: ShareGPT-like lengths (prompt mean 512, output mean 128, each capped at 1024), Poisson
# arrivals, ~90 s of arrivals per rate, 20,000 KV blocks, max 64 sequences, chunked prefill with a 2,048-token budget.
# A context is at most 2,048 tokens = 128 blocks, so --max-blocks-per-seq 128: every decode step can be graphed.
#
# Then: uv run python experiments/report.py results/raw/session4/*.json  -> rows for results.md
#
# Dry run on the M1 first (0.6B on the CPU, tiny workloads, no vLLM; compile runs as aot_eager):
#     MODEL=Qwen3-0.6B QUICK=1 bash scripts/session4.sh
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
[ -d /workspace ] && export UV_PROJECT_ENVIRONMENT=/root/venv-engine     # see pod_setup.sh
MODEL=${MODEL:-Qwen3-8B}
WEIGHTS=weights/$MODEL
OUT=${OUT:-results/raw/session4}
PORT=${PORT:-8000}
URL=http://127.0.0.1:$PORT
VLLM_VENV=${VLLM_VENV:-/root/venv-vllm}
VLLM_VERSION=${VLLM_VERSION:-0.35.0}
mkdir -p "$OUT"

if [ -n "${QUICK:-}" ]; then
  PROMPT=32; OUTPUT=8; MAXLEN=64
  ENGINE="--num-blocks 256 --max-num-seqs 8 --max-blocks-per-seq 8"; BUDGET=256
  RATES=${RATES:-"1 2"}; EAGER_RATES=${EAGER_RATES:-1}
  DURATION=6; MIN_N=4; MAX_N=8; CHECK="--quick"
else
  PROMPT=512; OUTPUT=128; MAXLEN=1024
  ENGINE="--num-blocks 20000 --max-num-seqs 64 --max-blocks-per-seq 128"; BUDGET=2048
  # session 2: the eager engine's p99 TTFT passed 1 s between 4 and 6 req/s; vLLM's between 48 and 64
  RATES=${RATES:-"4 8 12 16 24 32 48"}; EAGER_RATES=${EAGER_RATES:-"2 4 6"}
  VLLM_RATES=${VLLM_RATES:-"8 16 32 48 64"}
  DURATION=90; MIN_N=40; MAX_N=3000; CHECK="--num-requests 64 --max-tokens 128"
fi
VLLM_RATES=${VLLM_RATES:-$RATES}

SERVER=
stop_server() {
  if [ -n "$SERVER" ]; then kill "$SERVER" 2>/dev/null || true; wait "$SERVER" 2>/dev/null || true; SERVER=; fi
}
trap stop_server EXIT

# start_server NAME COMMAND...: start it in the background and wait until /health answers (the compiled engine
# answers 503 until warmup has compiled and captured every bucket)
start_server() {
  local name=$1; shift
  echo "=== $name: $*"
  "$@" > "$OUT/server-$name.log" 2>&1 &
  SERVER=$!
  for _ in $(seq 1800); do
    if curl -sf "$URL/health" > /dev/null; then
      # one request first, so CUDA warmup (kernel selection, allocator growth) isn't in the first run's p99
      curl -sf "$URL/v1/completions" -H 'Content-Type: application/json' \
        -d "{\"model\": \"$MODEL\", \"prompt\": [1000, 1001, 1002], \"max_tokens\": 4}" > /dev/null
      grep -h "^warmup:" "$OUT/server-$name.log" || true
      return 0
    fi
    if ! kill -0 "$SERVER" 2>/dev/null; then
      echo "server $name died:"; tail -20 "$OUT/server-$name.log"; SERVER=; return 1
    fi
    sleep 1
  done
  echo "server $name not ready after 30 minutes"; stop_server; return 1
}
engine() {
  local name=$1; shift
  start_server "$name" uv run python -m engine.server --model "$MODEL" --port "$PORT" $ENGINE \
    --max-num-tokens "$BUDGET" --chunked-prefill "$@"
}
vllm() {
  local name=$1; shift
  start_server "$name" "$VLLM_VENV/bin/vllm" serve "$WEIGHTS" --served-model-name "$MODEL" --port "$PORT" \
    --max-model-len 4096 "$@"
}

# bench NAME RATE: about DURATION seconds of arrivals (MIN_N to MAX_N requests)
bench() {
  local name=$1 rate=$2
  local n; n=$(awk -v r="$rate" -v d="$DURATION" -v lo="$MIN_N" -v hi="$MAX_N" \
               'BEGIN { n = int(r * d); print (n < lo ? lo : (n > hi ? hi : n)) }')
  echo "--- $name: $n sharegpt requests at $rate req/s"
  uv run python -m engine.bench --url "$URL" --rate "$rate" --num-requests "$n" --workload sharegpt \
    --prompt-mean "$PROMPT" --output-mean "$OUTPUT" --max-len "$MAXLEN" \
    --out "$OUT/$name.json" 2>&1 | tee "$OUT/$name.log"
}

phase_check() {
  uv run python experiments/graphed_check.py --model "$MODEL" $CHECK --out "$OUT/check.json" 2>&1 \
    | tee "$OUT/check.log"
}
phase_engine_sweep() {
  engine compiled --compile-decode
  for r in $RATES; do bench "engine-compiled-$r" "$r"; done
  stop_server
  grep -h "steps {" "$OUT/server-compiled.log" | tail -1 || true      # graphed vs eager steps, last log line
}
phase_engine_eager() {
  engine eager
  for r in $EAGER_RATES; do bench "engine-eager-$r" "$r"; done
  stop_server
}
phase_vllm_setup() {
  if [ -x "$VLLM_VENV/bin/vllm" ]; then
    echo "vLLM already in $VLLM_VENV"
  else
    uv venv "$VLLM_VENV" --python 3.12
    uv pip install --python "$VLLM_VENV/bin/python" "vllm==$VLLM_VERSION"
  fi
  "$VLLM_VENV/bin/python" -c "import vllm; print('vllm', vllm.__version__)" | tee "$OUT/vllm-version.log"
}
phase_vllm_sweep() {
  vllm vllm
  for r in $VLLM_RATES; do bench "vllm-$r" "$r"; done
  stop_server
}

if [ $# -gt 0 ]; then
  PHASES="$*"
elif [ -n "${QUICK:-}" ] || ! command -v nvidia-smi > /dev/null; then
  PHASES="check engine-sweep engine-eager"            # no vLLM on the M1
else
  PHASES="check engine-sweep vllm-setup vllm-sweep"
fi
for p in $PHASES; do
  "phase_$(echo "$p" | tr - _)"
done
echo
RUNS=$(ls "$OUT"/engine-*.json "$OUT"/vllm-*.json 2>/dev/null || true)       # check.json is a different format
[ -n "$RUNS" ] && uv run python experiments/report.py $RUNS | tee "$OUT/report.md"
echo "done: rsync results/ back to the M1, then STOP THE POD"
