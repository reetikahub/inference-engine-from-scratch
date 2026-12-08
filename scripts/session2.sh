#!/usr/bin/env bash
# GPU session 2 (Day 18): your engine vs vLLM on Qwen3-8B. Run from the repo root, after scripts/pod_setup.sh.
#
#     bash scripts/session2.sh                  # everything below, in order
#     bash scripts/session2.sh engine-prefix    # or one phase at a time
#
# Day 19 re-run, after splitting mixed steps (engine phases only, into a new folder so session 2 stays as the "before"):
#     OUT=results/raw/session2b bash scripts/session2.sh engine-profile engine-chunked engine-prefix engine-sweep
#
# Phases (each starts its server, benchmarks it, stops it; JSON + logs go to results/raw/session2/):
#     engine-profile   Day 9's decode roofline and profiles again, now with batched decode attention (no server)
#     engine-chunked   chunked prefill off (budget 2048, prompts prefilled whole) vs on (budget 512): p99 TPOT/ITL
#     engine-prefix    prefix caching on vs off, on the shared-prefix workload: TTFT
#     engine-sweep     request-rate sweep with chunked prefill on: find where p99 TTFT passes 1 s
#     vllm-setup       install vLLM in its own venv (its torch differs from ours)
#     vllm             the same sweep and the same prefix on/off pair on vLLM
#     vllm-chunked-off vLLM with chunked prefill off (the one ablation; if time is left)
#
# Then: uv run python experiments/report.py results/raw/session2/*.json  -> rows for results.md
#
# Dry run on the M1 first (0.6B on the CPU, tiny workloads, no vLLM):
#     MODEL=Qwen3-0.6B QUICK=1 bash scripts/session2.sh
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
[ -d /workspace ] && export UV_PROJECT_ENVIRONMENT=/root/venv-engine     # see pod_setup.sh
MODEL=${MODEL:-Qwen3-8B}
WEIGHTS=weights/$MODEL
OUT=${OUT:-results/raw/session2}     # Day 19 re-run after the split fix: OUT=results/raw/session2b
PORT=${PORT:-8000}
URL=http://127.0.0.1:$PORT
VLLM_VENV=${VLLM_VENV:-/root/venv-vllm}
mkdir -p "$OUT"

if [ -n "${QUICK:-}" ]; then
  PROMPT=32; OUTPUT=8; MAXLEN=64; PREFIX=64; SUFFIX=16
  ENGINE="--num-blocks 256"; BIG=256; SMALL=64
  RATES=${RATES:-"0.5 1"}; ABLATION_RATE=${ABLATION_RATE:-0.5}
  DURATION=6; MIN_N=4; MAX_N=8
  PROFILE="--quick"; PROFILE_BATCHES="1 4"; PROFILE_CONTEXT=256; MIXED="--batch 3 --prefill 32"
else
  PROMPT=512; OUTPUT=128; MAXLEN=1024; PREFIX=1024; SUFFIX=128
  ENGINE="--num-blocks 20000 --max-num-seqs 64"; BIG=2048; SMALL=512
  RATES=${RATES:-"1 2 3 4 6 8"}; ABLATION_RATE=${ABLATION_RATE:-1}
  VLLM_RATES=${VLLM_RATES:-"2 4 8 16 32 48 64"}; VLLM_ABLATION_RATE=${VLLM_ABLATION_RATE:-8}
  DURATION=90; MIN_N=40; MAX_N=400; VLLM_MAX_N=3000
  PROFILE="--prompt 512 --batch 1 8 64"; PROFILE_BATCHES="1 8 64"; PROFILE_CONTEXT=2048; MIXED="--batch 63 --prefill 512"
fi
VLLM_RATES=${VLLM_RATES:-$RATES}; VLLM_ABLATION_RATE=${VLLM_ABLATION_RATE:-$ABLATION_RATE}; VLLM_MAX_N=${VLLM_MAX_N:-$MAX_N}

SERVER=
stop_server() {
  if [ -n "$SERVER" ]; then kill "$SERVER" 2>/dev/null || true; wait "$SERVER" 2>/dev/null || true; SERVER=; fi
}
trap stop_server EXIT

# start_server NAME COMMAND...: start it in the background and wait until /health answers
start_server() {
  local name=$1; shift
  echo "=== $name: $*"
  "$@" > "$OUT/server-$name.log" 2>&1 &
  SERVER=$!
  for _ in $(seq 900); do
    if curl -sf "$URL/health" > /dev/null; then
      # one request first, so CUDA warmup (kernel selection, allocator growth) isn't in the first run's p99
      curl -sf "$URL/v1/completions" -H 'Content-Type: application/json' \
        -d "{\"model\": \"$MODEL\", \"prompt\": [1000, 1001, 1002], \"max_tokens\": 4}" > /dev/null
      return 0
    fi
    if ! kill -0 "$SERVER" 2>/dev/null; then
      echo "server $name died:"; tail -20 "$OUT/server-$name.log"; SERVER=; return 1
    fi
    sleep 1
  done
  echo "server $name not ready after 15 minutes"; stop_server; return 1
}
engine() { local name=$1; shift; start_server "$name" uv run python -m engine.server --model "$MODEL" --port "$PORT" $ENGINE "$@"; }
vllm() {
  local name=$1; shift
  start_server "$name" "$VLLM_VENV/bin/vllm" serve "$WEIGHTS" --served-model-name "$MODEL" --port "$PORT" \
    --max-model-len 4096 "$@"
}

# bench NAME RATE WORKLOAD: about DURATION seconds of arrivals (MIN_N to MAX_N requests)
bench() {
  local name=$1 rate=$2 workload=$3
  local n; n=$(awk -v r="$rate" -v d="$DURATION" -v lo="$MIN_N" -v hi="$MAX_N" \
               'BEGIN { n = int(r * d); print (n < lo ? lo : (n > hi ? hi : n)) }')
  local prompt=$PROMPT; [ "$workload" = shared-prefix ] && prompt=$SUFFIX
  echo "--- $name: $n $workload requests at $rate req/s"
  uv run python -m engine.bench --url "$URL" --rate "$rate" --num-requests "$n" --workload "$workload" \
    --prefix-len "$PREFIX" --prompt-mean "$prompt" --output-mean "$OUTPUT" --max-len "$MAXLEN" \
    --out "$OUT/$name.json" 2>&1 | tee "$OUT/$name.log"
}

phase_engine_profile() {
  uv run python experiments/roofline.py --model "$MODEL" --impl engine $PROFILE 2>&1 | tee "$OUT/engine-roofline.log"
  for b in $PROFILE_BATCHES; do
    uv run python experiments/profile_step.py --model "$MODEL" --batch "$b" --context "$PROFILE_CONTEXT" 2>&1 \
      | tee "$OUT/engine-profile-b$b.log"
  done
  # the step continuous batching actually runs: a decode batch plus one arriving prompt's prefill (Day 19)
  uv run python experiments/profile_step.py --model "$MODEL" --context "$PROFILE_CONTEXT" $MIXED 2>&1 \
    | tee "$OUT/engine-profile-mixed.log"
}
phase_engine_chunked() {
  engine chunked-off --max-num-tokens "$BIG"
  bench engine-chunked-off "$ABLATION_RATE" sharegpt; stop_server
  engine chunked-on --max-num-tokens "$SMALL" --chunked-prefill
  bench engine-chunked-on "$ABLATION_RATE" sharegpt; stop_server
}
phase_engine_prefix() {
  engine prefix-on --max-num-tokens "$BIG"
  bench engine-prefix-on "$ABLATION_RATE" shared-prefix; stop_server
  engine prefix-off --max-num-tokens "$BIG" --no-prefix-caching
  bench engine-prefix-off "$ABLATION_RATE" shared-prefix; stop_server
}
phase_engine_sweep() {
  engine sweep --max-num-tokens "$BIG" --chunked-prefill
  for r in $RATES; do bench "engine-sweep-$r" "$r" sharegpt; done
  stop_server
}
phase_vllm_setup() {
  [ -x "$VLLM_VENV/bin/vllm" ] && { echo "vLLM already in $VLLM_VENV"; return; }
  uv venv "$VLLM_VENV" --python 3.12
  uv pip install --python "$VLLM_VENV/bin/python" vllm
  "$VLLM_VENV/bin/python" -c "import vllm; print('vllm', vllm.__version__)" | tee "$OUT/vllm-version.log"
}
phase_vllm() {
  local MAX_N=$VLLM_MAX_N           # vLLM is far faster: keep ~90 s of arrivals even at 64 req/s
  vllm vllm
  for r in $VLLM_RATES; do bench "vllm-sweep-$r" "$r" sharegpt; done
  bench vllm-prefix-on "$VLLM_ABLATION_RATE" shared-prefix; stop_server
  vllm vllm-prefix-off --no-enable-prefix-caching
  bench vllm-prefix-off "$VLLM_ABLATION_RATE" shared-prefix; stop_server
}
phase_vllm_chunked_off() {
  # Without chunking, one step must hold a whole prompt: the budget must cover the longest one
  vllm vllm-chunked-off --no-enable-chunked-prefill --max-num-batched-tokens 4096
  bench vllm-chunked-off "$VLLM_ABLATION_RATE" sharegpt; stop_server    # compare with vllm-sweep-$VLLM_ABLATION_RATE
}

if [ $# -gt 0 ]; then
  PHASES="$*"
elif [ -n "${QUICK:-}" ] || ! command -v nvidia-smi > /dev/null; then
  PHASES="engine-profile engine-chunked engine-prefix engine-sweep"   # no vLLM on the M1
else
  PHASES="engine-profile engine-chunked engine-prefix engine-sweep vllm-setup vllm vllm-chunked-off"
fi
for p in $PHASES; do
  "phase_$(echo "$p" | tr - _)"
done
echo
ls "$OUT"/*.json > /dev/null 2>&1 && uv run python experiments/report.py "$OUT"/*.json | tee "$OUT/report.md"
echo "done: rsync results/ back to the M1, then STOP THE POD"
