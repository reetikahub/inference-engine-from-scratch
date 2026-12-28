#!/usr/bin/env bash
# The scheduler post's run: prefix caching, chunked prefill and preemption, each on vs off, on a workload built to
# exercise it, for our final engine (the triton-v2 rung) and, for the first two, vLLM. Then
# experiments/fill_sched.py turns the results into the post's sched.* numbers. Run from the repo root, after
# scripts/pod_setup.sh (and the vllm-setup phase of final.sh, or let this script install vLLM):
#
#     bash scripts/scheduler.sh                     # every phase below, in order
#     bash scripts/scheduler.sh prefix chunked      # or some phases
#
# Phases (logs and JSON go to results/raw/scheduler/):
#     env        GPU, versions
#     prefix     multi-turn chat (engine/bench.py --workload multiturn): ours and vLLM, prefix caching on and off.
#                Each is a sweep of conversation rates from COMPARE_CONV_RATE up, stopping after the first saturated
#                one: the first rate is the on/off latency comparison, the sweep gives capacity
#     chunked    chat plus a share of long prompts (--workload mixed), at one rate: ours and vLLM, chunked prefill
#                on (budget CHUNK_BUDGET) and off (whole prompts, budget OFF_BUDGET)
#     preempt    ours only (needs stop_after_tokens): a small KV cache, every request asking for max_tokens RESERVE
#                but stopping at its own length. Preemption off reserves the worst case; on allocates as it goes
#
# Dry run on the M1 (0.6B on the CPU, tiny workloads, no vLLM, PyTorch decode attention instead of Triton):
#     MODEL=Qwen3-0.6B QUICK=1 bash scripts/scheduler.sh
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
[ -d /workspace ] && export UV_PROJECT_ENVIRONMENT=/root/venv-engine     # see pod_setup.sh
[ -f /root/pod_env.sh ] && . /root/pod_env.sh
MODEL=${MODEL:-Qwen3-8B}
WEIGHTS=weights/$MODEL
OUT=${OUT:-results/raw/scheduler}
PORT=${PORT:-8000}
URL=http://127.0.0.1:$PORT
VLLM_VENV=${VLLM_VENV:-/root/venv-vllm}
VLLM_VERSION=${VLLM_VERSION:-0.35.0}
mkdir -p "$OUT"

if [ -n "${QUICK:-}" ]; then
  SEQS=8; BLOCKS=512; MAX_BLOCKS=32; SMALL_BLOCKS=12
  CHUNK_BUDGET=64; OFF_BUDGET=256
  # multiturn: turns, first message, later messages, replies, cap per message, think time
  TURNS=3; FIRST=32; MSG=8; REPLY=8; MSG_CAP=32; THINK=0.2
  COMPARE_CONV_RATE=1; OURS_CONV_RATES="1 2"; VLLM_CONV_RATES="1 2"; CONV_DURATION=4; MIN_CONV=3; MAX_CONV=6
  # mixed: chat prompt mean, output mean, cap, long share and length, rate, requests
  CHAT=32; OUT_MEAN=8; CAP=64; LONG_FRAC=0.25; LONG_LEN=200; MIXED_RATE=2; MIXED_N=8
  RESERVE=64; PREEMPT_RATE=4; PREEMPT_N=12
  BENCH_TIMEOUT=900
else
  SEQS=256; BLOCKS=20000; MAX_BLOCKS=640; SMALL_BLOCKS=${SMALL_BLOCKS:-1200}   # 3000 never filled (16 running)
  CHUNK_BUDGET=2048; OFF_BUDGET=10240
  TURNS=6; FIRST=512; MSG=128; REPLY=128; MSG_CAP=512; THINK=1.0
  COMPARE_CONV_RATE=1; OURS_CONV_RATES="1 1.5 2 3 4 6 8 12 16"; VLLM_CONV_RATES="1 2 3 4 6 8 10 12 16"
  CONV_DURATION=60; MIN_CONV=30; MAX_CONV=1000
  CHAT=512; OUT_MEAN=128; CAP=1024; LONG_FRAC=0.1; LONG_LEN=8000; MIXED_RATE=4; MIXED_N=240
  RESERVE=1024; PREEMPT_RATE=8; PREEMPT_N=480
  BENCH_TIMEOUT=1500
fi

TIMEOUT=$(command -v timeout || command -v gtimeout || true)

SERVER=
SERVER_CMD=()
SERVER_NAME=
stop_server() {
  if [ -n "$SERVER" ]; then kill "$SERVER" 2>/dev/null || true; wait "$SERVER" 2>/dev/null || true; SERVER=; fi
}
trap stop_server EXIT

# start_server NAME COMMAND...: start it in the background, wait for /health, send one warm-up request
start_server() {
  SERVER_NAME=$1; shift
  SERVER_CMD=("$@")
  echo "=== $SERVER_NAME: $*"
  "$@" >> "$OUT/server-$SERVER_NAME.log" 2>&1 &
  SERVER=$!
  for _ in $(seq 1800); do
    if curl -sf "$URL/health" > /dev/null; then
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

# ours NAME [EXTRA FLAGS...]: the final engine (the triton-v2 rung's flags), without the scheduler flags
ours() {
  local name=$1; shift
  local flags; flags=$(uv run python experiments/ladder.py --flags triton-v2 "$SEQS")
  if [ -n "${QUICK:-}" ]; then flags="${flags//triton2/online}"; fi        # no Triton on the M1
  # shellcheck disable=SC2086
  start_server "$name" uv run python -m engine.server --model "$MODEL" --port "$PORT" \
    --max-blocks-per-seq "$MAX_BLOCKS" $flags "$@"
}
vllm() {
  local name=$1; shift
  start_server "$name" "$VLLM_VENV/bin/vllm" serve "$WEIGHTS" --served-model-name "$MODEL" --port "$PORT" \
    --max-num-seqs "$SEQS" "$@"
}
have_vllm() { [ -z "${QUICK:-}" ] && command -v nvidia-smi > /dev/null; }

# run NAME BENCH-ARGS...: one benchmark, skipped if its JSON exists (resumable); a timeout leaves no JSON
run() {
  local name=$1; shift
  if [ -f "$OUT/$name.json" ]; then echo "--- $name: have it already"; return 0; fi
  echo "--- $name: $*"
  # shellcheck disable=SC2086
  ${TIMEOUT:+$TIMEOUT "$BENCH_TIMEOUT"} uv run python -m engine.bench --url "$URL" "$@" --out "$OUT/$name.json" \
    2>&1 | tee "$OUT/$name.log" || echo "(bench $name did not finish)"
}

multiturn() {   # multiturn NAME RATE: about CONV_DURATION seconds of conversation starts
  local n; n=$(awk -v r="$2" -v d="$CONV_DURATION" -v lo="$MIN_CONV" -v hi="$MAX_CONV" \
               'BEGIN { n = int(r * d); print (n < lo ? lo : (n > hi ? hi : n)) }')
  run "$1" --workload multiturn --rate "$2" --num-requests "$n" --turns "$TURNS" --prompt-mean "$FIRST" \
    --msg-mean "$MSG" --output-mean "$REPLY" --max-len "$MSG_CAP" --think-time "$THINK"
}

# conv_sweep PREFIX "RATES": multiturn at each rate, stopping after the first saturated one
conv_sweep() {
  local prefix=$1 first=1
  for r in $2; do
    multiturn "sweep-$prefix-$r" "$r"
    if python3 experiments/saturation.py "$OUT/sweep-$prefix-$r.json"; then
      echo "saturated at $r conversations/s"
      if [ $first = 1 ]; then
        local half; half=$(awk -v r="$r" 'BEGIN { print r / 2 }')
        [ -f "$OUT/sweep-$prefix-$r.json" ] || restart_server
        multiturn "sweep-$prefix-$half" "$half"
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
  uv run python -c "import json, torch; print(json.dumps({'torch': torch.__version__,
    'gpu': torch.cuda.get_device_name() if torch.cuda.is_available() else None}))" | tee "$OUT/env.json"
  if have_vllm; then
    if [ ! -x "$VLLM_VENV/bin/vllm" ]; then
      uv venv "$VLLM_VENV" --python 3.12
      uv pip install --python "$VLLM_VENV/bin/python" "vllm==$VLLM_VERSION"
    fi
    "$VLLM_VENV/bin/python" -c "import vllm; print(vllm.__version__)" | tee "$OUT/vllm-version.log"
  fi
}

phase_prefix() {
  local common="--num-blocks $BLOCKS --max-num-seqs $SEQS --max-num-tokens $CHUNK_BUDGET --chunked-prefill"
  # shellcheck disable=SC2086
  ours prefix-ours-on $common
  conv_sweep prefix-ours-on "$OURS_CONV_RATES"
  stop_server
  # shellcheck disable=SC2086
  ours prefix-ours-off $common --no-prefix-caching
  conv_sweep prefix-ours-off "$OURS_CONV_RATES"
  stop_server
  if have_vllm; then
    vllm prefix-vllm-on --max-model-len 8192 --max-num-batched-tokens "$CHUNK_BUDGET"
    conv_sweep prefix-vllm-on "$VLLM_CONV_RATES"
    stop_server
    vllm prefix-vllm-off --max-model-len 8192 --max-num-batched-tokens "$CHUNK_BUDGET" --no-enable-prefix-caching
    conv_sweep prefix-vllm-off "$VLLM_CONV_RATES"
    stop_server
  fi
}

phase_chunked() {
  local mixed="--workload mixed --rate $MIXED_RATE --num-requests $MIXED_N --prompt-mean $CHAT --output-mean $OUT_MEAN
    --max-len $CAP --long-frac $LONG_FRAC --long-len $LONG_LEN"
  # shellcheck disable=SC2086
  ours chunked-ours-on --num-blocks "$BLOCKS" --max-num-seqs "$SEQS" --max-num-tokens "$CHUNK_BUDGET" --chunked-prefill
  # shellcheck disable=SC2086
  run feat-chunked-ours-on $mixed
  stop_server
  ours chunked-ours-off --num-blocks "$BLOCKS" --max-num-seqs "$SEQS" --max-num-tokens "$OFF_BUDGET"
  # shellcheck disable=SC2086
  run feat-chunked-ours-off $mixed
  stop_server
  if have_vllm; then
    vllm chunked-vllm-on --max-model-len "$OFF_BUDGET" --max-num-batched-tokens "$CHUNK_BUDGET"
    # shellcheck disable=SC2086
    run feat-chunked-vllm-on $mixed
    stop_server
    vllm chunked-vllm-off --max-model-len "$OFF_BUDGET" --max-num-batched-tokens "$OFF_BUDGET" --no-enable-chunked-prefill
    # shellcheck disable=SC2086
    run feat-chunked-vllm-off $mixed
    stop_server
  fi
}

phase_preempt() {
  local load="--workload sharegpt --rate $PREEMPT_RATE --num-requests $PREEMPT_N --prompt-mean $CHAT
    --output-mean $OUT_MEAN --max-len $CAP --reserve-max-tokens $RESERVE"
  local common="--num-blocks $SMALL_BLOCKS --max-num-seqs $SEQS --max-num-tokens $CHUNK_BUDGET --chunked-prefill"
  # shellcheck disable=SC2086
  ours preempt-on $common --preemption
  # shellcheck disable=SC2086
  run feat-preempt-on $load
  stop_server
  # shellcheck disable=SC2086
  ours preempt-off $common
  # shellcheck disable=SC2086
  run feat-preempt-off $load
  stop_server
}

PHASES=${*:-"env prefix chunked preempt"}
for p in $PHASES; do
  echo "##### phase $p ($(date -u +%H:%M:%S))"
  "phase_$p"
done
echo
uv run python experiments/fill_sched.py "$OUT" - | tee "$OUT/sched-vars.yml"
echo "scheduler run done: rsync results/ back to the M1, then DELETE THE POD"
