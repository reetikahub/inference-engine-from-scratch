#!/usr/bin/env bash
# GPU session 5: split mixed steps, SDPA prefill, max 256 sequences; profiled. Qwen3-8B, no vLLM (session 4's
# vLLM 0.35 numbers are the reference: 44.5 req/s, 5,788 output tok/s at the same workload).
# Run from the repo root, after scripts/pod_setup.sh:
#
#     bash scripts/session5.sh                  # everything below, in order (about an hour after setup)
#     bash scripts/session5.sh profile          # or one phase at a time
#
# Phases (logs and JSON go to results/raw/session5/; traces to results/raw/session5/traces/, gitignored):
#     check      compiled (split + SDPA) vs eager engine, offline: identical tokens? offline tok/s. Plus the control:
#                eager vs eager at max 16 sequences, to tell bf16 rounding drift from a bug
#     profile    experiments/profile_engine.py at steady load (256 in flight): step times by kind, then 20 steps
#                under torch.profiler. Three settings: split on, split off, split on with a 4,096-token budget
#     sweep      the request-rate sweep, max 256 sequences, split on. Stops after the first saturated rate
#     nosplit    ablation: the same sweep with --no-split-mixed, a few rates
#     budget     the same sweep with a 4,096-token prefill budget, a few rates
#
# Workload as in sessions 2 and 4: ShareGPT-like lengths (prompt mean 512, output mean 128, each capped at 1024),
# Poisson arrivals, ~90 s of arrivals per rate, 20,000 KV blocks, chunked prefill, --max-blocks-per-seq 128.
# Changed from session 4: --max-num-seqs 256 (was 64); split mixed steps and SDPA prefill are on (new defaults).
#
# A rate counts as saturated when the engine completes requests at under 80% of the offered rate; the sweep stops
# there (the queue only grows past that point, and draining it costs pod time).
#
# Then: uv run python experiments/report.py results/raw/session5/{sweep,nosplit,budget}-*.json -> rows for results.md
#
# Dry run on the M1 first (0.6B on the CPU, tiny workloads; compile runs as aot_eager):
#     MODEL=Qwen3-0.6B QUICK=1 bash scripts/session5.sh
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
[ -d /workspace ] && export UV_PROJECT_ENVIRONMENT=/root/venv-engine     # see pod_setup.sh
MODEL=${MODEL:-Qwen3-8B}
OUT=${OUT:-results/raw/session5}
PORT=${PORT:-8000}
URL=http://127.0.0.1:$PORT
mkdir -p "$OUT"

if [ -n "${QUICK:-}" ]; then
  PROMPT=32; OUTPUT=8; MAXLEN=64
  ENGINE="--num-blocks 256 --max-num-seqs 8 --max-blocks-per-seq 8"; BUDGET=256; BIG_BUDGET=512
  RATES=${RATES:-"1 2"}; NOSPLIT_RATES=${NOSPLIT_RATES:-1}; BUDGET_RATES=${BUDGET_RATES:-1}
  DURATION=6; MIN_N=4; MAX_N=8
  CHECK="--quick --drift-seqs 2"
  PROFILE="--quick"; PROFILE_BIG="--quick --max-num-tokens 128"
else
  PROMPT=512; OUTPUT=128; MAXLEN=1024
  ENGINE="--num-blocks 20000 --max-num-seqs 256 --max-blocks-per-seq 128"; BUDGET=2048; BIG_BUDGET=4096
  # session 4 (max 64 seqs) saturated at ~6.7 req/s; vLLM at ~45
  RATES=${RATES:-"4 8 12 16 24 32 48"}; NOSPLIT_RATES=${NOSPLIT_RATES:-"4 8 12 16"}
  BUDGET_RATES=${BUDGET_RATES:-"8 16 24 32"}
  DURATION=90; MIN_N=40; MAX_N=3000
  CHECK="--num-requests 64 --max-tokens 128 --drift-seqs 16"
  PROFILE="--model $MODEL --max-num-seqs 256 --concurrency 256"
  PROFILE_BIG="$PROFILE --max-num-tokens $BIG_BUDGET"
fi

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
# engine NAME BUDGET [FLAGS...]
engine() {
  local name=$1 budget=$2; shift 2
  start_server "$name" uv run python -m engine.server --model "$MODEL" --port "$PORT" $ENGINE \
    --max-num-tokens "$budget" --chunked-prefill --compile-decode "$@"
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

# saturated NAME RATE: true when the run completed requests at under 80% of the offered rate
saturated() {
  python3 -c "import json, sys; s = json.load(open('$OUT/$1.json'))['summary']; \
sys.exit(0 if s['request_throughput'] < 0.8 * $2 else 1)"
}

# sweep PREFIX BUDGET "RATES" [FLAGS...]: one server, the rates in order, stopping after the first saturated one
sweep() {
  local prefix=$1 budget=$2 rates=$3; shift 3
  engine "$prefix" "$budget" "$@"
  for r in $rates; do
    bench "$prefix-$r" "$r"
    if saturated "$prefix-$r" "$r"; then echo "saturated at $r req/s: stopping this sweep"; break; fi
  done
  stop_server
  grep -h "steps {" "$OUT/server-$prefix.log" | tail -1 || true      # graphed / split / eager steps
}

phase_check() {
  uv run python experiments/graphed_check.py --model "$MODEL" $CHECK --out "$OUT/check.json" 2>&1 \
    | tee "$OUT/check.log"
}
phase_profile() {
  uv run python experiments/profile_engine.py $PROFILE --out "$OUT" --name profile-split 2>&1 \
    | tee "$OUT/profile-split.log"
  uv run python experiments/profile_engine.py $PROFILE --no-split-mixed --out "$OUT" --name profile-nosplit 2>&1 \
    | tee "$OUT/profile-nosplit.log"
  uv run python experiments/profile_engine.py $PROFILE_BIG --out "$OUT" --name profile-split-t$BIG_BUDGET 2>&1 \
    | tee "$OUT/profile-split-t$BIG_BUDGET.log"
}
phase_sweep()   { sweep sweep "$BUDGET" "$RATES"; }
phase_nosplit() { sweep nosplit "$BUDGET" "$NOSPLIT_RATES" --no-split-mixed; }
phase_budget()  { sweep "budget$BIG_BUDGET" "$BIG_BUDGET" "$BUDGET_RATES"; }

PHASES=${*:-"check profile sweep nosplit budget"}
for p in $PHASES; do
  "phase_$p"
done
echo
RUNS=$(ls "$OUT"/sweep-*.json "$OUT"/nosplit-*.json "$OUT"/budget*-*.json 2>/dev/null || true)
[ -n "$RUNS" ] && uv run python experiments/report.py $RUNS | tee "$OUT/report.md"
echo "done: rsync results/ back to the M1, then STOP THE POD"
