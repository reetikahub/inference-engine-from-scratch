#!/usr/bin/env bash
# GPU session 6: the Triton paged decode kernel. Qwen3-8B, no vLLM (session 4's vLLM numbers are the reference).
# Run from the repo root, after scripts/pod_setup.sh:
#
#     bash scripts/session6.sh                  # everything below, in order
#     bash scripts/session6.sh kernel           # or one phase at a time
#
# Phases (logs and JSON go to results/raw/session6/; traces to results/raw/session6/traces/, gitignored):
#     kernel     the kernel tests on the GPU (correctness vs the gather, stale cache values, 8B shapes, inside
#                torch.compile + CUDA graphs, engine tokens), then the one-layer microbenchmark: gather eager,
#                gather compiled, Triton at batch 1, 64, 256. If a test fails the script stops here.
#     check      compiled engine with the Triton kernel vs the eager engine with the gather, offline, on 8B
#     profile    profile_engine at 256 in flight, gather vs Triton; everything else identical (one variable)
#     sweep      the request-rate sweep with Triton, same settings as session 5's sweep (which used the gather).
#                Stops after the first saturated rate.
#     gsweep     the same sweep with the gather, on this pod: session 6 runs on an H100 NVL (the SXM was out of
#                stock), so session 5's sweep isn't a one-variable comparison. A few rates.
#
# Workload as in session 5: ShareGPT-like lengths (prompt mean 512, output mean 128, each capped at 1024), Poisson
# arrivals, ~90 s of arrivals per rate, 20,000 KV blocks, max 256 sequences, chunked prefill (budget 2,048),
# split mixed steps, SDPA prefill, --max-blocks-per-seq 128.
#
# Then: uv run python experiments/report.py results/raw/session6/{sweep,gsweep}-*.json -> rows for results.md
#
# Dry run on the M1 first (0.6B on the CPU, tiny workloads; Triton can't run there, so part A's PyTorch version
# stands in for it, and the kernel phase runs only the tests that run on the CPU):
#     MODEL=Qwen3-0.6B QUICK=1 bash scripts/session6.sh
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
[ -d /workspace ] && export UV_PROJECT_ENVIRONMENT=/root/venv-engine     # see pod_setup.sh
[ -f /root/pod_env.sh ] && . /root/pod_env.sh                            # CUDA forward compat, if needed
MODEL=${MODEL:-Qwen3-8B}
OUT=${OUT:-results/raw/session6}
PORT=${PORT:-8000}
URL=http://127.0.0.1:$PORT
mkdir -p "$OUT"

if [ -n "${QUICK:-}" ]; then
  ATTN=${ATTN:-online}
  PROMPT=32; OUTPUT=8; MAXLEN=64
  ENGINE="--num-blocks 256 --max-num-seqs 8 --max-blocks-per-seq 8"; BUDGET=256
  RATES=${RATES:-"1 2"}; GATHER_RATES=${GATHER_RATES:-1}
  DURATION=6; MIN_N=4; MAX_N=8
  CHECK="--quick"
  PROFILE="--quick"
else
  ATTN=${ATTN:-triton}
  PROMPT=512; OUTPUT=128; MAXLEN=1024
  ENGINE="--num-blocks 20000 --max-num-seqs 256 --max-blocks-per-seq 128"; BUDGET=2048
  # session 5 (gather, same settings) saturated at 8 req/s (5.6 achieved); vLLM at ~45
  RATES=${RATES:-"4 8 12 16 24 32 48"}; GATHER_RATES=${GATHER_RATES:-"4 8 12"}
  DURATION=90; MIN_N=40; MAX_N=3000
  CHECK="--num-requests 64 --max-tokens 128 --max-num-seqs 64"
  PROFILE="--model $MODEL --max-num-seqs 256 --concurrency 256"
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

phase_kernel() {
  # pipefail: a failing test stops the script (set -e), before any 8B work
  uv run pytest tests/test_paged_attention.py -v 2>&1 | tee "$OUT/kernel-tests.log"
  if [ -n "${QUICK:-}" ]; then echo "(no GPU: microbenchmark skipped)"; return 0; fi
  uv run python experiments/bench_decode_attention.py --out "$OUT/bench-attn.json" 2>&1 | tee "$OUT/bench-attn.log"
}
phase_check() {
  uv run python experiments/graphed_check.py --model "$MODEL" $CHECK --decode-attention "$ATTN" \
    --out "$OUT/check.json" 2>&1 | tee "$OUT/check.log"
}
phase_profile() {
  for attn in gather "$ATTN"; do
    uv run python experiments/profile_engine.py $PROFILE --decode-attention "$attn" --out "$OUT" \
      --name "profile-$attn" 2>&1 | tee "$OUT/profile-$attn.log"
  done
}
# sweep PREFIX ATTENTION "RATES": one server, the rates in order, stopping after the first saturated one
sweep() {
  local prefix=$1 attn=$2 rates=$3
  start_server "$prefix" uv run python -m engine.server --model "$MODEL" --port "$PORT" $ENGINE \
    --max-num-tokens "$BUDGET" --chunked-prefill --compile-decode --decode-attention "$attn"
  for r in $rates; do
    bench "$prefix-$r" "$r"
    if saturated "$prefix-$r" "$r"; then echo "saturated at $r req/s: stopping this sweep"; break; fi
  done
  stop_server
  grep -h "steps {" "$OUT/server-$prefix.log" | tail -1 || true      # graphed / split / eager steps
}
phase_sweep()  { sweep sweep "$ATTN" "$RATES"; }
phase_gsweep() { sweep gsweep gather "$GATHER_RATES"; }

PHASES=${*:-"kernel check profile sweep gsweep"}
for p in $PHASES; do
  "phase_$p"
done
echo
RUNS=$(ls "$OUT"/sweep-*.json "$OUT"/gsweep-*.json 2>/dev/null || true)
[ -n "$RUNS" ] && uv run python experiments/report.py $RUNS | tee "$OUT/report.md"
echo "done: rsync results/ back to the M1, then STOP THE POD"
