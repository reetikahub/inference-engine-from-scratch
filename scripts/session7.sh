#!/usr/bin/env bash
# GPU session 7: tuning the Triton paged decode kernel (v2: tiles of several blocks, tl.dot, num_warps/num_stages).
# Short: no sweeps. Run from the repo root, after scripts/pod_setup.sh:
#
#     bash scripts/session7.sh                  # everything below, in order (~20 minutes after setup)
#
# Phases (logs and JSON go to results/raw/session7/; traces to results/raw/session7/traces/, gitignored):
#     kernel     the kernel tests on the GPU (v1 and v2 configurations), then the one-layer microbenchmark: the
#                gather, v1, and v2 over tiles 32/64/128 x warps 4/8 x stages 1/2/3, at batch 1, 64, 256.
#                If a test fails the script stops here.
#     profile    profile_engine at 256 in flight: v1 vs v2 at its defaults (one variable)
#
# Dry run on the M1 (no Triton there: only the CPU tests and the profile with part A's PyTorch version):
#     MODEL=Qwen3-0.6B QUICK=1 bash scripts/session7.sh
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
[ -d /workspace ] && export UV_PROJECT_ENVIRONMENT=/root/venv-engine     # see pod_setup.sh
[ -f /root/pod_env.sh ] && . /root/pod_env.sh                            # CUDA forward compat, if needed
MODEL=${MODEL:-Qwen3-8B}
OUT=${OUT:-results/raw/session7}
mkdir -p "$OUT"

if [ -n "${QUICK:-}" ]; then
  PROFILE="--quick"; ATTNS="gather online"
else
  PROFILE="--model $MODEL --max-num-seqs 256 --concurrency 256"; ATTNS="triton triton2"
fi

phase_kernel() {
  uv run pytest tests/test_paged_attention.py -v 2>&1 | tee "$OUT/kernel-tests.log"
  if [ -n "${QUICK:-}" ]; then echo "(no GPU: microbenchmark skipped)"; return 0; fi
  uv run python experiments/bench_decode_attention.py --out "$OUT/bench-attn.json" 2>&1 | tee "$OUT/bench-attn.log"
}
phase_profile() {
  for attn in $ATTNS; do
    uv run python experiments/profile_engine.py $PROFILE --decode-attention "$attn" --out "$OUT" \
      --name "profile-$attn" 2>&1 | tee "$OUT/profile-$attn.log"
  done
}

PHASES=${*:-"kernel profile"}
for p in $PHASES; do
  "phase_$p"
done
echo "done: rsync results/ back to the M1, then STOP THE POD"
