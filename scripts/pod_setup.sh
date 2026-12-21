#!/usr/bin/env bash
# One-time setup on a RunPod GPU pod (Ubuntu image with CUDA, e.g. runpod/pytorch). Run from the repo root:
#     bash scripts/pod_setup.sh
#
# Getting the code onto the pod (the repo is private, so don't put a GitHub token on a rented machine):
#     on the M1:  rsync -az --no-owner --no-group --exclude weights --exclude .venv -e "ssh -p <port>" ./ root@<pod-ip>:/workspace/engine
# Getting results back at the end of the session:
#     on the M1:  rsync -az -e "ssh -p <port>" root@<pod-ip>:/workspace/engine/results/ ./results/
set -euo pipefail

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# uv: the same lockfile as on the M1, so the same torch and transformers versions
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
# /workspace on RunPod is a network filesystem: keep the venv (thousands of small files) on local disk
[ -d /workspace ] && export UV_PROJECT_ENVIRONMENT=/root/venv-engine
uv sync

# The lockfile's torch is built for CUDA 13. On a host whose driver is older (e.g. 570, CUDA 12.8), torch can't see
# the GPU; NVIDIA's forward-compatibility package runs the newer CUDA on the older driver (data-centre GPUs only).
# Its path goes into /root/pod_env.sh, which the session scripts source.
rm -f /root/pod_env.sh
if ! uv run python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
  cuda=$(uv run python -c "import torch; print(torch.version.cuda.replace('.', '-'))")
  echo "driver too old for torch's CUDA ${cuda//-/.}: installing cuda-compat-$cuda"
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "cuda-compat-$cuda"
  compat=/usr/local/cuda-${cuda//-/.}/compat
  echo "export LD_LIBRARY_PATH=$compat\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH} TRITON_LIBCUDA_PATH=$compat" > /root/pod_env.sh
fi
[ -f /root/pod_env.sh ] && . /root/pod_env.sh
uv run python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('torch', torch.__version__, 'on', torch.cuda.get_device_name())"

# Weights into weights/ (gitignored). 0.6B for the tests and quick checks, 8B (16.4 GB) for the measurements.
uv run hf download Qwen/Qwen3-0.6B --local-dir weights/Qwen3-0.6B
uv run hf download Qwen/Qwen3-8B --local-dir weights/Qwen3-8B

# The unit tests run on the CPU, exactly as on the M1: they check the logic, not the GPU
uv run pytest -q
echo "setup done"
