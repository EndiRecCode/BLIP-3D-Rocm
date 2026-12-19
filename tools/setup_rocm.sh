#!/usr/bin/env bash
# Configure inside an isolated, dedicated Python 3.12 venv. No system modifications.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${VIRTUAL_ENV:?Activate a fresh Python 3.12 venv before running setup}"
py="$VIRTUAL_ENV/bin/python"
"$py" -c 'import sys; assert sys.version_info[:2]==(3,12), "use Python 3.12"'
bash tools/setup_third_party.sh --portable
if [[ -n "${BLIP3D_WHEELHOUSE:-}" ]]; then
  opts=(--no-index --find-links "$BLIP3D_WHEELHOUSE")
  "$py" -m pip install "${opts[@]}" 'torch==2.6.0+rocm6.2.4' 'torchvision==0.21.0+rocm6.2.4'
else
  opts=()
  "$py" -m pip install --index-url https://download.pytorch.org/whl/rocm6.2.4 'torch==2.6.0+rocm6.2.4' 'torchvision==0.21.0+rocm6.2.4'
fi
"$py" -c 'import torch; assert torch.version.hip, "expected ROCm PyTorch, not CUDA or CPU"'
"$py" -m pip install "${opts[@]}" -r requirements-rocm-infer.txt
"$py" -m pip check
echo "Ready. Prepare weights separately. See docs/ROCM.md."
