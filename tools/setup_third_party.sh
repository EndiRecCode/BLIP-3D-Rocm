#!/usr/bin/env bash
# Check out the pinned upstream TRELLIS.2 submodule and apply the BLIP-3D changes on top of it.
# Idempotent: re-running on an already patched checkout is a no-op.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PATCH="${ROOT}/third_party/patches/trellis2-blip3d.patch"
cd "${ROOT}"
case "${1:-}" in
    "") git submodule update --init --recursive third_party/TRELLIS.2 ;;
    --portable) git submodule update --init third_party/TRELLIS.2 ;; # No Eigen/C++ builds for HIP.
    *) echo "usage: bash tools/setup_third_party.sh [--portable]" >&2; exit 2 ;;
esac
cd third_party/TRELLIS.2
if git apply --reverse --check "${PATCH}" 2>/dev/null; then
  echo "TRELLIS.2: BLIP-3D patch already applied"
else
  git apply "${PATCH}"
  echo "TRELLIS.2: applied $(grep -c '^diff --git' "${PATCH}")-file BLIP-3D patch"
fi

if [[ "${1:-}" == --portable ]]; then
  EXTRA="${ROOT}/third_party/patches/trellis2-rocm.patch"
  NATIVE="${ROOT}/third_party/patches/trellis2-native-rocm.patch"
  # The native patch changes two lines introduced by EXTRA. If the native
  # patch is already active, reversing EXTRA alone is not expected to match.
  if ! git apply --reverse --check "${NATIVE}" 2>/dev/null; then
    if ! git apply --reverse --check "${EXTRA}" 2>/dev/null; then git apply "${EXTRA}"; fi
    git apply "${NATIVE}"
  fi
  echo "TRELLIS.2: portable and opt-in native ROCm adapters applied"
fi
