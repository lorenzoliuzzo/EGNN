#!/usr/bin/env bash
# Finish benchmarks/deflation.py: runs only the configurations missing from
# results/deflation.json (on 2026-12-08: L = 32, configurations 0-4), saving after each one.
#   benchmarks/resume_deflation.sh
# Peaks near 7 GB at L = 32 (dense 4096 x 4096 eigensolve and its workspace); CPU only.
set -euo pipefail
cd "$(dirname "$0")/.."

avail_gb=$(awk '/MemAvailable/ {printf "%d", $2 / 1048576}' /proc/meminfo)
if [ "$avail_gb" -lt 8 ]; then
  echo "only ${avail_gb} GB free; close something heavy and rerun (needs ~8 GB)" >&2
  exit 1
fi

CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 \
  "${PYTHON:-/home/lollinux/projects/egnn/.venv/bin/python}" -u benchmarks/deflation.py 2>&1 \
  | grep -v -i warn

echo
echo "done; to record it:"
echo "  git add results/deflation.json && git commit -m 'Finish the L = 32 deflation run'"
