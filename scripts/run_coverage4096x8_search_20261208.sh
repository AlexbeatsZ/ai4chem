#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TMPDIR=/tmp/.agents
mkdir -p "$TMPDIR"
exec /home/meta/.local/opt/miniforge3/bin/mamba run -n ai4chem python -u "$ROOT/scripts/queue_coverage4096x8_search_20261208.py"
