#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

source .venv/bin/activate
mkdir -p "$ROOT_DIR/.mplconfig"
export MPLCONFIGDIR="$ROOT_DIR/.mplconfig"

python src/train.py \
  --train-csv data/splits/train.csv \
  --val-csv data/splits/val.csv \
  --test-csv data/splits/test.csv \
  --epochs "${EPOCHS:-5}" \
  --batch-size "${BATCH_SIZE:-16}" \
  --num-workers "${NUM_WORKERS:-2}"
