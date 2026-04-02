#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ ! -d ".venv" ]]; then
  bash scripts/setup_local.sh
fi

source .venv/bin/activate
mkdir -p "$ROOT_DIR/.mplconfig"
export MPLCONFIGDIR="$ROOT_DIR/.mplconfig"

python scripts/prepare_pneumonia_csv.py --dataset-dir archive/Pneumonia_Dataset --output-dir data/splits

if [[ ! -f "checkpoints/best_resnet50_pneumonia.pth" ]]; then
  bash scripts/train_local.sh
fi

python scripts/copy_sample_images.py --test-csv data/splits/test.csv --output-dir sample_images --count 3

bash scripts/run_flask.sh
