#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

source .venv/bin/activate
mkdir -p "$ROOT_DIR/.mplconfig"
export MPLCONFIGDIR="$ROOT_DIR/.mplconfig"
python app/app.py
