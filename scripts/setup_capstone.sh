#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
export UV_PROJECT_ENVIRONMENT="$ROOT/.venv-capstone"
uv sync --locked --python 3.10.21
printf '\nReady. Run: sh scripts/smoke_capstone.sh\n'
