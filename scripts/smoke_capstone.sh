#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"
if [ -f capstone.local.sh ]; then . ./capstone.local.sh; fi
export UV_PROJECT_ENVIRONMENT="$ROOT/.venv-capstone"
uv run --locked --no-sync python -m capstone.smoke "$@"
