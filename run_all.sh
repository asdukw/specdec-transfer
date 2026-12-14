#!/usr/bin/env bash
set -euo pipefail

STAGE="all"
ARGS=("$@")
if [[ ${#ARGS[@]} -gt 0 && "${ARGS[0]}" == "--stage" ]]; then
  STAGE="${ARGS[1]:-all}"
  ARGS=("${ARGS[@]:2}")
fi

export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
python -m specdec.run_all --stage "$STAGE" "${ARGS[@]}"
