#!/usr/bin/env bash

set -euo pipefail

export OMP_NUM_THREADS=1 OPENCV_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2

INPUT_DIR="${INPUT_DIR:-/input}"
OUTPUT_DIR="${OUTPUT_DIR:-/output}"

if [[ ! -f "${INPUT_DIR}/manifest.csv" ]]; then
  if [[ -n "${DEV_KEEP_ALIVE:-}" ]]; then
    echo "manifest.csv not found; DEV_KEEP_ALIVE is set, sleeping."
    exec sleep infinity
  fi
  echo "error: ${INPUT_DIR}/manifest.csv not found." >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"

set +e
python /app/infer.py
EXIT_CODE=$?
set -e

if [[ ! -s "${OUTPUT_DIR}/predictions.csv" ]]; then
  echo "error: ${OUTPUT_DIR}/predictions.csv missing or empty." >&2
  exit "${EXIT_CODE:-1}"
fi

exit 0
