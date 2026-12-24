#!/usr/bin/env bash
set -euo pipefail

CKPT_PATH="${1:?Usage: bash scripts/eval.sh CHECKPOINT [DATA_DIR] [DATASET_NAME] [ARCH]}"
# Leave unspecified settings to the checkpoint, especially the Protocol II split.
args=(--checkpoint "$CKPT_PATH" --gpu "${GPU:-0}" --split "${SPLIT:-test}")
if [[ -n "${2:-}" ]]; then args+=(--dataset-dir "$2"); fi
if [[ -n "${3:-}" ]]; then args+=(--dataset-name "$3"); fi
if [[ -n "${4:-}" ]]; then args+=(--arch "$4"); fi
if [[ -n "${PROTOCOL:-}" ]]; then args+=(--protocol "$PROTOCOL"); fi
if [[ -n "${CACHE_DIR:-}" ]]; then args+=(--cache-dir "$CACHE_DIR"); fi

python evaluate.py "${args[@]}"
