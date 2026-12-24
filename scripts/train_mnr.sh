#!/usr/bin/env bash
set -euo pipefail

PROTOCOL="${PROTOCOL:-1}"
CKPT_DIR="${CKPT_DIR:-./ckpts/darr_mnr_p${PROTOCOL}}"
data=(--dataset-dir "${DATA_DIR:-./datasets/MNR}")
if [[ -n "${CACHE_DIR:-}" ]]; then
  data+=(--cache-dir "$CACHE_DIR" --cache-mode "${CACHE_MODE:-mmap}")
fi

python train.py "${data[@]}" \
  --protocol "$PROTOCOL" --gpu "${GPU:-0}" --seed "${SEED:-3407}" \
  --amp-dtype "${AMP_DTYPE:-bf16}" --ckpt-dir "$CKPT_DIR" "$@"
