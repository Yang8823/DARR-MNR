#!/usr/bin/env bash
set -euo pipefail

DATASET_NAME="${DATASET_NAME:-I-RAVEN}"
DATA_DIR="${DATA_DIR:-./datasets/${DATASET_NAME}}"
CKPT_DIR="${CKPT_DIR:-./ckpts/darr_${DATASET_NAME}}"

python train.py \
  --dataset-name "${DATASET_NAME}" \
  --dataset-dir "${DATA_DIR}" \
  --arch darr_raven \
  --cache-mode "${CACHE_MODE:-mmap}" \
  --image-size "${IMAGE_SIZE:-160}" \
  --epochs "${EPOCHS:-10}" \
  --gpu "${GPU:-0}" \
  --seed "${SEED:-3407}" \
  --amp-dtype "${AMP_DTYPE:-bf16}" \
  --show-detail \
  --ckpt-dir "${CKPT_DIR}" "$@"
