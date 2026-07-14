#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

MODEL="${1:-resnet101.tv_in1k}"
MODE="${2:-100}"
DATASET="${3:-datasets/imagenet-1k/val}"
BATCH_SIZE="${BATCH_SIZE:-128}"
WORKERS="${WORKERS:-4}"
DEVICE="${DEVICE:-cuda}"
MODEL_DTYPE="${MODEL_DTYPE:-fp32}"
RESULTS_FILE="${RESULTS_FILE:-${ROOT_DIR}/logs/Image_Classification/float_eval_results.json}"
RESULTS_FORMAT="${RESULTS_FORMAT:-json}"
CONDA_ENV="${CONDA_ENV:-skw_starvla}"

export HF_HOME="${HF_HOME:-${ROOT_DIR}/models/hf_home}"
export TORCH_HOME="${TORCH_HOME:-${ROOT_DIR}/models/torch_home}"

conda run --no-capture-output -n "${CONDA_ENV}" python "quant4risc5/scripts/evaluate_image_classification.py" \
  --model "${MODEL}" \
  --dataset "${DATASET}" \
  --mode "${MODE}" \
  --batch-size "${BATCH_SIZE}" \
  --workers "${WORKERS}" \
  --device "${DEVICE}" \
  --model-dtype "${MODEL_DTYPE}" \
  --results-format "${RESULTS_FORMAT}" \
  --results-file "${RESULTS_FILE}"
