#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MODEL="${MODEL:-${1:-resnet50.tv_in1k}}"
MODE="${MODE:-${2:-100}}"
DATASET="${DATASET:-${3:-${ROOT_DIR}/datasets/imagenet-1k/val}}"
BATCH_SIZE="${BATCH_SIZE:-8}"
WORKERS="${WORKERS:-0}"
DEVICE="${DEVICE:-cpu}"
MODEL_DTYPE="${MODEL_DTYPE:-fp32}"
CONDA_ENV="${CONDA_ENV:-skw_starvla}"
CALIBRATION_BATCHES="${CALIBRATION_BATCHES:-10}"
QUANT_CONFIG="${QUANT_CONFIG:-${ROOT_DIR}/scripts/qconv_qlinear_w8a8_fake_quant.yaml}"
RESULTS_FILE="${RESULTS_FILE:-${ROOT_DIR}/logs/Image_Classification/quant_eval_results.json}"
RESULTS_FORMAT="${RESULTS_FORMAT:-json}"

export HF_HOME="${HF_HOME:-${ROOT_DIR}/models/hf_home}"
export TORCH_HOME="${TORCH_HOME:-${ROOT_DIR}/models/torch_home}"

conda run --no-capture-output -n "${CONDA_ENV}" python "${ROOT_DIR}/quant4risc5/scripts/evaluate_image_classification.py" \
  --model "${MODEL}" \
  --dataset "${DATASET}" \
  --mode "${MODE}" \
  --batch-size "${BATCH_SIZE}" \
  --workers "${WORKERS}" \
  --device "${DEVICE}" \
  --model-dtype "${MODEL_DTYPE}" \
  --quant-config "${QUANT_CONFIG}" \
  --calibration-batches "${CALIBRATION_BATCHES}" \
  --results-format "${RESULTS_FORMAT}" \
  --results-file "${RESULTS_FILE}"
