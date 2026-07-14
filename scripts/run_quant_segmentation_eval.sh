#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

MODEL="${MODEL:-${1:-unet}}"
MODE="${MODE:-${2:-100}}"
DATASET="${DATASET:-${3:-datasets/coco8-seg}}"
BACKEND="${BACKEND:-smp}"
ENCODER="${ENCODER:-resnet34}"
ENCODER_WEIGHTS="${ENCODER_WEIGHTS:-imagenet}"
BATCH_SIZE="${BATCH_SIZE:-8}"
WORKERS="${WORKERS:-0}"
DEVICE="${DEVICE:-cpu}"
CONDA_ENV="${CONDA_ENV:-skw_starvla}"
CALIBRATION_BATCHES="${CALIBRATION_BATCHES:-10}"
QUANT_CONFIG="${QUANT_CONFIG:-${ROOT_DIR}/scripts/qconv_qlinear_w8a8_fake_quant.yaml}"
RESULTS_FILE="${RESULTS_FILE:-${ROOT_DIR}/logs/Image_Segmentation/quant_eval_results.json}"
RESULTS_FORMAT="${RESULTS_FORMAT:-json}"
IMGSZ="${IMGSZ:-256}"
NUM_CLASSES="${NUM_CLASSES:-80}"

export HF_HOME="${HF_HOME:-${ROOT_DIR}/models/hf_home}"
export TORCH_HOME="${TORCH_HOME:-${ROOT_DIR}/models/torch_home}"

conda run --no-capture-output -n "${CONDA_ENV}" python "quant4risc5/scripts/evaluate_image_segmentation.py" \
  --backend "${BACKEND}" \
  --model "${MODEL}" \
  --encoder "${ENCODER}" \
  --encoder-weights "${ENCODER_WEIGHTS}" \
  --dataset "${DATASET}" \
  --mode "${MODE}" \
  --batch-size "${BATCH_SIZE}" \
  --workers "${WORKERS}" \
  --device "${DEVICE}" \
  --imgsz "${IMGSZ}" \
  --num-classes "${NUM_CLASSES}" \
  --quant-config "${QUANT_CONFIG}" \
  --calibration-batches "${CALIBRATION_BATCHES}" \
  --results-format "${RESULTS_FORMAT}" \
  --results-file "${RESULTS_FILE}"
