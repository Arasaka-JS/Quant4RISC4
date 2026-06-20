#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MODEL="${MODEL:-${1:-yolo26n-seg.pt}}"
MODE="${MODE:-${2:-100}}"
DATA="${DATA:-${3:-${ROOT_DIR}/ultralytics/ultralytics/cfg/datasets/coco8-seg.yaml}}"
BATCH_SIZE="${BATCH_SIZE:-8}"
WORKERS="${WORKERS:-0}"
DEVICE="${DEVICE:-cpu}"
CONDA_ENV="${CONDA_ENV:-skw_starvla}"
CALIBRATION_BATCHES="${CALIBRATION_BATCHES:-10}"
QUANT_CONFIG="${QUANT_CONFIG:-${ROOT_DIR}/scripts/qconv_all_conv_only.yaml}"
RESULTS_FILE="${RESULTS_FILE:-${ROOT_DIR}/logs/Image_Segmentation/quant_eval_results.json}"
RESULTS_FORMAT="${RESULTS_FORMAT:-json}"

export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-${ROOT_DIR}/models/ultralytics_config}"

conda run --no-capture-output -n "${CONDA_ENV}" python "${ROOT_DIR}/quant4risc5/scripts/evaluate_image_segmentation.py" \
  --model "${MODEL}" \
  --data "${DATA}" \
  --mode "${MODE}" \
  --batch-size "${BATCH_SIZE}" \
  --workers "${WORKERS}" \
  --device "${DEVICE}" \
  --quant-config "${QUANT_CONFIG}" \
  --calibration-batches "${CALIBRATION_BATCHES}" \
  --results-format "${RESULTS_FORMAT}" \
  --results-file "${RESULTS_FILE}"
