#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PRETRAINED="${PRETRAINED:-${1:-vggface2}}"
MODE="${MODE:-${2:-100}}"
DATASET="${DATASET:-${3:-${ROOT_DIR}/datasets/lfw}}"
BATCH_SIZE="${BATCH_SIZE:-8}"
WORKERS="${WORKERS:-0}"
DEVICE="${DEVICE:-cpu}"
CONDA_ENV="${CONDA_ENV:-skw_starvla}"
CALIBRATION_BATCHES="${CALIBRATION_BATCHES:-10}"
QUANT_CONFIG="${QUANT_CONFIG:-${ROOT_DIR}/scripts/qconv_qlinear_w8a8_fake_quant.yaml}"
RESULTS_FILE="${RESULTS_FILE:-${ROOT_DIR}/logs/Face_Recognition/quant_eval_results.json}"
RESULTS_FORMAT="${RESULTS_FORMAT:-json}"

export HF_HOME="${HF_HOME:-${ROOT_DIR}/models/hf_home}"
export TORCH_HOME="${TORCH_HOME:-${ROOT_DIR}/models/torch_home}"

conda run --no-capture-output -n "${CONDA_ENV}" python "${ROOT_DIR}/quant4risc5/scripts/evaluate_face_recognition.py" \
  --pretrained "${PRETRAINED}" \
  --dataset "${DATASET}" \
  --mode "${MODE}" \
  --batch-size "${BATCH_SIZE}" \
  --workers "${WORKERS}" \
  --device "${DEVICE}" \
  --quant-config "${QUANT_CONFIG}" \
  --calibration-batches "${CALIBRATION_BATCHES}" \
  --results-format "${RESULTS_FORMAT}" \
  --results-file "${RESULTS_FILE}"
