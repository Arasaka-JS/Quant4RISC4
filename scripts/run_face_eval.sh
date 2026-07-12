#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

PRETRAINED="${1:-vggface2}"
MODE="${2:-100}"
DATASET="${3:-datasets/lfw}"
BATCH_SIZE="${BATCH_SIZE:-64}"
WORKERS="${WORKERS:-4}"
CONDA_ENV="${CONDA_ENV:-skw_starvla}"

export HF_HOME="${HF_HOME:-${ROOT_DIR}/models/hf_home}"
export TORCH_HOME="${TORCH_HOME:-${ROOT_DIR}/models/torch_home}"

conda run --no-capture-output -n "${CONDA_ENV}" python "quant4risc5/scripts/evaluate_face_recognition.py" \
  --pretrained "${PRETRAINED}" \
  --dataset "${DATASET}" \
  --mode "${MODE}" \
  --batch-size "${BATCH_SIZE}" \
  --workers "${WORKERS}" \
  --amp
