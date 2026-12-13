#!/usr/bin/env bash
set -euo pipefail

MODEL="adapter"
SEED="42"
SPLITS="fresh"
DATA_DIR="${DATA_DIR:-/tmp/ceam_v12_data}"
OUTPUT_DIR=""
PYTHON_BIN="${PYTHON_BIN:-python}"
ADAPTER_PATH="${ADAPTER_PATH:-ekns/ceam-v12-inkling-2-mini-lora}"
ADAPTER_REVISION="${ADAPTER_REVISION:-37001ad5e2463332ecb0cfd1c4b4f8acddd99767}"
BASE_MODEL="thinkingmachines/Inkling-2-Mini"
BASE_REVISION="fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
WEIGHTS_SHA256="c96177278c41fec9f97bca236a6551a775b8f176dd7c3320504612f0557f5d0c"
CONFIG_SHA256="63e8ffa1c09897c3a65c0d82cff9a6a5a7aad3146cab1caf5f885056a6942dff"
EXTRA_ARGS=()

while (( $# > 0 )); do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --splits) SPLITS="$2"; shift 2 ;;
    --data-dir) DATA_DIR="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --python-bin) PYTHON_BIN="$2"; shift 2 ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

case "${MODEL}" in
  base|adapter) ;;
  *) echo "Unknown --model value: ${MODEL} (expected base or adapter)" >&2; exit 2 ;;
esac

if [[ -z "${OUTPUT_DIR}" ]]; then
  OUTPUT_DIR="/tmp/ceam_v12_eval_${MODEL}_s${SEED}_$(date -u +%Y%m%dT%H%M%SZ)_$$"
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

cmd=(
  "${PYTHON_BIN}" ceam_v12/scripts/eval_ceam_v12.py
  --base-model "${BASE_MODEL}"
  --revision "${BASE_REVISION}"
  --data-dir "${DATA_DIR}"
  --output-dir "${OUTPUT_DIR}"
  --splits "${SPLITS}"
  --batch-size 1
  --seed "${SEED}"
)

if [[ "${MODEL}" == "base" ]]; then
  cmd+=(--nocot-max-new-tokens 128)
else
  cmd+=(
    --adapter-path "${ADAPTER_PATH}"
    --expected-adapter-sha256 "${WEIGHTS_SHA256}"
    --expected-adapter-config-sha256 "${CONFIG_SHA256}"
    --nocot-max-new-tokens 24
  )
  if [[ ! -d "${ADAPTER_PATH}" ]]; then
    cmd+=(--adapter-revision "${ADAPTER_REVISION}")
  fi
fi

if (( ${#EXTRA_ARGS[@]} > 0 )); then
  cmd+=("${EXTRA_ARGS[@]}")
fi

exec "${cmd[@]}"
