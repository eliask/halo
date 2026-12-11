#!/usr/bin/env bash
set -euo pipefail

# Official-image end-to-end single-command reproduction for Halo Track A (ceam_v12, all_layers_matched s42).
# Runs inside a Halo container from the repository root containing `ceam_v12/` and `scripts/training/sft.py`:
#   1. Deterministically generates data into ./data (plus --selftest)
#   2. Trains all_layers_matched seed 42 for 120 steps into ./outputs/ckpt_all_layers_matched_s42_st120
#   3. Reloads base model + freshly trained checkpoint-120 adapter in a fresh Python process and evaluates
#   4. Writes provenance manifest (image digest, GPU name, elapsed wall-seconds, SHA-256 digests)

DATA_DIR="${DATA_DIR:-./data}"
OUT_DIR="${OUT_DIR:-/tmp/ceam_v12_eval_out}"
CKPT_DIR="${CKPT_DIR:-./outputs/ckpt_all_layers_matched_s42_st120/checkpoint-120}"
CONFIG_PATH="${CONFIG_PATH:-ceam_v12/configs/ceam_v12_all_layers_matched_s42.yaml}"
BASE_MODEL="${BASE_MODEL:-thinkingmachines/Inkling-2-Mini}"
REVISION="${REVISION:-fcd43a4241eb71e9f56f5f4d4bb125438cc613d9}"
SEED="${SEED:-42}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-4}"
PYTHON_BIN="${PYTHON_BIN:-python}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

mkdir -p "${DATA_DIR}" "${OUT_DIR}"

t_start="$(date -u +%s)"
echo "[reproduce] 1/3 generating deterministic splits + selftest in ${DATA_DIR}"
"${PYTHON_BIN}" ceam_v12/scripts/generate_ceam_v12.py \
  --out-dir "${DATA_DIR}" \
  --save-hf-dataset "${DATA_DIR}/hf_dataset" \
  --selftest

t_train_start="$(date -u +%s)"
echo "[reproduce] 2/3 training ${CONFIG_PATH}"
"${PYTHON_BIN}" scripts/training/sft.py "${CONFIG_PATH}"
t_train_end="$(date -u +%s)"

echo "[reproduce] 3/3 fresh-process reload + evaluation of ${CKPT_DIR}"
"${PYTHON_BIN}" ceam_v12/scripts/eval_ceam_v12.py \
  --base-model "${BASE_MODEL}" \
  --revision "${REVISION}" \
  --adapter-path "${CKPT_DIR}" \
  --data-dir "${DATA_DIR}" \
  --output-dir "${OUT_DIR}" \
  --batch-size "${EVAL_BATCH_SIZE}" \
  --seed "${SEED}" \
  --run-general-screen
t_end="$(date -u +%s)"

"${PYTHON_BIN}" - "${DATA_DIR}" "${CKPT_DIR}" "${OUT_DIR}" "${t_start}" "${t_train_start}" "${t_train_end}" "${t_end}" "${EVAL_BATCH_SIZE}" "${SEED}" "${BASE_MODEL}" "${REVISION}" "${CONFIG_PATH}" <<'PY'
import hashlib, json, os, subprocess, sys
from pathlib import Path

data_dir, ckpt_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
t0, t_tr0, t_tr1, t1 = (int(x) for x in sys.argv[4:8])
eval_bs, seed_val, base_model, revision, config_path = int(sys.argv[8]), int(sys.argv[9]), sys.argv[10], sys.argv[11], sys.argv[12]

def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()

gpu = "unknown"
try:
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True).strip()
except Exception:
    pass

hashes = {}
for p in sorted(data_dir.glob("*.jsonl")):
    hashes[f"data/{p.name}"] = sha256(p)
for p in sorted(ckpt_dir.glob("adapter_*")):
    if p.is_file():
        hashes[f"adapter/{p.name}"] = sha256(p)
for name in ("eval_summary.json", "predictions.jsonl", "general_screen_predictions.jsonl"):
    p = out_dir / name
    if p.is_file():
        hashes[f"eval/{name}"] = sha256(p)

manifest = {
    "image_digest": os.environ.get("HALO_IMAGE_DIGEST", "unset"),
    "gpu": gpu,
    "base_model": base_model,
    "revision": revision,
    "config_path": config_path,
    "seed": seed_val,
    "eval_batch_size": eval_bs,
    "train_wall_seconds": t_tr1 - t_tr0,
    "eval_wall_seconds": t1 - t_tr1,
    "total_wall_seconds": t1 - t0,
    "sha256": hashes,
}
(out_dir / "reproduction_provenance.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print(json.dumps(manifest, indent=2))
PY
