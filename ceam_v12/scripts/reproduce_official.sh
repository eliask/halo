#!/usr/bin/env bash
set -euo pipefail

# Official-image end-to-end single-command reproduction for Halo Track A (ceam_v12, s42).
# Runs inside a Halo container from the repository root containing `ceam_v12/` and `scripts/training/sft.py`:
#   1. Deterministically generates data into ./data (plus --selftest)
#   2. Trains using the archived job3 all_layers_matched configuration supplied explicitly
#   3. Reloads base model + freshly trained checkpoint-120 adapter in a fresh Python process and evaluates
#   4. Writes provenance manifest (image digest, GPU name, elapsed wall-seconds, SHA-256 digests)

DATA_DIR="${DATA_DIR:-./data}"
OUT_DIR="${OUT_DIR:-/tmp/ceam_v12_eval_out}"
# Archived job3 all_layers_matched configuration (r=23, lora_alpha=46, layers 0..23 self_attn, 120 steps).
CONFIG_PATH="${CONFIG_PATH:-ceam_v12/configs/ceam_v12_all_layers_matched_s42.yaml}"
EXPECTED_TRAINING_CONFIG_SHA256="${EXPECTED_TRAINING_CONFIG_SHA256:-8a2387ddeb62d9a60f755e794620e87855a4cc2234c914e4e0af3b029d25de56}"
CKPT_DIR="${CKPT_DIR:-./outputs/ckpt_all_layers_matched_s42_st120/checkpoint-120}"
FROZEN_ADAPTER_CONFIG="${FROZEN_ADAPTER_CONFIG:-ceam_v12/logs/job3_adapter_config.json}"
BASE_MODEL="${BASE_MODEL:-thinkingmachines/Inkling-2-Mini}"
REVISION="${REVISION:-fcd43a4241eb71e9f56f5f4d4bb125438cc613d9}"
SEED="${SEED:-42}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
PYTHON_BIN="${PYTHON_BIN:-python}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Check all apparent shell overrides against the config: the trainer reads the
# YAML, whereas the evaluator reads shell values. Refuse mismatches before GPU work.
"${PYTHON_BIN}" - "${CONFIG_PATH}" "${EXPECTED_TRAINING_CONFIG_SHA256}" "${FROZEN_ADAPTER_CONFIG}" "${DATA_DIR}" "${CKPT_DIR}" "${BASE_MODEL}" "${REVISION}" "${SEED}" "${EVAL_BATCH_SIZE}" <<'PY'
import hashlib, json, sys
from pathlib import Path
from ruamel.yaml import YAML

config_path, expected_sha, adapter_config_path, data_dir, ckpt_dir, model, revision, seed, batch = sys.argv[1:]
path = Path(config_path)
if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
    raise SystemExit("Training configuration SHA256 differs from the archived job3 recipe")
config = YAML(typ="safe").load(path.read_text())
adapter_path = Path(adapter_config_path)
expected_adapter_config = "63e8ffa1c09897c3a65c0d82cff9a6a5a7aad3146cab1caf5f885056a6942dff"
if hashlib.sha256(adapter_path.read_bytes()).hexdigest() != expected_adapter_config:
    raise SystemExit("FROZEN_ADAPTER_CONFIG does not identify the frozen job3 candidate")
adapter = json.loads(adapter_path.read_text())
expected = {
    "model_name_or_path": model, "model_revision": revision, "seed": int(seed),
    "use_peft": True, "lora_r": adapter["r"], "lora_alpha": adapter["lora_alpha"],
    "lora_dropout": adapter["lora_dropout"], "lora_target_modules": adapter["target_modules"],
    "max_steps": 120,
}
errors = [f"{key}: config={config.get(key)!r}, expected={value!r}"
          for key, value in expected.items() if config.get(key) != value]
dataset = config.get("dataset")
if isinstance(dataset, list) and len(dataset) == 1:
    dataset = dataset[0]
if not isinstance(dataset, str) or Path(dataset).resolve() != (Path(data_dir) / "hf_dataset").resolve():
    errors.append("DATA_DIR/hf_dataset differs from the YAML dataset")
if "output_dir" not in config or (Path(config["output_dir"]) / "checkpoint-120").resolve() != Path(ckpt_dir).resolve():
    errors.append("CKPT_DIR differs from the YAML output_dir/checkpoint-120")
elif Path(config["output_dir"]).exists() and any(Path(config["output_dir"]).iterdir()):
    errors.append("Training output_dir is not empty; run in a clean checkout and preserve the frozen checkpoint")
if int(batch) != 1:
    errors.append("The selected submission protocol requires EVAL_BATCH_SIZE=1")
if errors:
    raise SystemExit("Reproduction inputs disagree:\n" + "\n".join(errors))
print("Archived training config, adapter architecture and shell overrides agree")
PY

mkdir -p "${DATA_DIR}" "${OUT_DIR}"

t_start="$(date -u +%s)"
echo "[reproduce] 1/3 generating deterministic splits + selftest in ${DATA_DIR}"
"${PYTHON_BIN}" ceam_v12/scripts/eval_ceam_v12.py \
  --data-dir "${DATA_DIR}" --output-dir "${OUT_DIR}" --check-data-only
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
  --nocot-max-new-tokens 24 \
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
hashes["training_config"] = sha256(Path(config_path))
for name in ("generate_ceam_v12.py", "eval_ceam_v12.py", "reproduce_official.sh"):
    hashes[f"source/{name}"] = sha256(Path("ceam_v12/scripts") / name)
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
    "purpose": "training recipe reproduction; a retrained adapter is not presumed byte-identical to frozen job3",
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
