#!/usr/bin/env bash
set -euo pipefail
if (( $# != 0 )); then
  echo "Frozen qualification accepts configuration through documented environment variables only; custom data is not allowed" >&2
  exit 2
fi

# Run inside the selected official Halo image, after restoring the frozen adapter.
# This evaluates the frozen artifact; it does not retrain or select a checkpoint.
# Default: both fresh splits (240 cases) x base/adapter x three fresh Python processes.
# QUALIFICATION_SPLITS=ood-fresh replaces fresh ID with original OOD for a crosswalk;
# or QUALIFICATION_SPLITS=fresh-ood only if the release deliberately omits fresh-ID claims.
ADAPTER_PATH="${ADAPTER_PATH:-ekns/ceam-v12-inkling-2-mini-lora}"
ADAPTER_REVISION="${ADAPTER_REVISION:-37001ad5e2463332ecb0cfd1c4b4f8acddd99767}"
OUT_ROOT="${OUT_ROOT:-/tmp/ceam_v12_b1_qual_$(date -u +%Y%m%dT%H%M%SZ)_$$}"
DATA_DIR="${DATA_DIR:-/tmp/ceam_v12_data}"
QUALIFICATION_SPLITS="${QUALIFICATION_SPLITS:-fresh}"
PYTHON_BIN="${PYTHON_BIN:-python}"
BASE_MODEL="thinkingmachines/Inkling-2-Mini"
BASE_REVISION="fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
WEIGHTS_SHA256="c96177278c41fec9f97bca236a6551a775b8f176dd7c3320504612f0557f5d0c"
CONFIG_SHA256="63e8ffa1c09897c3a65c0d82cff9a6a5a7aad3146cab1caf5f885056a6942dff"
case "${QUALIFICATION_SPLITS}" in
  fresh-ood|ood-fresh|fresh|all) ;;
  *) echo "Qualification must include fresh OOD" >&2; exit 2 ;;
esac
if [[ -e "${OUT_ROOT}" ]]; then
  echo "OUT_ROOT already exists; preserve old evidence and choose a new directory" >&2
  exit 2
fi
adapter_options=(--adapter-path "${ADAPTER_PATH}"
  --expected-adapter-sha256 "${WEIGHTS_SHA256}"
  --expected-adapter-config-sha256 "${CONFIG_SHA256}")
if [[ ! -d "${ADAPTER_PATH}" ]]; then
  adapter_options+=(--adapter-revision "${ADAPTER_REVISION:?Set the public adapter immutable commit SHA}")
fi
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "${OUT_ROOT}"
"${PYTHON_BIN}" ceam_v12/scripts/eval_ceam_v12.py \
  --base-model "${BASE_MODEL}" --revision "${BASE_REVISION}" "${adapter_options[@]}" \
  --data-dir "${DATA_DIR}" --output-dir "${OUT_ROOT}/cpu_preflight" --check-artifacts-only
for seed in 42 101 202; do
  common=(--base-model "${BASE_MODEL}" --revision "${BASE_REVISION}"
    --data-dir "${DATA_DIR}" --splits "${QUALIFICATION_SPLITS}" --batch-size 1 --seed "${seed}")
  "${PYTHON_BIN}" ceam_v12/scripts/eval_ceam_v12.py "${common[@]}" \
    --nocot-max-new-tokens 128 --output-dir "${OUT_ROOT}/base_s${seed}"
  "${PYTHON_BIN}" ceam_v12/scripts/eval_ceam_v12.py "${common[@]}" "${adapter_options[@]}" \
    --nocot-max-new-tokens 24 --output-dir "${OUT_ROOT}/adapter_s${seed}"
done
"${PYTHON_BIN}" - "${OUT_ROOT}" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
result = {}
for model in ("base", "adapter"):
    summaries = [json.loads((root / f"{model}_s{seed}" / "eval_summary.json").read_text())
                 for seed in (42, 101, 202)]
    for summary in summaries:
        assert summary["protocol"] == "ceam_v12_zero_pad_b1_v1"
        assert not summary.get("custom_data", False)
        assert not summary["diagnostic_subset"]
        assert summary["metrics"]["eval_ood_fresh_s9002"]["n_cases"] == 120
        if model == "adapter":
            assert summary["adapter"]["expected_hashes_verified"]
    hashes = [summary["decoded_output_sha256"] for summary in summaries]
    result[model] = {
        "evaluation_seeds": [42, 101, 202],
        "repeat_outputs_identical": len(set(hashes)) == 1,
        "decoded_output_sha256": hashes,
        "fresh_ood_joint_accuracy": [s["fresh_ood_joint_accuracy"] for s in summaries],
    }
(root / "qualification_summary.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
if not all(row["repeat_outputs_identical"] for row in result.values()):
    raise SystemExit("Repeated greedy outputs differ: investigate before setting final_review=true")
PY
