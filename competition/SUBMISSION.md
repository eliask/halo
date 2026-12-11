# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: none
- Team lead: @eliask
- Branch of the public fork that holds the final code: ceam-v12

## What changed and why

We added the deterministic scoped state-reconciliation and calibrated-abstention benchmark (`ceam_v12`), a 120-step Halo LoRA recipe (`ceam_v12_all_layers_matched_s42.yaml`, `r=23, lora_alpha=46` across layers `0..23` `self_attn` with frozen message gates, `11.09M` trainable parameters in `240` BF16 tensors) trained cleanly inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`, and pinned single-command reproduction/evaluation scripts (`reproduce_official.sh`, `eval_ceam_v12.py`, `eval_per_pass_knockout.py`). Task-specific adaptation compiles ~3,000-token evidence reconciliation directly into `reasoning_effort=none` generation (~15 generated tokens) while outperforming `base` on disjoint math/ARC/tool checks (`gsm8k[200:350]`, `ARC-Challenge[:150]`, `inst_tool_confirm_40`) and transferring strongly out of schema (`transfer_confirm_80`, `handover72_balanced`). Fixed-`T=3` per-pass LoRA knockout confirms Pass 2 remains the largest single causal contributor even when adapters span all 24 layers.

## Result

- **Primary Blackwell `repeats=3` manifest metric (`fresh_ood_joint_accuracy`, `eval_ood_fresh_s9002`, `n=120`, `batch_size=4`, greedy `reasoning_effort=none`, `0/240` raw and graded repeat variance across seeds `42/101/202`):** **`0.2417` (`base@128`) -> `0.8417` (`job3_repro_all_layers_1p0@24`, `0` truncations, `1.0000` format valid)**; fresh ID (`eval_id_fresh_s9001`, `n=120`): **`0.3833 -> 0.8750`**.
- **Additional CEAM splits (official container `job3` / `job7b`):** `eval_id = 0.8583` (`fab=0.2083`), `eval_ood_templates = 0.8583` (`fab=0.3333`), unseen `eval_ood_confirm_s9099 = 0.8500` (`base=0.2500`; `fab=0.2917`, `0` malformed, `FA=0.0104`), `strat_id_36 = 0.8611` (`base CoT@2048 = 0.6111`), `strat_ood_36 = 0.8333` (`base CoT@2048 = 0.5278`).
- **Disjoint general capability & cross-schema transfer (`job5` / `job6` / `job3`):**
  - `openai/gsm8k` (`test[200:350]`): `0.7933 / 0.7933` (`19` `<10`-tok, `0` bleed) vs `base 0.6533` first-`####` / `0.7267` last-`####`.
  - `ai2_arc` (`ARC-Challenge[:150]`): `0.9200` (`138/150`) vs `base 0.9133` (`137/150`).
  - `inst_tool_confirm_40`: `1.0000` (`40/40`, `1.00` JSON, `0` bleed) vs `base 0.7750` (`0.55` JSON).
  - `transfer_confirm_80`: `0.7875` joint (`0.9375` ans, `3/60` FA, `0/20` fab) vs `base 0.3250` joint.
  - `handover72_balanced`: `0.7778` joint (`0.9306` ans, `1.0000` fmt, `4/56` FA, `0/16` fab) vs `base 0.7361` joint.
  - `general_screen_36`: `0.9444` (`34/36`) vs `base 0.9722` (`35/36`, `-0.0278` delta).
- **Per-pass knockout (`job7a`, `T=3`, `batch_size=4`, `c9617727...`):** `all_111 = 0.8750 ID / 0.8417 OOD`, `none_000_128 = 0.4583 / 0.3250`; removing Pass 2 drops to `drop_p2_101 = 0.7083 / 0.6417` (`-16.67 / -20.00 pp`) vs `-2.50 / -12.50 pp` (`drop_p1_011`) and `-4.17 / -4.17 pp` (`drop_p3_110`); Pass 2 alone (`only_p2_010`) hits `0.7500 ID / 0.6583 OOD` (`+29.17 / +33.33 pp` above `none_000_128`).

## How to reproduce

```bash
bash ceam_v12/scripts/reproduce_official.sh
```

Or evaluate the published checkpoint directly:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python ceam_v12/scripts/eval_ceam_v12.py \
  --base-model thinkingmachines/Inkling-2-Mini \
  --revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 \
  --adapter-path "${HF_USER:-<HF_USER>}/ceam-v12-inkling-2-mini-lora" \
  --data-dir ./data \
  --output-dir /tmp/ceam_v12_eval_out \
  --batch-size 4 \
  --seed 42 \
  --run-general-screen
```

Needs 1 GPU (measured on 1x RTX 6000 PRO / NVIDIA RTX PRO 6000 Blackwell Server Edition inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`).

## What it builds on

- `thinkingmachines/Inkling-2-Mini` (revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`)
- `whitecircle/halo` (`scripts/training/sft.py`)

## Limits

- Evaluated on a synthetic multi-record state-reconciliation benchmark and two-line output schema (`eval_ood_confirm_s9099` fabrication remains `0.2917 = 7/24`, concentrated on `abstain_near_miss_decoy = 0.5833` abstain vs `abstain_dropped_window = 0.8333`).
- `general_screen_36` (`34/36` vs `base 35/36`) is a small screening check, whereas larger disjoint `gsm8k_confirm_150`, `arc_confirm_150`, and `inst_tool_confirm_40` suites all improve over `base`.

## Acknowledgment

- Rules read and accepted by: @eliask, 2026-12-02
