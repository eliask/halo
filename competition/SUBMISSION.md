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

We added a deterministic scoped state-reconciliation and calibrated-abstention benchmark (`ceam_v12`), a 120-step Halo LoRA recipe targeting `Inkling-2-Mini`'s recurrent middle self-attention layers (`6-17`) with frozen message gates (`rank 46`, `alpha 92`, `11.09M` trainable parameters), and a pinned evaluation suite (`eval_ceam_v12.py`). Task-specific adaptation compiles multi-record evidence reconciliation directly into `reasoning_effort=none` generation, replacing long `effort=low` CoT trajectories (`919.97` / `1124.92` generated tokens) with short cited answers (`14.89` / `14.14` generated tokens, `~62-80x` fewer generated tokens) while cutting unanswerable fabrication on fresh splits. Under matched-budget placement ablations, adapting the recurrent core strongly outperforms non-recurrent layers (`non_loop_matched`) and performs competitively with distributing LoRA across all layers (`all_layers_matched`).

## Result

- **Primary judge-CLI `repeats=3` manifest metric (`fresh_ood_joint_accuracy`, `eval_ood_fresh_s9002`, `n=120`, Blackwell `batch_size=4`, greedy `reasoning_effort=none`, `0/240` repeat variance across seeds `42/101/202`):** **`0.2500` (`base@128`) -> `0.7917` (shipped `loop_frozen_gates_s42` attached PEFT@24)**; fresh ID (`eval_id_fresh_s9001`, `n=120`): **`0.3417 -> 0.8333`** (`merge_and_unload()` `bs=4`: `0.8167 ID / 0.8000 OOD`; original `bs=1` single-run qualification: `0.3917 -> 0.8417` ID and `0.2750 -> 0.8000` OOD).
- Secondary 3-seed replication (`loop_frozen_gates` pooled across separately trained checkpoints `42, 101, 202`, `n=360` per split): fresh OOD joint_acc **`0.8194`** (overall_acc `0.8250`, fabrication_rate `0.2778`); fresh ID joint_acc **`0.8639`** (overall_acc `0.8806`, fabrication_rate `0.1806`).
- Original splits (`base@128` vs `lfg` 3-seed mean): `eval_id` joint_acc `0.4250 -> 0.8722`; `eval_ood_templates` joint_acc `0.2500 -> 0.7944`.
- Placement ablation (`eval_ood_templates` 3-seed joint_acc): `non_loop_matched = 0.4833`, `loop_plus_gates = 0.7667`, `all_layers_matched = 0.7833`, `loop_frozen_gates = 0.7944`.
- Stratified CoT comparison (`strat_id_36` / `strat_ood_36`): base `effort=low` (@2048 tokens) joint_acc `0.6111 / 0.5278` vs `loop_frozen_gates_s42` `effort=none` (@24 tokens) `0.8611 / 0.7778`.
- General 36-item screen (`general_screen_36`): base `0.9722` (`35/36`) vs `loop_frozen_gates` 3-seed mean `0.9444` (`34/36`, `-0.0278` delta).
- Negative/regression probes: paired `openai/gsm8k` (`test[:100]`): `base 0.67` (first-`####`) vs `s42` `0.60` (attached PEFT; `0.62` merged, early-EOS brevity shift, `0/100` CEAM bleed); out-of-schema `handover72_balanced`: `base_direct_128 0.7778` vs `s42 0.4028` (over-abstention on answerables).

## How to reproduce

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python ceam_v12/scripts/eval_ceam_v12.py --base-model thinkingmachines/Inkling-2-Mini --revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 --adapter-path "${HF_USER:-<HF_USER>}/ceam-v12-inkling-2-mini-loop-lora" --data-dir ./data --output-dir /tmp/ceam_v12_eval_out --batch-size 4 --seed 42 --run-general-screen
```

Needs 1 GPU (measured on 1x RTX 6000 PRO / NVIDIA RTX PRO 6000 Server Edition, up to 30 minutes end-to-end including setup).

## What it builds on

- `thinkingmachines/Inkling-2-Mini` (revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`)
- `whitecircle/halo` (`scripts/training/sft.py`)

## Limits

- Evaluated on a synthetic multi-record state-reconciliation benchmark rather than general open-domain corpora.
- All-layer parameter-matched LoRA (`all_layers_matched`) stays competitive on fresh splits and achieves higher template-OOD abstention (`0.7361` vs `0.6806`).
- Selected `loop_frozen_gates_s42` matches base CoT ID fabrication (`0.3333`) on `strat_id_36`.
- `general_screen_36` is a compact 36-item regression check, not a full multi-task capability suite, and a full clean official Halo container training rerun remains recommended before final cutoff.

## Acknowledgment

- Rules read and accepted by: @eliask, 2026-12-02
