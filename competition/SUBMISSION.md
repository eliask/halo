# Submission

- **Track:** `ft-inkling` (`thinkingmachines/Inkling-2-Mini`) · **Best-use tracks:** none
- **Team lead:** @eliask · **Public branch:** `ceam-v12`
- **Public Hub assets:** [Adapter](https://huggingface.co/ekns/ceam-v12-inkling-2-mini-lora) · [Dataset](https://huggingface.co/datasets/ekns/ceam-v12-benchmark) · [Writeup Space](https://huggingface.co/spaces/ekns/ceam-v12-demo)

## Why this matters and what changed

Base `thinkingmachines/Inkling-2-Mini` struggles to resolve conflicting, superseded, bitemporal, and 2-hop aliased operational records directly (`0.2833` canonical strict accuracy with `reasoning_effort=none`; `0.5278–0.6111` even with `920.0/1,124.9` tokens of CoT on `B=4` samples). We fine-tuned all self-attention projections (`Q/K/V/relative_position_bias/O` linear modules across layers `0-23`, `11,092,992` params across `240` BF16 tensors, `120` Halo SFT steps at `lr=2e-4`, `grad_accum=8`) for direct answering (`reasoning_effort=none`) so Inkling returns a supported answer + governing record IDs (or `ANSWER: U` / `EVIDENCE: NONE`) in ~15 tokens. Because left padding shifted `B=4/8/16` scores, primary evaluation runs unpadded single-sequence `batch_size=1`.

## Primary results (`batch_size=1`, greedy, base vs adapter)

- **Fresh unfamiliar templates** (`eval_ood_fresh_s9002`, `3` eval seeds, excluded from training, used for selection): **`0.2833 -> 0.8000`** canonical strict (`0.3500 -> 0.8000` whitespace-tolerant boundary audit; `6/24` = `0.2500` unsupported answers vs `9/24` + `11` malformed base).
- **Fresh familiar templates** (`eval_id_fresh_s9001`, `3` eval seeds, excluded from training, used for selection): **`0.3917 -> 0.8417`** canonical (`0.4167 -> 0.8417` whitespace-tolerant; `4/24` = `0.1667` unsupported vs `13/24` = `0.5417` base).
- **Original unfamiliar templates** (`eval_ood_templates`, `seed 42`): **`0.2083 -> 0.8083`** canonical (`0.2750 -> 0.8083` whitespace-tolerant; `9/24` = `0.3750` unsupported).
- **36-item general screen (`batch_size=1`, `seed 42`):** **`0.9444 == 0.9444`** (`34/36` vs `34/36`; `+1` arithmetic, `-1` instruction).

Additional batched evaluations (`B=4/8/16`) on the [Writeup Space](https://huggingface.co/spaces/ekns/ceam-v12-demo): beats base CoT on 36-case samples (`0.8611` vs `0.6111` familiar, `0.8333` vs `0.5278` unfamiliar in ~15 vs `920.0`/`1,124.9` tok), Pass-2 LoRA knockout (`0.8417 -> 0.6417`), unseen-schema transfer (`0.3250 -> 0.7875`, `0.7361 -> 0.7778`), GSM8K (`0.7267 -> 0.7933`), ARC-Challenge (`0.9133 -> 0.9200`), and JSON formatting (`0.7750 -> 1.0000`).

## Reproduce, Builds On & Limits

- **Reproduce eval:** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python ceam_v12/scripts/eval_ceam_v12.py --base-model thinkingmachines/Inkling-2-Mini --revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 --adapter-path ekns/ceam-v12-inkling-2-mini-lora --adapter-revision 37001ad5e2463332ecb0cfd1c4b4f8acddd99767 --expected-adapter-sha256 c96177278c41fec9f97bca236a6551a775b8f176dd7c3320504612f0557f5d0c --expected-adapter-config-sha256 63e8ffa1c09897c3a65c0d82cff9a6a5a7aad3146cab1caf5f885056a6942dff --data-dir /tmp/ceam_v12_data --output-dir /tmp/ceam_v12_eval_out --splits fresh --batch-size 1 --seed 42 --nocot-max-new-tokens 24` (`bash ceam_v12/scripts/reproduce_official.sh` to retrain; 1× `RTX 6000 PRO`, `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`).
- **Builds on:** `thinkingmachines/Inkling-2-Mini` (`fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`), `whitecircle/halo`.
- **Limits & Acknowledgment:** Single synthetic schema (`TRAIN_PACK`/`OOD_PACK`), fresh panels used in selection; `6/24` (`0.2500`) unsupported unanswerable `B=1` errors remain (`7/24 = 0.2917` padded `B=4` confirm). Rules read and accepted by @eliask, 2026-12-02.
