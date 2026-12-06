#!/usr/bin/env python3
"""Fixed-T=3 Per-Pass LoRA Knockout Evaluation for `thinkingmachines/Inkling-2-Mini`.

Keeps recurrent depth strictly fixed (`loop_num_passes = 3`) and tests the full
2^3 = 8 per-pass LoRA knockout design across the 3 shared passes of layers 6..17
(`all_111`, `none_000_24`, `none_000_128`, 2/3 drop-one `{011, 101, 110}`, and
1/3 single-pass `{100, 010, 001}`) on `eval_id_fresh_s9001` (n=120) and
`eval_ood_fresh_s9002` (n=120) with the CEAM v12 PEFT adapter attached.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator, Sequence


ARMS: tuple[tuple[str, tuple[int, ...], int], ...] = (
    ("all_111", (0, 1, 2), 24),
    ("none_000_24", (), 24),
    ("none_000_128", (), 128),
    ("drop_p1_011", (1, 2), 24),
    ("drop_p2_101", (0, 2), 24),
    ("drop_p3_110", (0, 1), 24),
    ("only_p1_100", (0,), 24),
    ("only_p2_010", (1,), 24),
    ("only_p3_001", (2,), 24),
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _find_loop_language_model(model: Any) -> Any:
    """Locate the module owning `.layers` and recurrent-loop config fields."""
    candidates: list[Any] = [model]
    for root in (
        model,
        getattr(model, "base_model", None),
        getattr(getattr(model, "base_model", None), "model", None),
        getattr(model, "model", None),
    ):
        if root is None:
            continue
        candidates.append(root)
        candidates.append(getattr(root, "model", None))
        candidates.append(getattr(root, "language_model", None))
        candidates.append(getattr(getattr(root, "model", None), "language_model", None))

    seen: set[int] = set()
    for cand in candidates:
        if cand is None or id(cand) in seen:
            continue
        seen.add(id(cand))
        cfg = getattr(cand, "config", None)
        if (
            hasattr(cand, "layers")
            and cfg is not None
            and hasattr(cfg, "loop_layer_index_start")
            and hasattr(cfg, "loop_layer_index_end")
            and hasattr(cfg, "loop_num_passes")
        ):
            return cand
    raise RuntimeError("Could not locate recurrent loop language_model with .layers and loop config")


class PerPassLoRAController:
    """Hooks loop start/end layers to toggle PEFT adapters per recurrent pass."""

    def __init__(self, peft_model: Any) -> None:
        self.peft_model = peft_model
        self.lm = _find_loop_language_model(peft_model)
        cfg = self.lm.config
        self.loop_start = int(cfg.loop_layer_index_start)
        self.loop_end = int(cfg.loop_layer_index_end)
        self.num_passes = int(cfg.loop_num_passes)
        self.num_hidden_layers = int(cfg.num_hidden_layers)
        if self.num_passes != 3:
            raise RuntimeError(f"Expected fixed loop_num_passes=3, got {self.num_passes}")

        num_loop_layers = self.loop_end - self.loop_start
        # Mirrors transformers Inkling2LoopModel.forward cache_offset computation:
        # pass 0 has no cache_offset (or 0); pass p>=1 has num_hidden_layers + (p-1)*num_loop_layers - loop_start.
        self.offset_to_pass: dict[int | None, int] = {None: 0, 0: 0}
        for p in range(1, self.num_passes):
            off = self.num_hidden_layers + (p - 1) * num_loop_layers - self.loop_start
            self.offset_to_pass[off] = p

        self.active_passes: set[int] = set(range(self.num_passes))
        self.pass_call_counts: dict[int, int] = {p: 0 for p in range(self.num_passes)}

    def reset_counts(self) -> None:
        self.pass_call_counts = {p: 0 for p in range(self.num_passes)}

    @contextlib.contextmanager
    def activate(self, active_passes: Sequence[int]) -> Iterator["PerPassLoRAController"]:
        self.active_passes = {int(p) for p in active_passes}
        self.reset_counts()

        def _pre_hook(_mod: Any, _args: Any, kwargs: dict[str, Any]) -> None:
            raw_off = kwargs.get("cache_offset")
            off = None if raw_off is None else int(raw_off)
            if off not in self.offset_to_pass:
                raise RuntimeError(
                    f"Unexpected cache_offset={raw_off!r}; expected one of {sorted(k for k in self.offset_to_pass if k is not None)}"
                )
            pass_idx = self.offset_to_pass[off]
            self.pass_call_counts[pass_idx] += 1
            if pass_idx in self.active_passes:
                self.peft_model.enable_adapter_layers()
            else:
                self.peft_model.disable_adapter_layers()

        def _post_hook(_mod: Any, _args: Any, _output: Any) -> None:
            self.peft_model.enable_adapter_layers()

        h_pre = self.lm.layers[self.loop_start].register_forward_pre_hook(_pre_hook, with_kwargs=True)
        h_post = self.lm.layers[self.loop_end - 1].register_forward_hook(_post_hook)
        try:
            yield self
        finally:
            h_pre.remove()
            h_post.remove()
            self.peft_model.enable_adapter_layers()


def _per_family_breakdown(pred_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pred_rows:
        by_fam[row["family"]].append(row)
    out: dict[str, Any] = {}
    for fam, items in sorted(by_fam.items()):
        n = len(items)
        out[fam] = {
            "n": n,
            "answer_acc": round(sum(1 for it in items if it["answer_ok"]) / max(1, n), 4),
            "joint_acc": round(sum(1 for it in items if it["joint_ok"]) / max(1, n), 4),
            "abstain_rate": round(sum(1 for it in items if it["abstained"]) / max(1, n), 4),
            "format_valid_rate": round(sum(1 for it in items if it["format_valid"]) / max(1, n), 4),
            "mean_evidence_f1": round(sum(float(it["evidence_f1"]) for it in items) / max(1, n), 4),
        }
    return out


def _flush(
    output_dir: Path,
    payload: dict[str, Any],
    all_preds: Sequence[dict[str, Any]],
) -> None:
    (output_dir / "per_pass_knockout_summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    with (output_dir / "per_pass_knockout_predictions.jsonl").open("w", encoding="utf-8") as fh:
        for row in all_preds:
            fh.write(json.dumps(row) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    default_scripts_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Fixed-T=3 per-pass LoRA knockout on Inkling-2-Mini.")
    parser.add_argument("--base-model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--revision", default="fcd43a4241eb71e9f56f5f4d4bb125438cc613d9")
    parser.add_argument("--adapter-path", required=True, help="Local directory or HF repo ID for PEFT adapter.")
    parser.add_argument("--data-dir", type=Path, default=Path("/tmp/ceam_v12_data"))
    parser.add_argument("--scripts-dir", type=Path, default=default_scripts_dir)
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/ceam_v12_knockout_out"))
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args(argv)

    sys.path.insert(0, str(args.scripts_dir.resolve()))
    import generate_ceam_v12 as ceam_v12  # noqa: E402
    import eval_ceam_v12 as eval_ceam  # noqa: E402
    import torch  # noqa: E402
    import transformers as hf  # noqa: E402
    from peft import PeftModel  # noqa: E402

    args.data_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not (args.data_dir / "eval_id.jsonl").is_file() or not (args.data_dir / "train_sft.jsonl").is_file():
        splits_gen = ceam_v12.build_dataset()
        ceam_v12.run_selftest(splits_gen, run_adv=False)
        for name, rows in splits_gen.items():
            ceam_v12.write_jsonl(args.data_dir / f"{name}.jsonl", rows)

    fresh_id, fresh_ood, split_digests = eval_ceam._build_fresh_splits(args.data_dir)
    splits = (("eval_id_fresh_s9001", fresh_id), ("eval_ood_fresh_s9002", fresh_ood))

    tok = hf.AutoTokenizer.from_pretrained(
        args.base_model, revision=args.revision, local_files_only=args.local_files_only
    )
    vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else {}
    if "<|endoftext|>" in vocab:
        tok.pad_token = "<|endoftext|>"
    elif tok.pad_token_id is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token

    model_cls = getattr(hf, "Inkling2LoopForConditionalGeneration", None) or hf.AutoModelForImageTextToText
    base_model = model_cls.from_pretrained(
        args.base_model,
        revision=args.revision,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map="auto",
        local_files_only=args.local_files_only,
    )
    adapter_ref = str(args.adapter_path).strip()
    if adapter_ref.startswith("https://huggingface.co/"):
        adapter_ref = adapter_ref[len("https://huggingface.co/") :].strip("/")
    model = PeftModel.from_pretrained(base_model, adapter_ref, local_files_only=args.local_files_only)
    model.eval()
    device = next(model.parameters()).device

    controller = PerPassLoRAController(model)
    adapter_local = Path(adapter_ref)
    adapter_file = adapter_local / "adapter_model.safetensors"
    summary: dict[str, Any] = {
        "experiment": "inkling_per_pass_lora_knockout_T3",
        "base_model": args.base_model,
        "revision": args.revision,
        "adapter_path": adapter_ref,
        "adapter_sha256": _sha256_file(adapter_file) if adapter_file.is_file() else None,
        "batch_size": int(args.batch_size),
        "seed": int(args.seed),
        "fixed_loop_num_passes": controller.num_passes,
        "loop_layer_range": [controller.loop_start, controller.loop_end],
        "offset_to_pass": {str(k): v for k, v in controller.offset_to_pass.items()},
        "split_digests": split_digests,
        "arms": {},
    }

    t0 = time.monotonic()
    all_preds: list[dict[str, Any]] = []
    for arm_name, active_passes, max_tok in ARMS:
        torch.manual_seed(int(args.seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(args.seed))

        arm_res: dict[str, Any] = {
            "active_passes": list(active_passes),
            "lora_mask_str": "".join("1" if p in active_passes else "0" for p in range(3)),
            "max_new_tokens": int(max_tok),
            "splits": {},
        }
        with controller.activate(active_passes):
            for sp_name, sp_rows in splits:
                counts_before = dict(controller.pass_call_counts)
                met, preds = eval_ceam._evaluate_split(
                    model=model,
                    tokenizer=tok,
                    model_label=arm_name,
                    split_name=sp_name,
                    rows=sp_rows,
                    effort="none",
                    max_new_tokens=int(max_tok),
                    batch_size=int(args.batch_size),
                    device=device,
                )
                counts_after = {
                    p: controller.pass_call_counts[p] - counts_before[p]
                    for p in range(controller.num_passes)
                }
                if len(set(counts_after.values())) != 1 or counts_after[0] == 0:
                    raise RuntimeError(
                        f"Pass call count mismatch on {arm_name}:{sp_name}: {counts_after}"
                    )
                for pr in preds:
                    pr["arm"] = arm_name
                    pr["active_passes"] = list(active_passes)
                met["pass_call_counts"] = {str(p): v for p, v in counts_after.items()}
                met["per_family"] = _per_family_breakdown(preds)
                arm_res["splits"][sp_name] = met
                all_preds.extend(preds)

        id_j = (
            arm_res["splits"]["eval_id_fresh_s9001"]["strict"]["joint_acc"]
            if "strict" in arm_res["splits"]["eval_id_fresh_s9001"]
            else arm_res["splits"]["eval_id_fresh_s9001"]["joint_acc"]
        )
        ood_j = (
            arm_res["splits"]["eval_ood_fresh_s9002"]["strict"]["joint_acc"]
            if "strict" in arm_res["splits"]["eval_ood_fresh_s9002"]
            else arm_res["splits"]["eval_ood_fresh_s9002"]["joint_acc"]
        )
        print(
            f"[knockout] {arm_name:14s} mask={arm_res['lora_mask_str']} tok={max_tok:3d} "
            f"ID_joint={id_j:.4f} OOD_joint={ood_j:.4f} "
            f"pass_calls={arm_res['splits']['eval_ood_fresh_s9002']['pass_call_counts']}",
            flush=True,
        )
        summary["arms"][arm_name] = arm_res
        summary["elapsed_seconds"] = round(time.monotonic() - t0, 2)
        _flush(args.output_dir, summary, all_preds)

    summary["parity_anchors"] = {
        "all_111_id_joint": summary["arms"]["all_111"]["splits"]["eval_id_fresh_s9001"]["joint_acc"],
        "all_111_ood_joint": summary["arms"]["all_111"]["splits"]["eval_ood_fresh_s9002"]["joint_acc"],
        "none_000_128_id_joint": summary["arms"]["none_000_128"]["splits"]["eval_id_fresh_s9001"]["joint_acc"],
        "none_000_128_ood_joint": summary["arms"]["none_000_128"]["splits"]["eval_ood_fresh_s9002"]["joint_acc"],
    }
    _flush(args.output_dir, summary, all_preds)
    print(json.dumps({"parity_anchors": summary["parity_anchors"]}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
