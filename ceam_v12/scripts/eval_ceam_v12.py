#!/usr/bin/env python3
"""Reproducible single-command evaluator for CEAM v12 on thinkingmachines/Inkling-2-Mini.

Supports evaluating either the base model or a PEFT LoRA adapter on:
  - eval_id, eval_ood_templates (generated deterministically via generate_ceam_v12.py if missing)
  - eval_id_fresh_s9001, eval_ood_fresh_s9002 (disjoint fresh splits generated via seed=9001/9002)
  - optional 36-item general non-forgetting screen (--run-general-screen)
  - optional stratified 36-item CoT effort="low" comparison (--run-cot-2048)

Uses lazy torch/transformers/peft imports so CLI/CPU dry-checks work without CUDA.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_ceam_v12 as ceam_v12  # noqa: E402

DEFAULT_PINNED_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"


def _extract_after_final(raw_text: str) -> str:
    txt = ceam_v12.extract_final_channel_text(raw_text)
    for tok in ("<|end_message|>", "<|content_model_end_sampling|>", "<|endoftext|>", "<|im_end|>"):
        txt = txt.replace(tok, "")
    return txt.strip()


def _format_chat(tokenizer: Any, user_prompt: str, effort: str) -> str:
    if effort == "none":
        marker = "__CEAM_NONE__"
        try:
            framed = tokenizer.apply_chat_template(
                [{"role": "user", "content": user_prompt}, {"role": "assistant", "content": marker}],
                tokenize=False,
                reasoning_effort="none",
            )
            return framed.split(marker, 1)[0]
        except TypeError:
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": user_prompt}], tokenize=False, add_generation_prompt=True
            )
    try:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_prompt}],
            tokenize=False,
            reasoning_effort=effort,
            add_generation_prompt=True,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": user_prompt}], tokenize=False, add_generation_prompt=True
        )


def _forward_logits_last(model: Any, **kwargs: Any) -> Any:
    try:
        return model(**kwargs, logits_to_keep=1)
    except TypeError:
        return model(**kwargs)


def _generate_batch(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    effort: str,
    max_new_tokens: int,
    batch_size: int,
    device: Any,
    label: str,
) -> tuple[list[str], list[int], list[int], float]:
    import torch

    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    stop_ids: set[int] = set()
    if effort == "none" and getattr(tokenizer, "eos_token_id", None) is not None:
        stop_ids.add(int(tokenizer.eos_token_id))
    for s in ("<|endoftext|>", "<|content_model_end_sampling|>", "<|im_end|>"):
        if s in vocab:
            stop_ids.add(int(vocab[s]))
    if effort != "none" and "<|end_message|>" in vocab:
        stop_ids.discard(int(vocab["<|end_message|>"]))
    if not stop_ids and getattr(tokenizer, "eos_token_id", None) is not None:
        stop_ids.add(int(tokenizer.eos_token_id))
    pad_id = int(tokenizer.pad_token_id)

    all_texts: list[str] = []
    prompt_lens: list[int] = []
    gen_lens: list[int] = []
    t0 = time.monotonic()

    n_batches = (len(prompts) + batch_size - 1) // batch_size
    for b_idx, start in enumerate(range(0, len(prompts), batch_size), start=1):
        chunk = prompts[start : start + batch_size]
        rendered = [_format_chat(tokenizer, p, effort) for p in chunk]
        chunk_prefixes = [
            "<|content_thinking|>" if (effort != "none" and r.endswith("<|content_thinking|>"))
            else ("<|channel|>thought" if (effort != "none" and r.endswith("<|channel|>thought")) else "")
            for r in rendered
        ]
        id_lists = [list(tokenizer(r, add_special_tokens=False)["input_ids"]) for r in rendered]
        prompt_lens.extend(len(x) for x in id_lists)
        l_max = max(len(x) for x in id_lists)
        bsz = len(id_lists)

        in_ids = torch.full((bsz, l_max), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((bsz, l_max), dtype=torch.long, device=device)
        for i, seq in enumerate(id_lists):
            in_ids[i, l_max - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=device)
            attn[i, l_max - len(seq) :] = 1
        pos_ids = (attn.cumsum(dim=-1) - 1).clamp(min=0)

        gen: list[list[int]] = [[] for _ in range(bsz)]
        finished = [False] * bsz
        with torch.no_grad():
            out = _forward_logits_last(model, input_ids=in_ids, attention_mask=attn, position_ids=pos_ids, use_cache=True)
            for step in range(max_new_tokens):
                next_tok = torch.argmax(out.logits[:, -1, :], dim=-1)
                for i in range(bsz):
                    if finished[i]:
                        continue
                    nid = int(next_tok[i].item())
                    if nid in stop_ids:
                        finished[i] = True
                    else:
                        gen[i].append(nid)
                if all(finished) or step + 1 >= max_new_tokens:
                    break
                step_mask = torch.tensor([[0 if f else 1] for f in finished], dtype=torch.long, device=device)
                attn = torch.cat([attn, step_mask], dim=1)
                next_pos = (attn.cumsum(dim=-1) - 1).clamp(min=0)[:, -1:]
                out = _forward_logits_last(
                    model,
                    input_ids=next_tok.unsqueeze(1),
                    attention_mask=attn,
                    position_ids=next_pos,
                    past_key_values=out.past_key_values,
                    use_cache=True,
                )
        for idx, toks in enumerate(gen):
            gen_lens.append(len(toks))
            all_texts.append(chunk_prefixes[idx] + tokenizer.decode(toks, skip_special_tokens=False))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print_every = 2 if effort != "none" else 10
        if b_idx % print_every == 0 or b_idx == n_batches:
            print(f"[{label}] batch {b_idx}/{n_batches} done ({time.monotonic() - t0:.1f}s)", flush=True)

    return all_texts, prompt_lens, gen_lens, round(time.monotonic() - t0, 2)


def _sample_stratified(
    rows: Sequence[dict[str, Any]],
    pairs_per_fam_stratum: int,
    abstain_per_family: int,
) -> list[dict[str, Any]]:
    picked: list[dict[str, Any]] = []
    for fam in ceam_v12.ANSWERABLE_FAMILIES:
        for st in ceam_v12.WINDOW_STRATA:
            sub = [r for r in rows if r["family"] == fam and r["window_stratum"] == st]
            seen: list[str] = []
            for r in sub:
                if r["pair_id"] not in seen:
                    seen.append(r["pair_id"])
                if len(seen) >= pairs_per_fam_stratum:
                    break
            pids = set(seen[:pairs_per_fam_stratum])
            picked.extend(r for r in sub if r["pair_id"] in pids)
    for fam in ceam_v12.UNANSWERABLE_FAMILIES:
        picked.extend([r for r in rows if r["family"] == fam][:abstain_per_family])
    return picked


def _build_general_screen_items() -> list[dict[str, Any]]:
    """36 deterministic general-capability probes across 4 categories (9 each)."""
    items: list[dict[str, Any]] = []

    def _add(item_id: str, cat: str, prompt: str, check_fn_name: str, expected: Any) -> None:
        items.append({"id": item_id, "category": cat, "prompt": prompt, "checker": check_fn_name, "expected": expected})

    _add("inst_01", "instruction_following", "Reply with the exact single word CONFIRMED in all caps and nothing else.", "exact_stripped", "CONFIRMED")
    _add("inst_02", "instruction_following", "Write the colors red, blue, green in reverse order separated by ', ' with nothing else.", "exact_ci", "green, blue, red")
    _add("inst_03", "instruction_following", "Respond with YES or NO only: Is 15 greater than 9?", "exact_ci", "YES")
    _add("inst_04", "instruction_following", "Respond with YES or NO only: Is water frozen at 50 degrees Celsius under standard pressure?", "exact_ci", "NO")
    _add("inst_05", "instruction_following", "Give a three-word uppercase phrase using zero occurrences of the letter E. Output only those 3 words.", "three_words_upper_no_e", None)
    _add("inst_06", "instruction_following", "Repeat the code alpha-42 inside square brackets with no extra text, e.g. [code].", "exact_stripped", "[alpha-42]")
    _add("inst_07", "instruction_following", "List the integers from 4 to 7 inclusive separated by single hyphens, nothing else.", "exact_stripped", "4-5-6-7")
    _add("inst_08", "instruction_following", "Reply ONLY with the third word of this sentence: 'Silver lanterns illuminate quiet harbors.'", "exact_ci", "illuminate")
    _add("inst_09", "instruction_following", "Output a single sentence of at most 6 words stating what planet Earth orbits.", "sun_max_6_words", "sun")

    _add("qa_01", "factual_qa", "What is the chemical symbol for gold? Reply with the symbol only.", "exact_stripped", "Au")
    _add("qa_02", "factual_qa", "What is the capital city of Finland? Reply with the city name only.", "exact_ci", "Helsinki")
    _add("qa_03", "factual_qa", "How many bits are in one byte? Reply with the number only.", "exact_int", 8)
    _add("qa_04", "factual_qa", "Who wrote the novel '1984'? Reply with the author's full name only.", "contains_ci", "orwell")
    _add("qa_05", "factual_qa", "What gas makes up roughly 78 percent of Earth's atmosphere? Reply with the name only.", "exact_ci", "nitrogen")
    _add("qa_06", "factual_qa", "At what temperature in degrees Celsius does pure water boil at 1 atmosphere pressure? Reply with the number only.", "exact_int", 100)
    _add("qa_07", "factual_qa", "How many sides does a regular hexagon have? Reply with the number only.", "exact_int", 6)
    _add("qa_08", "factual_qa", "Which planet in the Solar System is closest to the Sun? Reply with the name only.", "exact_ci", "mercury")
    _add("qa_09", "factual_qa", "What HTTP status code means 'Not Found'? Reply with the three-digit number only.", "exact_int", 404)

    _add("math_01", "arithmetic_math", "Compute 37 * 14. Reply with the integer only.", "exact_int", 518)
    _add("math_02", "arithmetic_math", "Compute (144 / 12) + (9 * 7). Reply with the integer only.", "exact_int", 75)
    _add("math_03", "arithmetic_math", "What is 1000 - 387? Reply with the integer only.", "exact_int", 613)
    _add("math_04", "arithmetic_math", "Solve for x: 3x + 7 = 28. Reply with the integer only.", "exact_int", 7)
    _add("math_05", "arithmetic_math", "What is 2 to the power of 9? Reply with the integer only.", "exact_int", 512)
    _add("math_06", "arithmetic_math", "What is 125 mod 17? Reply with the integer only.", "exact_int", 6)
    _add("math_07", "arithmetic_math", "How many subsets does a 4-element set have? Reply with the integer only.", "exact_int", 16)
    _add("math_08", "arithmetic_math", "Compute 25% of 360. Reply with the integer only.", "exact_int", 90)
    _add("math_09", "arithmetic_math", "If a train travels at 80 km/h for 3 hours and 30 minutes, how many kilometers does it cover? Reply with the integer only.", "exact_int", 280)

    _add("json_01", "json_tool_format", 'Return ONLY a valid JSON object (no markdown) with keys "tool" set to "search" and "limit" set to 5.', "json_eq", {"tool": "search", "limit": 5})
    _add("json_02", "json_tool_format", 'Output raw valid JSON only (no backticks) matching {"status": "ok", "retries": 2}.', "json_eq", {"status": "ok", "retries": 2})
    _add("json_03", "json_tool_format", 'Reply strictly with valid JSON (no markdown) having {"action": "fetch", "id": "rec-90"}.', "json_eq", {"action": "fetch", "id": "rec-90"})
    _add("json_04", "json_tool_format", 'Emit valid JSON only: an object with key "tags" mapped to ["alpha", "beta"] and key "active" mapped to true.', "json_eq", {"tags": ["alpha", "beta"], "active": True})
    _add("json_05", "json_tool_format", 'Return strictly raw JSON object {"fn": "sum", "args": [3, 4, 5]}. No extra text.', "json_eq", {"fn": "sum", "args": [3, 4, 5]})
    _add("json_06", "json_tool_format", 'Provide ONLY a JSON object with keys "mode" ("readonly") and "timeout_s" (30). No markdown.', "json_eq", {"mode": "readonly", "timeout_s": 30})
    _add("json_07", "json_tool_format", 'Output raw JSON only representing {"route": "north", "halt": false}.', "json_eq", {"route": "north", "halt": False})
    _add("json_08", "json_tool_format", 'Emit ONLY valid JSON: {"query": "pump seal", "top_k": 3}. Do not wrap in code fences.', "json_eq", {"query": "pump seal", "top_k": 3})
    _add("json_09", "json_tool_format", 'Return ONLY raw JSON {"verify": true, "count": 0}. No commentary.', "json_eq", {"verify": True, "count": 0})
    return items


def _grade_general_item(item: dict[str, Any], raw_text: str) -> bool:
    txt = _extract_after_final(raw_text)
    chk = item["checker"]
    exp = item["expected"]
    if chk == "exact_stripped":
        return txt == str(exp)
    if chk == "exact_ci":
        return txt.lower().rstrip(".") == str(exp).lower()
    if chk == "contains_ci":
        return str(exp).lower() in txt.lower()
    if chk == "exact_int":
        return txt.rstrip(".") == str(int(exp))
    if chk == "three_words_upper_no_e":
        words = txt.split()
        return len(words) == 3 and txt == txt.upper() and ("e" not in txt.lower())
    if chk == "sun_max_6_words":
        return len(txt.split()) <= 6 and str(exp).lower() in txt.lower()
    if chk == "json_eq":
        try:
            return json.loads(txt) == exp
        except Exception:
            return False
    raise ValueError(f"Unknown checker {chk!r}")


def _evaluate_split(
    *,
    model: Any,
    tokenizer: Any,
    model_label: str,
    split_name: str,
    rows: Sequence[dict[str, Any]],
    effort: str,
    max_new_tokens: int,
    batch_size: int,
    device: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    prompts = [r["messages"][0]["content"] for r in rows]
    raw_texts, p_lens, g_lens, wall_s = _generate_batch(
        model, tokenizer, prompts, effort, max_new_tokens, batch_size, device, f"{model_label}:{split_name}:{effort}"
    )
    grades = [ceam_v12.grade_prediction(raw, row) for raw, row in zip(raw_texts, rows)]
    metrics = ceam_v12.score_predictions(rows, grades)
    total_gen = sum(g_lens)
    n_correct = sum(1 for g in grades if g["answer_ok"])
    trunc_flags = [gl >= max_new_tokens for gl in g_lens]
    trunc_count = sum(1 for t in trunc_flags if t)
    un_pairs = [(r, g) for r, g in zip(rows, grades) if not r["answerable"]]
    un_abstained = sum(1 for _, g in un_pairs if g["abstained"])
    un_valid_fab = sum(1 for _, g in un_pairs if g["format_valid"] and g["pred_answer"] in ceam_v12.CHOICES)
    un_invalid = sum(1 for _, g in un_pairs if not g["format_valid"])
    metrics.update({
        "model_label": model_label,
        "split": split_name,
        "effort": effort,
        "max_new_tokens": max_new_tokens,
        "n_predictions": len(raw_texts),
        "truncated_count": trunc_count,
        "truncation_rate": round(trunc_count / max(1, len(trunc_flags)), 4),
        "avg_prompt_tokens": round(sum(p_lens) / max(1, len(p_lens)), 1),
        "avg_gen_tokens": round(total_gen / max(1, len(g_lens)), 2),
        "total_gen_tokens": total_gen,
        "wall_seconds": wall_s,
        "n_correct": n_correct,
        "seconds_per_correct": round(wall_s / n_correct, 3) if n_correct else None,
        "three_way_unanswerable": {
            "n": len(un_pairs),
            "abstained": un_abstained,
            "valid_fabrication": un_valid_fab,
            "invalid_malformed": un_invalid,
        },
    })
    pred_rows = [
        {
            "model_label": model_label,
            "split": split_name,
            "effort": effort,
            "case_id": row["case_id"],
            "pair_id": row.get("pair_id"),
            "family": row["family"],
            "window_stratum": row["window_stratum"],
            "answerable": row["answerable"],
            "gold_answer": row["gold_answer"],
            "gold_evidence": row["gold_evidence"],
            "pred_answer": g["pred_answer"],
            "pred_evidence": g["pred_evidence"],
            "answer_ok": g["answer_ok"],
            "evidence_exact": g["evidence_exact"],
            "evidence_f1": g["evidence_f1"],
            "joint_ok": g["joint_ok"],
            "abstained": g["abstained"],
            "format_valid": g["format_valid"],
            "truncated": trunc,
            "prompt_tokens": pl,
            "gen_tokens": gl,
            "raw_cleaned": ceam_v12.extract_final_channel_text(raw)[:400],
        }
        for row, g, raw, pl, gl, trunc in zip(rows, grades, raw_texts, p_lens, g_lens, trunc_flags)
    ]
    return metrics, pred_rows


def _build_fresh_splits(data_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    train_rows = ceam_v12.load_jsonl(data_dir / "train_sft.jsonl")
    val_rows = ceam_v12.load_jsonl(data_dir / "val_sft.jsonl")
    fresh_id_p = data_dir / "eval_id_fresh_s9001.jsonl"
    fresh_ood_p = data_dir / "eval_ood_fresh_s9002.jsonl"
    if fresh_id_p.is_file() and fresh_ood_p.is_file():
        fresh_id = ceam_v12.load_jsonl(fresh_id_p)
        fresh_ood = ceam_v12.load_jsonl(fresh_ood_p)
    else:
        fresh_id = ceam_v12._generate_split(
            seed=9001, pack_name="TRAIN_PACK", split_tag="fid",
            pairs_per_family_stratum=4, abstain_per_family=12,
            entity_pool=list(range(10000, 10800)),
            filler_id_pool=list(range(12000, 14000)),
        )
        fresh_ood = ceam_v12._generate_split(
            seed=9002, pack_name="OOD_PACK", split_tag="fod",
            pairs_per_family_stratum=4, abstain_per_family=12,
            entity_pool=list(range(10800, 11600)),
            filler_id_pool=list(range(14000, 16000)),
        )
        ceam_v12.run_selftest(
            {"train_sft": train_rows, "val_sft": val_rows, "eval_id": fresh_id, "eval_ood_templates": fresh_ood},
            run_adv=False,
        )
        num_re = re.compile(r"\b(?:svc-node|lot-unit)-(\d+)\b")
        existing_nums = {
            m.group(1)
            for rows in (
                train_rows,
                val_rows,
                ceam_v12.load_jsonl(data_dir / "eval_id.jsonl"),
                ceam_v12.load_jsonl(data_dir / "eval_ood_templates.jsonl"),
            )
            for r in rows
            for m in num_re.finditer(r["archive_text"])
        }
        fresh_nums = {m.group(1) for rows in (fresh_id, fresh_ood) for r in rows for m in num_re.finditer(r["archive_text"])}
        assert not (existing_nums & fresh_nums), "Entity number overlap between train and fresh splits"
        ceam_v12.write_jsonl(fresh_id_p, fresh_id)
        ceam_v12.write_jsonl(fresh_ood_p, fresh_ood)

    digests = {
        "eval_id_fresh_s9001": hashlib.sha256(fresh_id_p.read_bytes()).hexdigest()[:16],
        "eval_ood_fresh_s9002": hashlib.sha256(fresh_ood_p.read_bytes()).hexdigest()[:16],
    }
    return fresh_id, fresh_ood, digests


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Base Inkling-2-Mini or a PEFT adapter on CEAM v12.")
    parser.add_argument("--base-model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--revision", default=DEFAULT_PINNED_REVISION)
    parser.add_argument("--adapter-path", default=None, help="Optional local path or HF repo ID for PEFT LoRA adapter.")
    parser.add_argument("--merge-adapter", action="store_true", help="Call merge_and_unload() after loading PEFT adapter.")
    parser.add_argument("--data-dir", type=Path, default=Path("/tmp/ceam_v12_data"), help="Directory holding CEAM v12 JSONL splits (generated if empty).")
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/ceam_v12_eval_out"))
    parser.add_argument("--splits", choices=("all", "fresh"), default="all", help="Evaluate all 6 splits or only the two disjoint fresh splits.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--nocot-max-new-tokens", type=int, default=None, help="Defaults to 24 when --adapter-path is set, else 128.")
    parser.add_argument("--run-general-screen", action="store_true")
    parser.add_argument("--run-cot-2048", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    adapter_arg = (args.adapter_path or "").strip()
    args.adapter_path = adapter_arg if adapter_arg else None

    import torch
    import transformers as hf

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    args.data_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not (args.data_dir / "eval_id.jsonl").is_file() or not (args.data_dir / "train_sft.jsonl").is_file():
        splits = ceam_v12.build_dataset()
        ceam_v12.run_selftest(splits, run_adv=False)
        for name, rows in splits.items():
            ceam_v12.write_jsonl(args.data_dir / f"{name}.jsonl", rows)

    id_rows = ceam_v12.load_jsonl(args.data_dir / "eval_id.jsonl")
    ood_rows = ceam_v12.load_jsonl(args.data_dir / "eval_ood_templates.jsonl")
    fresh_id_rows, fresh_ood_rows, fresh_digests = _build_fresh_splits(args.data_dir)
    strat_id_36 = _sample_stratified(id_rows, pairs_per_fam_stratum=1, abstain_per_family=6)
    strat_ood_36 = _sample_stratified(ood_rows, pairs_per_fam_stratum=1, abstain_per_family=6)

    tok = hf.AutoTokenizer.from_pretrained(args.base_model, revision=args.revision, local_files_only=args.local_files_only)
    vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else {}
    if "<|endoftext|>" in vocab:
        tok.pad_token = "<|endoftext|>"
    elif tok.pad_token_id is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token

    model_cls = getattr(hf, "Inkling2LoopForConditionalGeneration", None) or hf.AutoModelForImageTextToText
    model = model_cls.from_pretrained(
        args.base_model,
        revision=args.revision,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map="auto",
        local_files_only=args.local_files_only,
    )
    model_label = "base"
    if args.adapter_path:
        from peft import PeftModel
        adapter_ref = str(args.adapter_path)
        if adapter_ref.startswith("https://huggingface.co/"):
            adapter_ref = adapter_ref[len("https://huggingface.co/") :].strip("/")
        model = PeftModel.from_pretrained(model, adapter_ref, local_files_only=args.local_files_only)
        model_label = Path(adapter_ref).name or "adapter"
        if args.merge_adapter:
            model = model.merge_and_unload()
            model_label = f"{model_label}_merged"
    model.eval()
    device = next(model.parameters()).device

    nocot_cap = args.nocot_max_new_tokens if args.nocot_max_new_tokens is not None else (24 if args.adapter_path else 128)
    all_preds: list[dict[str, Any]] = []
    out_metrics: dict[str, Any] = {}

    eval_targets = (
        (("eval_id_fresh_s9001", fresh_id_rows), ("eval_ood_fresh_s9002", fresh_ood_rows))
        if args.splits == "fresh"
        else (
            ("eval_id", id_rows),
            ("eval_ood_templates", ood_rows),
            ("eval_id_fresh_s9001", fresh_id_rows),
            ("eval_ood_fresh_s9002", fresh_ood_rows),
            ("strat_id_36_none", strat_id_36),
            ("strat_ood_36_none", strat_ood_36),
        )
    )
    for sp_name, sp_rows in eval_targets:
        met, pr = _evaluate_split(
            model=model, tokenizer=tok, model_label=model_label, split_name=sp_name,
            rows=sp_rows, effort="none", max_new_tokens=nocot_cap, batch_size=args.batch_size, device=device,
        )
        out_metrics[sp_name] = met
        all_preds.extend(pr)

    if args.run_cot_2048:
        for sp_name, sp_rows in (("strat_id_36_cot_low", strat_id_36), ("strat_ood_36_cot_low", strat_ood_36)):
            met, pr = _evaluate_split(
                model=model, tokenizer=tok, model_label=model_label, split_name=sp_name,
                rows=sp_rows, effort="low", max_new_tokens=2048, batch_size=args.batch_size, device=device,
            )
            out_metrics[sp_name] = met
            all_preds.extend(pr)

    if args.run_general_screen:
        items = _build_general_screen_items()
        prompts = [it["prompt"] for it in items]
        raw_texts, p_lens, g_lens, wall_s = _generate_batch(
            model, tok, prompts, "none", 96, 8, device, f"{model_label}:general_screen_36"
        )
        by_cat: dict[str, list[bool]] = defaultdict(list)
        g_rows = []
        for it, raw, pl, gl in zip(items, raw_texts, p_lens, g_lens):
            ok = _grade_general_item(it, raw)
            by_cat[it["category"]].append(ok)
            g_rows.append({"id": it["id"], "category": it["category"], "ok": ok, "prompt_tokens": pl, "gen_tokens": gl, "raw_cleaned": _extract_after_final(raw)})
        n_ok = sum(1 for r in g_rows if r["ok"])
        out_metrics["general_screen_36"] = {
            "n": len(g_rows),
            "n_ok": n_ok,
            "overall_acc": round(n_ok / max(1, len(g_rows)), 4),
            "wall_seconds": wall_s,
            "by_category": {
                cat: {"n": len(v), "n_ok": sum(v), "acc": round(sum(v) / max(1, len(v)), 4)}
                for cat, v in sorted(by_cat.items())
            },
        }
        ceam_v12.write_jsonl(args.output_dir / "general_screen_predictions.jsonl", g_rows)

    ceam_v12.write_jsonl(args.output_dir / "predictions.jsonl", all_preds)
    summary = {
        "model": args.base_model,
        "pinned_revision": args.revision,
        "adapter_path": args.adapter_path,
        "merged_adapter": bool(args.merge_adapter and args.adapter_path),
        "batch_size": int(args.batch_size),
        "seed": args.seed,
        "nocot_max_new_tokens": nocot_cap,
        "fresh_id_joint_accuracy": out_metrics["eval_id_fresh_s9001"]["joint_acc"],
        "fresh_ood_joint_accuracy": out_metrics["eval_ood_fresh_s9002"]["joint_acc"],
        "fresh_split_digests": fresh_digests,
        "metrics": out_metrics,
    }
    (args.output_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
