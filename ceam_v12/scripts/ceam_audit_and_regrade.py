#!/usr/bin/env python3
"""Audit published CEAM predictions without modifying the canonical scorer.

Usage: python ceam_audit_and_regrade.py --asset-root /path/to/benchmark-snapshot
       --output /path/to/new-audit.json

Requires only the standard library. The asset root must contain the public
generate_ceam_v12.py and eval_receipts/b1_qual/ files from dataset revision
627f070c4c6f1e9b0824a170958c46492401615b. No model inference is performed.
"""

import argparse
import hashlib
import importlib.util
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

GENERATOR_SHA = "9cbb3b1230ce4f88a055c43b0989d07ab51f6cabc611fecf5ccd0934b1011d00"
EXPECTED = {
    ("base_s42", "eval_id_fresh_s9001"): (47, 50),
    ("base_s42", "eval_ood_fresh_s9002"): (34, 42),
    ("adapter_s42", "eval_id_fresh_s9001"): (101, 101),
    ("adapter_s42", "eval_ood_fresh_s9002"): (96, 96),
    ("base_ood_gen_s42", "eval_ood_templates"): (25, 33),
    ("adapter_ood_gen_s42", "eval_ood_templates"): (97, 97),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Choose a new output file; existing evidence is not overwritten.")
    generator = args.asset_root / "generate_ceam_v12.py"
    assert sha(generator) == GENERATOR_SHA, "Unexpected generator/scorer bytes"
    spec = importlib.util.spec_from_file_location("ceam_public_audit_generator", generator)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    canonical_regex = module.FRAMED_STRICT_RE
    before = r")[ ]*(?:<\|end_message\|>"
    after = r")[ \t\r\n]*(?:<\|end_message\|>"
    assert canonical_regex.pattern.count(before) == 1, "Expected one evidence/EOS boundary"
    relaxed_regex = re.compile(canonical_regex.pattern.replace(before, after), canonical_regex.flags)
    outputs = []
    hashes = {"generate_ceam_v12.py": GENERATOR_SHA}
    records = {}
    runs = list(dict.fromkeys(run for run, _ in EXPECTED))
    for run in runs:
        path = args.asset_root / "eval_receipts" / "b1_qual" / run / "predictions.jsonl"
        hashes[str(path.relative_to(args.asset_root))] = sha(path)
        summary_path = path.with_name("eval_summary.json")
        summary = json.loads(summary_path.read_text())
        assert sha(path) == summary["predictions_file_sha256"]
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        grouped = defaultdict(list)
        for row in rows:
            grouped[row["split"]].append(row)
        records[run] = {(r["split"], r["case_id"]): r for r in rows}
        for split, cases in grouped.items():
            assert len(cases) == 120
            module.FRAMED_STRICT_RE = canonical_regex
            strict = [module.grade_prediction(row["raw_output"], row) for row in cases]
            for row, grade in zip(cases, strict):
                for key in ("format_valid", "answer_ok", "joint_ok", "abstained"):
                    assert row[key] == grade[key], (run, row["case_id"], key)
            module.FRAMED_STRICT_RE = relaxed_regex
            relaxed = [module.grade_prediction(row["raw_output"], row) for row in cases]
            module.FRAMED_STRICT_RE = canonical_regex
            strict_n = sum(g["joint_ok"] for g in strict)
            relaxed_n = sum(g["joint_ok"] for g in relaxed)
            assert (strict_n, relaxed_n) == EXPECTED[(run, split)]
            recovered = [r["case_id"] for r, a, b in zip(cases, strict, relaxed)
                         if not a["joint_ok"] and b["joint_ok"]]
            outputs.append({
                "run": run, "split": split, "n": len(cases),
                "canonical_joint_n": strict_n, "whitespace_only_joint_n": relaxed_n,
                "canonical_format_valid_n": sum(g["format_valid"] for g in strict),
                "whitespace_only_format_valid_n": sum(g["format_valid"] for g in relaxed),
                "recovered_exact_case_ids": recovered,
                "full_split_cap_reached_n": sum(r["truncated"] for r in cases),
                "unanswerable_cap_reached_n": sum(r["truncated"] for r in cases if not r["answerable"]),
            })

    transitions = Counter()
    for key, base in records["base_s42"].items():
        if key[0] != "eval_ood_fresh_s9002":
            continue
        adapter = records["adapter_s42"][key]
        status_base = "exact" if base["joint_ok"] else "valid_wrong" if base["format_valid"] else "malformed"
        status_adapter = "exact" if adapter["joint_ok"] else "valid_wrong" if adapter["format_valid"] else "malformed"
        transitions[f"{status_base}_to_{status_adapter}"] += 1
    assert transitions == Counter({"exact_to_exact": 31, "malformed_to_exact": 33,
                                   "valid_wrong_to_exact": 32, "exact_to_valid_wrong": 3,
                                   "valid_wrong_to_valid_wrong": 8, "malformed_to_valid_wrong": 13})
    result = {
        "analysis": "Read-only rescoring of previously published predictions; no model rerun",
        "dataset_revision": "627f070c4c6f1e9b0824a170958c46492401615b",
        "canonical_results_reproduced": True,
        "relaxation": "Only permit tab/newline/carriage-return whitespace after evidence before the end marker",
        "canonical_regex": canonical_regex.pattern,
        "whitespace_only_regex": relaxed_regex.pattern,
        "source_sha256": hashes,
        "results": outputs,
        "fresh_unfamiliar_canonical_transitions": dict(transitions),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"canonical_results_reproduced": True,
                      "results": outputs, "transitions": dict(transitions)}, indent=2))


if __name__ == "__main__":
    main()
