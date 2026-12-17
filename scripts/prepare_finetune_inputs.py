"""Rewrite Dream math rows onto the eval prompt and a boxed answer.

Code rows are copied unchanged. The output JSONL is the training mixture before
the GSM8K self-distillation rows are appended.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from sdar_dloop.data import EVAL_PROMPT_SENTENCE, clean_finetune_example


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean fine-tuning JSONL prompts and answers")
    parser.add_argument(
        "--input-jsonl",
        type=Path,
        default=Path("results/finetune_train_inputs.jsonl"),
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=Path("results/finetune_train_inputs_cleaned.jsonl"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("results/finetune_inputs_cleaned_manifest.json"),
    )
    args = parser.parse_args()

    counts: Counter[str] = Counter()
    math_missing_boxed = 0
    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.input_jsonl.open(encoding="utf-8") as src, args.output_jsonl.open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            cleaned, action = clean_finetune_example(json.loads(line))
            counts[action] += 1
            if action != "code" and "\\boxed{" not in cleaned["llm_response"]:
                math_missing_boxed += 1
            dst.write(json.dumps(cleaned, ensure_ascii=False) + "\n")

    math_rows = sum(counts[k] for k in counts if k != "code")
    manifest = {
        "input": str(args.input_jsonl),
        "output": str(args.output_jsonl),
        "eval_prompt_sentence": EVAL_PROMPT_SENTENCE,
        "rows": sum(counts.values()),
        "actions": dict(counts),
        "math_rows": math_rows,
        "math_rows_missing_boxed_after_clean": math_missing_boxed,
        "code_rows_unchanged": counts["code"],
    }
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    if math_missing_boxed:
        raise SystemExit(f"{math_missing_boxed} math rows still have no \\\\boxed answer")


if __name__ == "__main__":
    main()
