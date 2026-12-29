#!/usr/bin/env python3
"""Format-independent semantic evaluation via blinded offline answer extraction.

Implements the paper's extract-then-verify audit (Methods: Self-training evaluation):
an offline instruction-tuned model (default: Qwen/Qwen3-0.6B), blinded to reference
answers and condition labels, extracts each response's stated final answer from
free-form text (truncating responses above 3,000 characters). Source-specific
canonicalization and the frozen benchmark verifier then determine correctness.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from fgst.metrics import paired_metrics
from fgst.semantic import (
    EXTRACTION_SYSTEM_PROMPT,
    canonicalize_extracted_answer,
    parse_extraction_output,
    verify_extracted_answer,
)
from fgst.tasks import visible_payload


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build_extractor_prompt(tokenizer, source_id: str, task_row: pd.Series, response_text: str, max_chars: int) -> str:
    payload = visible_payload(task_row.to_dict())
    question = str(payload.get("question", payload.get("prompt", "")))
    choices = payload.get("choices")
    if choices not in (None, "", [], {}):
        question = f"{question}\nChoices: {json.dumps(choices, ensure_ascii=False)}"
    user_msg = (
        f"Benchmark source: {source_id}\n"
        f"Question:\n{question}\n\n"
        f"Model response:\n{str(response_text)[:max_chars]}\n\n"
        'Extract the final answer explicitly stated by the response as JSON: {"answer": "..."}'
    )
    messages = [
        {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def extract_batch(
    model,
    tokenizer,
    prompts: list[str],
    batch_size: int = 8,
    max_new_tokens: int = 64,
) -> list[str]:
    outputs: list[str] = []
    target_device = next(model.parameters()).device
    for offset in range(0, len(prompts), batch_size):
        chunk = prompts[offset : offset + batch_size]
        encoded = tokenizer(chunk, return_tensors="pt", padding=True, truncation=True, max_length=2048)
        prompt_width = encoded.input_ids.shape[1]
        encoded = {k: v.to(target_device) for k, v in encoded.items()}
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        outputs.extend(tokenizer.batch_decode(generated[:, prompt_width:], skip_special_tokens=True))
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Format-independent semantic evaluation using an offline blinded answer extractor."
    )
    parser.add_argument("--tasks", type=Path, default=Path("data/transfer_tasks.parquet"))
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapted", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--extractor-model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-response-chars", type=int, default=3000)
    parser.add_argument("--device-map", default="auto")
    args = parser.parse_args()

    tasks = pd.read_parquet(args.tasks).set_index("task_id")
    base = {row["task_id"]: row for row in read_jsonl(args.base)}
    adapted = {row["task_id"]: row for row in read_jsonl(args.adapted)}
    if set(base) != set(adapted):
        raise ValueError("base and adapted task IDs differ")
    if not set(base).issubset(tasks.index):
        raise ValueError("predictions contain unknown task IDs")

    tokenizer = AutoTokenizer.from_pretrained(args.extractor_model, use_fast=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.extractor_model, dtype=dtype, device_map=args.device_map, low_cpu_mem_usage=True
    )
    model.eval()

    task_ids = sorted(base)
    base_prompts = [
        build_extractor_prompt(tokenizer, tasks.loc[tid].source_id, tasks.loc[tid], base[tid]["output_text"], args.max_response_chars)
        for tid in task_ids
    ]
    adapted_prompts = [
        build_extractor_prompt(tokenizer, tasks.loc[tid].source_id, tasks.loc[tid], adapted[tid]["output_text"], args.max_response_chars)
        for tid in task_ids
    ]

    base_raw = extract_batch(model, tokenizer, base_prompts, batch_size=args.batch_size)
    adapted_raw = extract_batch(model, tokenizer, adapted_prompts, batch_size=args.batch_size)

    paired = []
    for tid, b_raw, a_raw in zip(task_ids, base_raw, adapted_raw, strict=True):
        task = tasks.loc[tid]
        b_ok, b_ans, _ = parse_extraction_output(b_raw)
        a_ok, a_ans, _ = parse_extraction_output(a_raw)
        base_success, base_parseable = verify_extracted_answer(task.source_id, b_ans, task.gold_verifier_payload)
        adapted_success, adapted_parseable = verify_extracted_answer(task.source_id, a_ans, task.gold_verifier_payload)
        transition = (
            "rescue" if (not base_success and adapted_success)
            else "harm" if (base_success and not adapted_success)
            else "success_preserved" if base_success
            else "failure_persisted"
        )
        paired.append({
            "task_id": tid,
            "source_id": task.source_id,
            "model_id": base[tid]["model_id"],
            "base_extractor_ok": b_ok,
            "adapted_extractor_ok": a_ok,
            "base_extracted": canonicalize_extracted_answer(task.source_id, b_ans),
            "adapted_extracted": canonicalize_extracted_answer(task.source_id, a_ans),
            "base_success": base_success,
            "adapted_success": adapted_success,
            "base_parseable": base_parseable,
            "adapted_parseable": adapted_parseable,
            "transition": transition,
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(paired).to_parquet(args.output_dir / "paired_semantic_predictions.parquet", index=False)
    overall = paired_metrics(paired)
    by_source = {
        src: paired_metrics([r for r in paired if r["source_id"] == src])
        for src in sorted({r["source_id"] for r in paired})
    }
    summary = {
        "extractor_model": args.extractor_model,
        "paper_comparable": len(paired) == 900,
        "invalid_extractor_outputs": sum(not r["base_extractor_ok"] for r in paired) + sum(not r["adapted_extractor_ok"] for r in paired),
        "overall": overall,
        "by_source": by_source,
    }
    (args.output_dir / "semantic_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
