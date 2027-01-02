# Formulation-guided self-training: inference and evaluation reproduction

Official release repository for ***Reallocating communicative effort improves small language model reliability***.

This directory reproduces the paper's self-training transfer evaluation with the
two frozen listeners, their trained rank-16 LoRA adapter weights, and the
900-task unseen transfer partition (`OpenBookQA`, `SciQ`, `DROP`). It evaluates
deterministic greedy responses to the unchanged standard request (`D00`) before
and after adaptation, reporting paired answer accuracy, answer parseability,
rescue/harm transitions, 2,000-replicate paired bootstrap 95% confidence
intervals, exact two-sided McNemar $P$ values, and optional format-independent
semantic evaluation. No Human-speaker rule or routing wrapper is used at
deployment.

Chinese instructions: [README.zh-CN.md](README.zh-CN.md).

## What is included

| Paper term | Release artifact |
|---|---|
| Qwen3-4B | `Qwen/Qwen3-4B-Instruct-2507` + `weights/qwen3_4b/` |
| Llama-3.2-3B | `meta-llama/Llama-3.2-3B-Instruct` + `weights/llama_3_2_3b/` |
| LoRA adapters | rank-16 LoRA on attention and feed-forward projections ($\alpha = 32$) |
| Transfer | `data/transfer_tasks.parquet`, 300 OpenBookQA + 300 SciQ + 300 DROP |
| D00 | unchanged standard request compiled by `fgst.tasks.compile_d00` |
| answer accuracy | extracted answer passes the frozen source-specific correctness check |
| answer parseability | frozen verifier extracts a valid final answer or option label regardless of correctness |
| format-independent semantic audit | offline blinded extractor (`Qwen/Qwen3-0.6B`) + canonicalization + frozen verifier (`scripts/score_semantic.py`) |
| rescue / harm | base failure $\to$ adapted success / base success $\to$ adapted failure |

Both listeners use the development-selected Pareto-filtered runs reported in the
paper (screened across recipes C1 and C3--C8 and Pareto coreset retention fractions
25%, 50%, 75% and 100% on an independent 1,800-task development split).
Selection retained 2,232 of 4,464 eligible trajectories for Qwen3-4B (50%,
recipe `C6`, dev accuracy 75.22% vs 32.00% for the D00 sampling control `C1` and
66.11% at 100%) and 1,011 of 4,043 for Llama-3.2-3B (25%, recipe `C5`, dev
accuracy 59.83% vs 20.44% for `C1` and 58.94% at 100%). Both final adapters use
response-token cross-entropy alone over 60 AdamW optimization steps (FP32,
learning rate $5\times10^{-5}$, effective batch size 128).

## Requirements

- Linux x86-64, Python 3.10 or 3.11
- NVIDIA driver compatible with CUDA 12.x
- One GPU with at least 16 GB memory per listener (24 GB recommended)
- About 35 GB free disk for environment, Hugging Face cache, and outputs
- Accepted access to the gated Llama repository for the Llama run

Base weights are intentionally not duplicated. Scripts download them from
Hugging Face or load local directories via environment variables.

## Clean setup

```bash
cd release/formulation-guided-self-training
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[test]'
pytest -q
python scripts/verify_assets.py
```

For Llama, authenticate after accepting its upstream licence:

```bash
export HF_TOKEN=your_read_token
```

For an offline machine, point each variable to a local model directory:

```bash
export QWEN3_4B_MODEL=/models/Qwen3-4B-Instruct-2507
export LLAMA_3_2_3B_MODEL=/models/Llama-3.2-3B-Instruct
```

## Run the transfer evaluation

Run one listener at a time. Each command writes `base.jsonl`, `adapted.jsonl`,
row-level `scored/paired_predictions.parquet`, and `scored/metrics.json` (with
2,000-replicate paired bootstrap 95% CIs and exact two-sided McNemar $P$ values):

```bash
scripts/run_transfer.sh qwen3_4b outputs/qwen3_4b
scripts/run_transfer.sh llama_3_2_3b outputs/llama_3_2_3b
```

Generation is deterministic greedy (`temperature=0`, `top_p=1`, max 1,024 new
tokens) with one D00 response per task. `--batch-size 1` is the conservative
default. Add `--limit 3` for a quick installation smoke test (limited runs set
`paper_comparable=false`).

### Primary frozen-verifier results (paper reference)

| Listener | $n$ | Base acc. | Adapted acc. | $\Delta$ acc. [95% CI] (pp) | McNemar $P$ | Base parse. | Adapted parse. | Rescue / Harm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-4B | 900 | 523 (58.11%) | 748 (83.11%) | +25.00 [21.89, 28.11] | $5.89\times10^{-51}$ | 876 (97.33%) | 897 (99.67%) | 244 / 19 |
| Llama-3.2-3B | 900 | 131 (14.56%) | 540 (60.00%) | +45.44 [42.00, 49.11] | $6.61\times10^{-92}$ | 762 (84.67%) | 889 (98.78%) | 443 / 34 |
| Pooled | 1,800 | 654 (36.33%) | 1,288 (71.56%) | +35.22 [32.78, 37.56] | $1.53\times10^{-141}$ | 1,638 (91.00%) | 1,786 (99.22%) | 687 / 53 |

A structurally valid full run evaluates all 900 tasks and satisfies the paired
transition identity:

```text
adapted_success - base_success = rescue - harm
```

## Optional: format-independent semantic evaluation

To reproduce the manuscript's offline extracted-answer semantic audit (Methods:
*Self-training evaluation*; Supplementary Tables 12 and 13), run
`scripts/score_semantic.py` on the generated `base.jsonl` and `adapted.jsonl`.
An offline `Qwen/Qwen3-0.6B` extractor blinded to reference labels extracts each
response's stated final answer from free-form text (truncating responses above
3,000 characters), followed by source-specific canonicalization and the frozen
verifier:

```bash
python scripts/score_semantic.py \
  --base outputs/qwen3_4b/base.jsonl \
  --adapted outputs/qwen3_4b/adapted.jsonl \
  --output-dir outputs/qwen3_4b/semantic \
  --extractor-model Qwen/Qwen3-0.6B
```

Expected transfer semantic results from the paper (`reference/paper_transfer_semantic_results.csv`):

| Listener | $n$ | Base semantic | Adapted semantic | Gain / Loss | $\Delta$ [95% CI] (pp) | McNemar $P$ |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-4B | 900 | 706 (78.44%) | 770 (85.56%) | 82 / 18 | +7.11 [5.00, 9.33] | $6.15\times10^{-11}$ |
| Llama-3.2-3B | 900 | 531 (59.00%) | 618 (68.67%) | 159 / 72 | +9.67 [6.33, 12.89] | $1.03\times10^{-8}$ |
| Pooled | 1,800 | 1,237 (68.72%) | 1,388 (77.11%) | 241 / 90 | +8.39 [6.44, 10.33] | $4.65\times10^{-17}$ |

## Inspect success and failure cases

`scored/paired_predictions.parquet` records `transition` (`rescue`, `harm`,
`success_preserved`, `failure_persisted`):

```bash
python - <<'PY'
import pandas as pd
p = pd.read_parquet('outputs/qwen3_4b/scored/paired_predictions.parquet')
print(p.groupby(['source_id', 'transition']).size().unstack(fill_value=0))
print(p[p.transition.isin(['rescue', 'harm'])][
    ['task_id', 'source_id', 'transition', 'base_output', 'adapted_output']
].head(10).to_string(index=False))
PY
```

## Reproducibility boundary and licensing

This repository packages the frozen rank-16 LoRA adapters, transfer benchmark
tasks, deterministic inference, paired bootstrap and McNemar statistics, and
format-independent semantic verification scripts needed to reproduce Figure 6's
transfer evaluation. Code is Apache-2.0; base models, adapters, and benchmark
rows remain subject to upstream terms documented in `THIRD_PARTY_NOTICES.md`.
