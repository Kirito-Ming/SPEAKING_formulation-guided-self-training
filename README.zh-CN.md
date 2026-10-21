# 表述引导自训练：最小推理复现工程

本目录用于复现论文中的 transfer 评测：两个冻结 listener、对应的
trajectory-layer 权重，以及 900 条 transfer 测试任务。程序分别对未适配
base listener 和加载 LoRA 后的 adapted listener 运行确定性 `D00` 推理，
再计算配对成功、rescue（挽救）、harm（伤害）和 net gain（净增益）。部署
推理不会添加 Human-speaker rule，也不使用路由 wrapper。

## 论文术语与工程变量

| 论文术语 | 工程对应项 |
|---|---|
| Qwen3-4B | `Qwen/Qwen3-4B-Instruct-2507` + `weights/qwen3_4b/` |
| Llama-3.2-3B | `meta-llama/Llama-3.2-3B-Instruct` + `weights/llama_3_2_3b/` |
| trajectory layers | attention/FFN projection 上 rank=16、alpha=32 的 LoRA |
| Transfer | OpenBookQA、SciQ、DROP 各 300 条，共 900 条 |
| D00 | 不加规则提示的标准请求 |
| task success | 抽取答案与 source-specific verifier 的标准答案一致 |
| parseability | 能抽取出有效答案，不考虑答案是否正确 |
| rescue | `base_success=False` 且 `adapted_success=True` |
| harm | `base_success=True` 且 `adapted_success=False` |
| net gain | `rescue - harm` |

两个 listener 均使用论文报告的 Pareto-filtered run。开发集选择为：Qwen3-4B
保留 4,464 个 task-level trajectories 中的 2,232 个（50%）；Llama-3.2-3B
保留 4,043 个中的 1,011 个（约 25%）。`C6` 和 `C5` 分别是两次运行的配置
标识，不代表额外的学习目标；两个最终 listener 都只使用 response-token
cross-entropy。

## 新 Linux 环境安装

要求 Python 3.10/3.11、CUDA 12.x 兼容的 NVIDIA 驱动、单卡至少 16 GB
显存（建议 24 GB）和约 35 GB 磁盘。Llama base 模型需要先在 Hugging Face
接受上游许可并配置 `HF_TOKEN`。

```bash
cd release/formulation-guided-self-training
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[test]'
pytest -q
python scripts/verify_assets.py
```

base 权重不重复打包。在线环境会按 Hugging Face ID 下载；离线环境可指定：

```bash
export QWEN3_4B_MODEL=/models/Qwen3-4B-Instruct-2507
export LLAMA_3_2_3B_MODEL=/models/Llama-3.2-3B-Instruct
```

## 一键评测

```bash
scripts/run_transfer.sh qwen3_4b outputs/qwen3_4b
scripts/run_transfer.sh llama_3_2_3b outputs/llama_3_2_3b
```

输出包含 `base.jsonl`、`adapted.jsonl`、逐任务配对结果
`scored/paired_predictions.parquet` 和汇总 `scored/metrics.json`。显存不足时
默认的 `--batch-size 1` 优先保证显存兼容。可以用 `--limit 3` 做安装
smoke test，但有限子集会标记 `paper_comparable=false`，不能与论文结果比较。

评测只使用一种答案抽取规则：存在 `Final answer:` 时取最后一个该字段，否则
取响应的最后一个非空行。parseability 表示能按来源规则抽取出答案；task
success 还要求答案满足 benchmark correctness criterion。

论文冻结运行的完整 transfer 结果为：

| Listener | 样本数 | Base success | Adapted success | Base parseable | Adapted parseable | Rescue | Harm | Net gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-4B | 900 | 523 (58.11%) | 748 (83.11%) | 876 (97.33%) | 897 (99.67%) | 244 | 19 | +225 |
| Llama-3.2-3B | 900 | 131 (14.56%) | 540 (60.00%) | 762 (84.67%) | 889 (98.78%) | 443 | 34 | +409 |
| Pooled | 1,800 | 654 (36.33%) | 1,288 (71.56%) | 1,638 (91.00%) | 1,786 (99.22%) | 687 | 53 | +634 |

合法的完整运行必须覆盖 900 条任务并满足配对恒等式：

```text
adapted_success - base_success = rescue - harm
```

`transition` 可取 `rescue`、`harm`、`success_preserved`、
`failure_persisted`，可直接筛选成功、失败、挽救和伤害案例。
`conditional_rescue` 的分母是 base failures；`conditional_harm` 的分母是
base successes，分母为零时记为 `null`。unconditional rescue/harm rate 的
分母始终是全部评测任务。parseability 与 correctness 分开报告，因为能抽取
答案不代表答案正确。

## 复现边界与许可

这是论文推理结果的最小复现，不重跑 Human-speaker rule 发现、候选 trajectory
生成、Pareto 选择或 60 个训练 steps。代码使用 Apache-2.0；base 模型、LoRA
衍生权重和数据集任务仍受各自上游条款约束。SciQ 为非商业许可，OpenBookQA
的 Hugging Face dataset card 当前没有明确许可。公开发布前必须阅读并处理
`THIRD_PARTY_NOTICES.md` 中的边界。
