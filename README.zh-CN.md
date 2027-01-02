# 表述引导自训练：推理与评测复现工程

论文 ***Reallocating communicative effort improves small language model reliability*** 的官方开源复现仓库。

本目录提供论文自训练未见迁移集（Transfer，900 题：OpenBookQA、SciQ、DROP 各 300 题）的完整推理与统计复现，包含两个冻结 listener、训练好的 rank-16 LoRA 适配器权重、确定性 `D00` 推理脚本、配对 bootstrap 95% 置信区间与精确双侧 McNemar 检验，以及与格式无关的离线语义抽取评测脚本。部署推理不附加任何 Human-speaker rule 或路由包装。

## 论文术语与工程对应

| 论文术语 | 工程对应项 |
|---|---|
| Qwen3-4B | `Qwen/Qwen3-4B-Instruct-2507` + `weights/qwen3_4b/` |
| Llama-3.2-3B | `meta-llama/Llama-3.2-3B-Instruct` + `weights/llama_3_2_3b/` |
| LoRA adapters | 注意力与前馈投影上的 rank-16 LoRA 适配器（$\alpha = 32$） |
| Transfer | `data/transfer_tasks.parquet`，OpenBookQA、SciQ、DROP 各 300 条 |
| D00 | 不附加规则包装的标准请求（`fgst.tasks.compile_d00`） |
| answer accuracy | 抽取答案通过对应数据源的冻结正确性校验 |
| answer parseability | 冻结解析器能否抽取出有效最终答案或选项标签（不论对错） |
| format-independent semantic audit | 离线盲测抽取模型（`Qwen/Qwen3-0.6B`）+ 规范化 + 冻结校验（`scripts/score_semantic.py`） |
| rescue / harm | 基线失败 $\to$ 适配成功 / 基线成功 $\to$ 适配失败 |

两个 listener 均采用论文中经独立 1,800 题开发集（覆盖配方 C1 与 C3–C8 及 25%–100% Pareto 核集留存比例）筛选后的最终配置：Qwen3-4B 保留 4,464 条合格轨迹中的 2,232 条（50%，配置 `C6`，开发集准确率 75.22%，显著高于 D00 采样基线 `C1` 的 32.00% 及 100% 全量训练的 66.11%）；Llama-3.2-3B 保留 4,043 条中的 1,011 条（25%，配置 `C5`，开发集准确率 59.83%，高于 `C1` 的 20.44% 及 100% 的 58.94%）。两个模型均仅使用回复 token 交叉熵损失，经 60 步 FP32 AdamW 更新（学习率 $5\times10^{-5}$，有效 batch size 128）。

## 环境安装

要求 Python 3.10/3.11、CUDA 12.x 兼容 NVIDIA 驱动、单卡至少 16 GB 显存（建议 24 GB）和约 35 GB 磁盘。Llama 模型需先在 Hugging Face 接受许可并设置 `HF_TOKEN`。

```bash
cd release/formulation-guided-self-training
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[test]'
pytest -q
python scripts/verify_assets.py
```

离线环境可通过环境变量指定本地基座权重路径：

```bash
export QWEN3_4B_MODEL=/models/Qwen3-4B-Instruct-2507
export LLAMA_3_2_3B_MODEL=/models/Llama-3.2-3B-Instruct
```

## 一键运行迁移评测

```bash
scripts/run_transfer.sh qwen3_4b outputs/qwen3_4b
scripts/run_transfer.sh llama_3_2_3b outputs/llama_3_2_3b
```

输出包含 `base.jsonl`、`adapted.jsonl`、逐题配对结果 `scored/paired_predictions.parquet` 及汇总统计 `scored/metrics.json`（含 2,000 次配对 bootstrap 95% CI 与精确双侧 McNemar $P$ 值）。可用 `--limit 3` 做快速安装验证（有限子集将标记 `paper_comparable=false`）。

### 主冻结解析器参考结果

| Listener | 样本数 | 基线准确率 | 适配后准确率 | 准确率增益 [95% CI] (pp) | McNemar $P$ | 基线可解析率 | 适配后可解析率 | 挽救 / 伤害 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-4B | 900 | 523 (58.11%) | 748 (83.11%) | +25.00 [21.89, 28.11] | $5.89\times10^{-51}$ | 876 (97.33%) | 897 (99.67%) | 244 / 19 |
| Llama-3.2-3B | 900 | 131 (14.56%) | 540 (60.00%) | +45.44 [42.00, 49.11] | $6.61\times10^{-92}$ | 762 (84.67%) | 889 (98.78%) | 443 / 34 |
| Pooled | 1,800 | 654 (36.33%) | 1,288 (71.56%) | +35.22 [32.78, 37.56] | $1.53\times10^{-141}$ | 1,638 (91.00%) | 1,786 (99.22%) | 687 / 53 |

## 可选：格式无关语义评测

复现论文 Methods（Self-training evaluation）与补充表 12–13 的离线盲测答案抽取校验：

```bash
python scripts/score_semantic.py \
  --base outputs/qwen3_4b/base.jsonl \
  --adapted outputs/qwen3_4b/adapted.jsonl \
  --output-dir outputs/qwen3_4b/semantic \
  --extractor-model Qwen/Qwen3-0.6B
```

论文迁移集格式无关语义评测参考结果（`reference/paper_transfer_semantic_results.csv`）：

| Listener | 样本数 | 基线语义准确率 | 适配后语义准确率 | 挽救 / 伤害 | 增益 [95% CI] (pp) | McNemar $P$ |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-4B | 900 | 706 (78.44%) | 770 (85.56%) | 82 / 18 | +7.11 [5.00, 9.33] | $6.15\times10^{-11}$ |
| Llama-3.2-3B | 900 | 531 (59.00%) | 618 (68.67%) | 159 / 72 | +9.67 [6.33, 12.89] | $1.03\times10^{-8}$ |
| Pooled | 1,800 | 1,237 (68.72%) | 1,388 (77.11%) | 241 / 90 | +8.39 [6.44, 10.33] | $4.65\times10^{-17}$ |

## 许可说明

代码采用 Apache-2.0 协议；基座模型权重、LoRA 适配权重及测试数据集仍遵循各自上游许可条款，详见 `THIRD_PARTY_NOTICES.md`。
