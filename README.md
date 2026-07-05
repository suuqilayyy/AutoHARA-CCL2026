# HARA Solution

CCL 2026 HARA 任务预测代码。默认使用 `Qwen/Qwen3.6-27B` 通过 OpenAI-compatible API 生成 `reasoning_process`，结构化标签由 train-only 检索、统计投票、规则校准和五折错例 Reflection 优化得到。

## 一句话逻辑

先用 `train.json` 建规则/案例/Reflection 知识库，代码模型给出稳定的 E/S/C/ASIL/FTTI 和文本字段，再让 27B 基于输入、最终标签和 RAG 证据生成可公开推理过程。

## 主流程

```text
train.json
  -> 统计投影模型和 exact-key 校准
  -> 五折错例导出
  -> 27B 生成 Reflection 知识库
  -> RAG 检索相似案例、冲突分布、控制能力统计、FTTI 统计、Reflection
  -> 代码输出最终标签
  -> 27B 生成 reasoning_process
  -> test_predictions.jsonl
```

## 常用命令

```powershell
# 构建检索知识库，只使用 train 标签；val/test 只用公开 input 做 top-k 检索预计算
.\scripts\build_kb.ps1 -IncludeTargets -MaxCasesPerBucket 3 -TargetTopK 7

# 导出最新 group 五折错例，并用 27B 全量生成 Reflection 库
.\scripts\build_reflection_kb.ps1 -RequireLLM -MaxWorkers 4

# 本地五折代理评估
.\scripts\evaluate_proxy.ps1

# 生成 test 结果
.\scripts\predict_test.ps1 -Output outputs\test_predictions.jsonl -RequireLLM -Force
```

API 配置放在 `.env.local`，不要提交该文件。默认模型在 `configs/default.yaml` 中是 `Qwen/Qwen3.6-27B`。

## 当前五折代理结果

```text
Random held-out rows:
  average accuracy: 94.71%
  average weighted-F1(E/S/C/ASIL): 94.69%
  FTTI MAE: 27.97

Held-out input combinations:
  average accuracy: 92.52%
  average weighted-F1(E/S/C/ASIL): 92.66%
  FTTI MAE: 60.41
```

官方隐藏 test 分数只能由平台评测得到；这里的五折结果用于本地调参与稳定性比较。

## 目录结构

```text
configs/default.yaml                      默认配置
knowledge_base/                           检索库、五折错例、Reflection 库
outputs/                                  最终预测结果和 LLM 缓存
scripts/                                  主流程脚本
src/hara_solution/predict.py              预测入口
src/hara_solution/predictor.py            总流程
src/hara_solution/empirical.py            结构化标签统计模型
src/hara_solution/kb.py                   RAG 知识库构建与检索
src/hara_solution/llm.py                  LLM 调用和 prompt
src/hara_solution/crossval_errors.py      五折错例导出
src/hara_solution/build_reflections.py    Reflection 生成
tests/test_solution.py                    基础测试
```

## 合规说明

系统使用不超过 35B 的 LLM：默认 `Qwen/Qwen3.6-27B`。`reasoning_process` 是可公开的模型推理过程摘要，会引用输入场景、校准标签、RAG 相似案例、统计规则和 Reflection 结论；不会输出隐藏思维链。
