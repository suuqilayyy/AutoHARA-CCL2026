# SAGE-HARA | AutoHARA-CCL2026

**Structured Assessment with Grounded Explanations for HARA**

CCL26-Eval Task 11 系统实现。先用训练数据统计、字段依赖和经验校准规则完成 HARA
结构化记录，再由 `Qwen/Qwen3.6-27B` 根据输入、固定标签和检索证据生成中文解释。
默认流程不让 LLM 改写风险标签，也不进行模型微调。

![SAGE-HARA pipeline](paper/camera_ready/figures/system_overview.png)

## Camera-Ready 更新

此次更新补充的是**原有六个变体的固定参数复跑与 Macro-F1 统计**，不是新模型、
新调参结果或新增独立测试集。原有 96 个数值指标均得到复现。

| 完整系统 | Random rows | Grouped inputs |
|---|---:|---:|
| 五字段平均 Accuracy (%) | 94.66 | 93.54 |
| E/S/C/ASIL 平均 weighted F1 (%) | 94.64 | 93.58 |
| E/S/C/ASIL 平均 Macro-F1 (%) | 75.25 | 73.82 |
| FTTI MAE | 28.25 | 42.97 |

官方提交成绩保持不变：Task 1 **85.60**、Task 2 **81.24**、Overall **82.98**。
本地指标与官方隐藏测试集不是同一次评估，不能据此重建官方总分。

- [完整实验结果](experiments/results/camera_ready/summary.md)
- [复现协议与边界](docs/reproducibility.md)
- [Camera-ready 修改说明](docs/camera-ready.md)
- [论文发布说明](paper/README.md)（最终论文文件本次暂不发布）

## 目录结构

```text
.
├── src/hara_solution/            结构化预测、检索、LLM 和基础评估代码
├── configs/default.yaml         原有推理配置
├── data/                        本地官方数据，不提交原始数据
├── experiments/
│   ├── run_ablation.py          六变体、两种划分的离线复现入口
│   └── results/camera_ready/    汇总结果、历史基准和标签一致性报告
├── scripts/                     PowerShell 流程入口、独立标签检查
├── knowledge_base/              已有训练派生知识库和 Reflection 快照
├── outputs/                     本地运行产物；保留既有提交预测快照
├── paper/                       论文文件发布边界说明；最终论文文件暂不发布
├── docs/                        架构、复现、论文修改说明
├── tests/                       无数据单元测试与可选真实数据集成测试
├── .github/workflows/tests.yml   Windows/Linux 离线测试配置
└── CITATION.cff                  软件引用信息
```

推理算法仍位于原来的 `src/hara_solution/`；此次整理未改动该目录的预测实现或参数。
原有脚本名称和父目录数据布局继续兼容。
模块职责与数据流见 [系统架构](docs/architecture.md)。

## 快速复现：不需要 API

需要 Python 3.10 或更高版本。离线评估与测试路径使用 Python 标准库。
从任务组织方取得数据后，在 `data/` 放置 `train.json`、`val.json`、`test.json`；
也可以直接向命令传入已有文件路径。

```bash
python -m unittest discover -s tests -v
python experiments/run_ablation.py --train data/train.json --reference experiments/results/camera_ready/reference_metrics.json
```

结果默认写入 `outputs/ablation/`，包含 `results.json`、`summary.md` 和 `folds.json`。
加上 `--save-predictions` 可保留每个变体的逐条 out-of-fold 预测。
脚本会校验分组无完全相同输入的交叉重叠，并对旧指标进行回归核对。

Windows 也可直接运行：

```powershell
.\scripts\run_ablation.ps1
```

PowerShell 脚本按“显式路径、`HARA_DATA_DIR`、仓库 `data/`、原有父目录”寻找数据；
显式指定路径或 `HARA_DATA_DIR` 后不会静默改用另一份数据。
没有官方数据时，真实数据集成测试会明确跳过，其余单元测试仍可运行。

## 生成解释：需要 API

API 设置见 [`.env.example`](.env.example)，真实凭据仅放在本地 `.env.local`。
以下 Reflection 和解释生成步骤会调用 API，可能产生费用；离线复现不会调用。

```powershell
# 构建知识库；val/test 仅使用公开输入预计算检索，不使用其标签
.\scripts\build_kb.ps1 -IncludeTargets -MaxCasesPerBucket 3 -TargetTopK 7

# 导出训练集 grouped 五折错例，并生成 Reflection
.\scripts\build_reflection_kb.ps1 -RequireLLM -MaxWorkers 4

# 写入新的本地输出，避免覆盖已有提交快照
.\scripts\predict_test.ps1 -Output outputs\local\test_predictions.jsonl -RequireLLM
```

仅检查流程、不调用 LLM：

```powershell
.\scripts\predict_test.ps1 -Output outputs\smoke\predictions.jsonl -DisableLLM -Limit 3
```

`-DisableLLM` 使用模板解释，不能作为论文中 LLM 生成质量的复现。
论文默认流程保持 `llm_update_labels: false`，不要开启标签覆盖选项来复现表中结果。

## 标签检查与适用范围

```bash
python scripts/check_rationale_labels.py --predictions outputs/test_predictions.jsonl --output outputs/label_check.json
```

已有 1,000 条提交结果通过了末句 E/S/C/ASIL/FTTI 字符串一致性检查。
**这不是语义验证**：不检查中间论断的真实性、证据充分性或隐藏 gold label 的正确性。

方法使用人工选定的字段权重、规则和阈值。Grouped validation 排除完全相同输入
跨折出现，但不能排除开发阶段选择偏差，也没有证明跨领域泛化。
本地 Macro-F1 包含 C 的 `/` 类，使用 gold/prediction 中出现过的类别；
官方隐藏评分器的完整类别处理细节尚未核实。更多说明见 [复现文档](docs/reproducibility.md)。

## 数据与运行产物

原始数据、API 配置、LLM 缓存和新生成的逐条预测保持在本地。
`knowledge_base/` 与 `outputs/test_predictions.jsonl` 保留原仓库已有快照。
运行缓存 `outputs/llm_cache.jsonl` 不再作为需要提交的源码文件。

软件引用信息见 [CITATION.cff](CITATION.cff)。论文模板、作者邮箱和通讯作者标记
仍须按会议最终要求确认；源码整理不代表已向会议或 GitHub 发布新版本。
