# CrossLLM Data Forge

一个只负责**合成训练数据生产与质量控制**的练手项目。系统通过在线 API 完成以下分工：

- DeepSeek：批量生成多样化业务问题。
- DeepSeek：批量生成标准答案，并依据冻结规则修订答案。
- ChatGPT：独立执行规则审核和多维评分。
- GLM：仅对默认 2% 的通过样本做中文自然度抽检，以节省额度。

项目当前不训练 Student，也不执行 OPD。它输出可供后续 SFT、偏好训练或蒸馏使用的数据资产。

## 快速开始

要求 Python 3.11 或更高版本。

```powershell
cd D:\crossllm-data-forge
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

项目已经提供 `.env`，请在其中填写自己的 API 信息。不要把真实密钥写入代码、YAML 或文档。

```dotenv
OPENAI_API_KEY=
OPENAI_MODEL=
OPENAI_BASE_URL=https://api.openai.com/v1

DEEPSEEK_API_KEY=
DEEPSEEK_MODEL=
DEEPSEEK_BASE_URL=

GLM_API_KEY=
GLM_MODEL=
GLM_BASE_URL=
```

`OPENAI_API_KEY` 指 OpenAI API 凭据；ChatGPT 网页订阅本身不等同于 API 额度。DeepSeek 与 GLM 通过可配置的 OpenAI 兼容端点接入，模型名和 Base URL 以你实际账号控制台为准。

先进行无网络检查：

```powershell
crossllm-data-forge validate-domain
pytest
```

如已填写 `.env`，再检查本机环境变量是否齐全：

```powershell
crossllm-data-forge check-env
```

生成一个小批次验证真实接口：

```powershell
crossllm-data-forge run --count 10 --run-id smoke-001
crossllm-data-forge report --run-id smoke-001
```

确认结果后再扩大规模：

```powershell
crossllm-data-forge run --count 1000 --run-id portfolio-v1
```

相同 `run-id` 可以断点续跑；已经进入 `accepted.jsonl` 或 `manual_review.jsonl` 的样本不会重复处理。

## 数据流程

```mermaid
flowchart LR
    A["冻结业务规则与标签"] --> B["DeepSeek 生成候选问题"]
    B --> C["确定性去重与规则编号校验"]
    C --> D["DeepSeek 生成标准答案"]
    D --> E["ChatGPT 业务审核"]
    E -->|通过| F["GLM 低比例自然度抽检"]
    E -->|可修订| G["DeepSeek 回修一次"]
    G --> E
    E -->|拒绝或仍不合格| H["人工复核队列"]
    F -->|通过或未抽中| I["SFT 数据与运行报告"]
    F -->|不通过| H
    G --> J["回修前后形成偏好对"]
```

## 运行产物

每次运行写入 `data/runs/<run-id>/`：

| 文件 | 内容 |
|---|---|
| `manifest.json` | 本次运行配置、角色与目标数量 |
| `candidates.jsonl` | 去重并通过基础校验的候选问题 |
| `trace.jsonl` | 每次 API 调用的模型、角色、延迟和原始响应 |
| `accepted.jsonl` | 完整的通过样本及质量元数据 |
| `sft_train.jsonl` | messages 格式的 SFT 候选数据 |
| `preference_pairs.jsonl` | 回修前后的 chosen/rejected 数据 |
| `manual_review.jsonl` | 模型分歧、格式失败或低分样本 |
| `generation_rejections.jsonl` | 出题阶段未通过确定性检查的样本 |
| `novelty_rejections.jsonl` | 启用新颖度过滤时，出题阶段被去重或判定为重复的候选及命中原因 |
| `batch_warnings.jsonl` | 批量响应出现遗漏、重复或未知 `sample_id` 时的诊断记录 |
| `audit_warnings.jsonl` | 非强制 GLM 抽检调用失败记录 |
| `report.json` | 通过率、人工复核原因、各供应商调用次数和 Token 汇总 |

`trace.jsonl` 会记录模型原始输出以便审计，可能含业务输入。真实项目中应先脱敏，并按数据治理要求设置保留期限。

## 配置入口

- 模型角色、并发、回修轮数和 GLM 抽检比例：`config/pipeline.yaml`
- 业务事实来源：`domain/ecommerce_after_sales/business_rules.md`
- 标签与决策枚举：`domain/ecommerce_after_sales/taxonomy.json`
- 输出契约：`domain/ecommerce_after_sales/output_schema.json`
- 审核标准：`domain/ecommerce_after_sales/quality_rubric.md`
- 场景分布：`domain/ecommerce_after_sales/scenario_plan.json`

答案生成、业务审核、答案修订和复审均使用微批处理。默认 DeepSeek 每批生成 6 个答案、每批修订 4 个答案，ChatGPT 每批审核或复审 4 个答案；模型必须按 `sample_id` 返回逐项结果。批次失败时系统自动二分重试，最终退化为单条调用。GLM 仍仅处理被确定性抽中的少量样本，格式失败默认重试一次。

候选新颖度过滤默认关闭（`novelty_enabled: false`）。开启后在出题阶段对候选做确定性去重：加载历史训练库并结合本轮已生成候选，用精确 key、结构 key（scenario|intent|rule_ids）和 2/3-gram 余弦相似度判断，被拒候选写入 `novelty_rejections.jsonl`，`report.json` 记录 `novelty_rejected` 与 `novelty_rejection_rate`。由于 novelty 拒绝会消耗出题尝试次数，开启时系统按 `novelty_expected_yield` 放大 `max_generation_attempts`；连续 `novelty_stall_batches` 个批次零新增会提前停止以省调用；若最终仍不足且缺口完全由 novelty 拒绝造成，则在 `novelty_allow_shortfall=true`（默认）时用已生成候选降级继续并在 `report.json` 的 `generation_shortfall` 记录，而非中断整个 run。该功能目前只有离线测试和 mock 抽检验证，未在真实付费 run 上端到端验证，启用前建议先用真实库跑小批次并检查拒绝率。

更多说明见 [架构文档](docs/ARCHITECTURE.md)、[数据契约](docs/DATA_CONTRACT.md) 和 [Agent 交接说明](docs/HANDOFF.md)。

## 简历表述边界

当前版本适合表述为：

> 构建基于 DeepSeek、ChatGPT 与 GLM 的多模型合成训练数据流水线，实现业务规则约束生成、异构模型审核、失败回修、低成本抽检、数据血缘记录和断点续跑。

在没有实际训练 Student 之前，不应写“完成 OPD 蒸馏”。完成后续 Student 训练与对比评测后，再把本项目描述为蒸馏系统的数据工程阶段。
