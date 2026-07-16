# Agent Handoff

## 当前任务

CrossLLM Data Forge 是一个多模型合成训练数据生产和质量控制项目，当前只负责数据生成、审核、修订、抽检和导出，不训练 Student，也不应描述为已经完成 OPD 蒸馏。

当前工作重点是验证优化后的三模型生产流水线。不要直接扩大到数百或数千条；下一步应先用最终配置重新运行 30 条，并根据验收指标判断是否扩容。

## 项目位置

```text
D:\crossllm-data-forge
```

完整历史操作、失败实验、根因和回滚记录见 `docs/CHANGELOG.md`。遇到不确定情况先查该文件，不要重复已经证伪的实验。

## 当前模型分工

| Role | Provider | 当前行为 |
|---|---|---|
| `question_generator` | DeepSeek | 批量生成候选问题 |
| `answer_writer` | DeepSeek | 批量生成答案和批量修订 |
| `business_reviewer` | ChatGPT | 独立批量审核和批量复审 |
| `naturalness_auditor` | GLM | 对确定性抽中的约 2% 样本做自然度抽检 |

Claude 和 Anthropic 已从运行代码、配置和依赖中移除。不要恢复 Claude 路由，除非用户明确重新提出该需求。

## 当前稳定配置

配置入口：`config/pipeline.yaml`。

关键值：

```yaml
roles:
  question_generator:
    provider: deepseek
    temperature: 0.9
    max_tokens: 5000
  answer_writer:
    provider: deepseek
    temperature: 0.1
    max_tokens: 8000
  business_reviewer:
    provider: chatgpt
    max_tokens: 8000
    reasoning_effort: low
    verbosity: low
    strict_json_schema: false
  naturalness_auditor:
    provider: glm
    max_tokens: 800

pipeline:
  generation_batch_size: 8
  answer_batch_size: 6
  review_batch_size: 4
  revision_batch_size: 4
  rereview_batch_size: 4
  large_run_review_batch_size: 3
  concurrency: 4
  max_revision_rounds: 1
  minimum_review_score: 4
  glm_audit_rate: 0.02
  glm_format_retries: 1
  require_glm: false
  novelty_enabled: false
  novelty_library_path: data/library/production-final-4runs-20260715/accepted.jsonl
  novelty_recent_window: 500
  novelty_structure_policy: warn
  novelty_structure_run_warn_ratio: 0.15
  novelty_structure_run_critical_ratio: 0.25
  novelty_structure_recent_warn_ratio: 0.15
  novelty_structure_recent_critical_ratio: 0.20
  novelty_structure_min_observations: 20
  novelty_structure_cap_per_run: 2
  novelty_structure_cap_recent: 6
  novelty_similarity_reject: 0.97
  novelty_similarity_structure_reject: 0.94
  novelty_expected_yield: 0.5
  novelty_allow_shortfall: true
  novelty_stall_batches: 3
```

候选新颖度过滤默认关闭。开启后先执行精确重复和现有两级余弦相似度硬拒绝；默认 `novelty_structure_policy: warn` 将结构 key（scenario|intent|rule_ids）改为分布监控，不再因 2/6 cap 拒绝。单批预期占比和“实际载入历史 + 本批”合并占比分别按 0.15/0.25 与 0.15/0.20 产生 warning/critical，后者至少需要 20 个观察值。告警写入 `novelty_warnings.jsonl` 并汇总到 `report.json`，不会写入拒绝文件或人工队列，也不会改变候选的 novelty 接受状态。紧急回滚时将策略设为 `legacy_reject`，此时仅使用已废弃的 `novelty_structure_cap_per_run` 和 `novelty_structure_cap_recent` 恢复旧 2/6 硬拒绝；无需修改历史 JSONL。

离线回放 `production-final-4runs-20260715` 的 179 条历史库与 `production-final-100-20260715-03` 的 95 条 accepted：保留 81 条，14 条仍由未改动的相似度逻辑拒绝（13 条 `similarity_structure_reject`、1 条 `similarity_reject`），结构硬拒绝为 0，共产生 6 条结构告警。此回放未调用任何付费 API。

novelty 拒绝不增加候选，但仍消耗一次生成尝试，因此开启 novelty 时需要更大的尝试预算，否则真实规模的 run 会耗光 attempts 抛错、且 resume 会反复撞同一堵墙形成死锁。为此有三个配套参数：`novelty_expected_yield`（按预期产出率放大 `max_generation_attempts`）、`novelty_stall_batches`（连续这么多批 0 新增就早停，避免在已饱和的新颖空间里空烧付费调用）、`novelty_allow_shortfall`（短缺完全由 novelty 拒绝解释时降级：用已生成候选继续，并在 `report.json` 写入 `generation_shortfall`，而不是抛错；非 novelty 主因的短缺仍会硬失败）。设 `novelty_allow_shortfall=false` 可恢复旧的硬失败行为。

为降低 API 调用次数（同等 token 下调用越多越贵），修订与复审项现在跨整个处理块池化再分批（`_process_chunk` 分阶段执行），而不是在每个小的父批内分批，使 `revision_batch_size`/`rereview_batch_size` 能真正填满。所有路由/校验/二分/兜底判定不变，只是分批边界从父批移到了处理块。`large_run_review_batch_size`（默认 3）控制 `count>30` 时 reviewer 的审核/复审批大小；根因分析（见 CHANGELOG `production-final-100-20260715-01`）证明当初 100 条空 JSON 故障的病根是并发而非批大小，因此大 run 的 reviewer 并发仍锁定为 1，只放开批大小。`perf-pooling-50-20260715` 验证：批 3 未重现空响应（`reviewer_empty_response_errors=0`），修订/复审调用从 16/16 降到 6/3。

`.env` 是否已配置完成取决于当前机器的本地状态，不应从仓库文档直接推断。不要输出、记录或改写其中的密钥；环境变量只应通过 `check-env` 检查是否存在。

最近一次稳定 reviewer 验证使用的是 `gpt-5.5`，但实际运行时模型 ID 以本机 `OPENAI_MODEL` 为准。DeepSeek 和 GLM 使用 OpenAI-compatible Chat Completions；ChatGPT 使用 Responses API。

## 当前流水线

1. DeepSeek 按 `generation_batch_size` 生成候选问题。
2. 本地执行去重、规则 ID、意图和敏感数据校验。
3. DeepSeek 每批 6 条生成标准答案。
4. 本地执行 JSON Schema、枚举、规则 ID、意图一致性和缺失信息一致性校验。
5. ChatGPT 每批 4 条执行独立业务审核。
6. `revise` 样本由 DeepSeek 每批 4 条修订，再由 ChatGPT 每批 4 条复审。
7. 批量响应必须原样返回 `sample_id`。遗漏、重复或未知 ID 不会被静默接受。
8. 批次失败时递归二分；单条批次仍失败时退回原单样本路径。
9. 通过业务审核的样本按稳定哈希抽取约 2% 交给 GLM；格式失败最多重试一次。
10. 通过样本写入 `accepted.jsonl`，修订前后答案写入 `preference_pairs.jsonl`，未通过样本写入 `manual_review.jsonl`。

## 当前验证状态

离线状态：

```text
18 tests passed
Ruff checks passed
```

`check-env` 需要结合本机 `.env` 单独执行，不属于版本库保证通过的离线断言。

最近一次稳定端到端运行：

```text
run-id: production-final-100-20260715-05
generated: 100
accepted: 96
manual_review: 4
initial pass: 72
revision attempted: 26
revision succeeded: 24
```

对应报告：`data/runs/production-final-100-20260715-05/report.json`。

离线与本地验证现状：

- `ruff check src tests` 通过
- `pytest -q --basetemp .test-tmp-*` 当前为 23 通过
- `check-env` 在当前机器上返回 ready
- `production-final-30-20260714-01` 与 `production-final-30-20260714-02` 均自然命中过 GLM 审计并返回 `pass`
- `production-final-30-20260714-03` 因确定性 2% 抽样未命中 GLM，因此没有 `naturalness_audit` 调用，也没有 `audit_warnings.jsonl`
- `production-final-100-20260715-05` 在 100 条规模下完成 96/100 accepted，且 `technical_errors=0`、`reviewer_empty_response_errors=0`

## 重要历史结果

### 可参考基线

`production-test-30-20260714`：

```text
generated: 30
accepted: 24
manual_review: 6
acceptance_rate: 80%
preference_pairs: 6
```

这轮证明初始答案/审核微批可用，但当时修订和复审仍主要逐条执行，且 GLM 上限尚未最终调整。

### 当前生产参考

`production-final-30-20260714-01`：

```text
accepted: 27/30
manual_review: 3
acceptance_rate: 90%
revision_success_rate: 90%
technical_errors: 0
```

这轮证明 GLM 上限修复后的 30 条生产配置已经达标，但仍有少量问题在 reviewer 阶段才暴露。

`production-final-30-20260714-02`：

```text
accepted: 26/30
manual_review: 4
acceptance_rate: 86.67%
revision_success_rate: 100%
technical_errors: 0
```

这轮证明新增的确定性校验成功把问题前移到 `deterministic_validation`，但生成侧仍会产出少量不合规答案。

`production-final-30-20260714-03`：

```text
accepted: 30/30
manual_review: 0
acceptance_rate: 100%
revision_success_rate: 100%
technical_errors: 0
```

这轮验证了最新提示词与前置校验组合已经达到当前最优运行状态。

`production-final-100-20260715-05`：

```text
accepted: 96/100
manual_review: 4
acceptance_rate: 96%
revision_success_rate: 92.31%
technical_errors: 0
reviewer_empty_response_errors: 0
```

这轮验证了大批量分段生产、reviewer 空响应重试与多 JSON 候选兜底后的 100 条本地生产能力已经可用。

### 不可作为生产依据的失败实验

`production-test-30-optimized-20260714` 使用 `gpt-5.4`：

```text
accepted: 23/30
technical_errors: 14
ChatGPT calls: 35
```

`gpt-5.4` 多次消耗推理 Token 后返回空 `output_text`，递归拆分只放大了成本。不要将 reviewer 改回 `gpt-5.4`，除非中转站行为发生变化并重新验证。

`smoke-8-strict-schema-20260714`：

```text
accepted: 0/8
technical_errors: 21
```

简单 JSON Schema 探针成功，但项目的嵌套 Pydantic Schema 导致中转站连续 HTTP 502。`strict_json_schema` 已保留为实验开关但生产默认关闭，不要直接打开。

## 新窗口接手后的第一步

先执行只读/离线检查：

```powershell
cd D:\crossllm-data-forge
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m pytest -q --basetemp .test-tmp-handoff
```

如果当前机器已经填写 `.env`，再补做本地环境变量检查：

```powershell
.\.venv\Scripts\python.exe -m crossllm_data_forge check-env
```

测试结束后可删除 `.test-tmp-handoff`。不要删除正式 `tests/`、`data/runs/` 或 `.venv`。

确认离线检查通过后，下一项生产任务是使用全新的 run ID 运行 30 条：

```powershell
.\.venv\Scripts\python.exe -m crossllm_data_forge run --count 30 --run-id production-final-30-<date-or-sequence>
```

这是付费外部调用。运行前应确认用户仍授权产生费用；运行中不要并发启动第二个相同 run ID。

## 下一轮验收标准

建议同时满足：

```text
acceptance_rate >= 85%
revision_success_rate >= 70%
technical_error_rate < 1%
没有递归拆分风暴
GLM 至少自然命中一次并返回符合 pass|awkward|invalid 的结果
平均 Token 不高于旧 30 条基线
```

如果 30 条未达标，先分析 `report.json`、`trace.jsonl`、`manual_review.jsonl` 和 `audit_warnings.jsonl`，不要立即扩大样本量。

## 已知风险

- 同一个 run ID 不支持多个进程并发执行，可能重复追加终态记录。
- Resume 会复用 terminal sample，但 manifest 的配置一致性保护仍不完整。
- `trace.jsonl` 保存原始模型响应，可能包含业务数据；正式项目需要脱敏和保留期策略。
- DeepSeek/GLM 的 OpenAI-compatible 能力不应假定与 OpenAI 官方完全一致。
- GLM 为非强制抽检；`require_glm=false` 时最终失败会进入 `audit_warnings.jsonl`，不会阻止样本 accepted。
- 当前报告中的技术错误按 trace 尝试计数，已恢复的重试也可能被计入，需要结合终态文件判断影响。

## 数据与日志

每个运行位于 `data/runs/<run-id>/`。重点文件：

- `manifest.json`: 运行配置快照。
- `trace.jsonl`: 每次外部调用、operation、批量 sample IDs、Token、延迟和错误。
- `accepted.jsonl`: canonical accepted 样本。
- `manual_review.jsonl`: 业务或技术失败样本。
- `batch_warnings.jsonl`: 批量响应出现遗漏、重复或未知 `sample_id` 时的诊断记录。
- `novelty_rejections.jsonl`: 启用新颖度过滤时被去重/相似度拒绝的候选及匹配来源（仅 `novelty_enabled=true` 时生成）。
- `novelty_warnings.jsonl`: 结构分布 warning/critical；不改变候选状态，按 `sample_id + warning_code` 保证 resume 幂等。
- `audit_warnings.jsonl`: 非强制 GLM 最终失败。
- `preference_pairs.jsonl`: 修订前后的 chosen/rejected 对。
- `sft_train.jsonl`: SFT messages 导出。
- `report.json`: 接受率、修订率、调用数和 Token 汇总。

本地留存训练库快照：

- `data/library/production-final-3runs-20260715/accepted.jsonl`: 聚合后的 83 条 canonical accepted 样本。
- `data/library/production-final-3runs-20260715/sft_train.jsonl`: 聚合后的 83 条 SFT 训练样本。
- `data/library/production-final-3runs-20260715/preference_pairs.jsonl`: 聚合后的 16 条偏好对。
- `data/library/production-final-3runs-20260715/manifest.json`: 记录来源 run IDs、文件计数和保留策略。
- 该快照是从三轮 `production-final-30-20260714-01/02/03` 成功样本复制聚合得到；原始 `data/runs/*` 证据目录保持不变。

当前推荐使用的最新训练库快照：

- `data/library/production-final-4runs-20260715/accepted.jsonl`: 聚合后的 179 条 canonical accepted 样本。
- `data/library/production-final-4runs-20260715/sft_train.jsonl`: 聚合后的 179 条 SFT 训练样本。
- `data/library/production-final-4runs-20260715/preference_pairs.jsonl`: 聚合后的 39 条偏好对。
- `data/library/production-final-4runs-20260715/manifest.json`: 记录来源 run IDs、文件计数、被 supersede 的旧快照和保留策略。
- 该快照在旧的 `production-final-3runs-20260715` 基础上加入了 `production-final-100-20260715-05` 的 96 条 accepted 成功样本；原始 `data/runs/*` 证据目录保持不变。

长期变更和试验记录：`docs/CHANGELOG.md`。

## 不要做的事

- 不要把项目描述成已经训练或蒸馏 Student。
- 不要重新启用 Claude 或 `gpt-5.4` 而不做新的明确验证。
- 不要开启 `strict_json_schema` 作为生产默认值。
- 不要在没有用户授权的情况下运行付费 smoke/production 请求。
- 不要记录、打印或提交 `.env` 中的密钥。
- 不要把 `manual_review.jsonl` 中的样本静默转为 accepted。
- 不要删除已有 `data/runs`；失败运行同样是诊断证据。
