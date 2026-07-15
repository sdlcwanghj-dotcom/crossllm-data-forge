# Architecture

## Boundary

CrossLLM Data Forge is a data engine. It deliberately stops before model training. Its output can later feed SFT, preference optimization, or sequence-level distillation, but those processes belong to a separate training system.

## Components

| Module | Responsibility |
|---|---|
| `config.py` | Load YAML and `.env`; validate role/provider references |
| `domain.py` | Load the frozen domain pack and extract valid rule IDs |
| `clients.py` | Async OpenAI and OpenAI-compatible provider adapters |
| `prompts.py` | Role-specific prompts grounded in the domain pack |
| `validators.py` | Deterministic schema, enum, rule-ID, dedupe and sampling logic |
| `pipeline.py` | Orchestration, revision routing, exports and run metrics |
| `storage.py` | Append-only JSONL artifacts and atomic JSON reports |
| `cli.py` | Offline validation, environment check, run and report commands |

Provider-reported input and output token counts are captured in traces and aggregated by provider in `report.json`. Prices are intentionally not embedded because they vary by model, account and time.

## Provider routing

The role-to-provider mapping lives in `config/pipeline.yaml` and can change without code edits.

| Role | Default provider | Cost posture |
|---|---|---|
| `question_generator` | DeepSeek | Bulk, high temperature |
| `answer_writer` | DeepSeek | Primary target author and reviser |
| `business_reviewer` | ChatGPT | Independent grounded quality review |
| `naturalness_auditor` | GLM | Deterministic 2% sample only |

DeepSeek and GLM use `AsyncOpenAI` Chat Completions with configurable Base URLs. ChatGPT uses the OpenAI Responses API through a dedicated adapter. `strict_json_schema` remains an experimental Responses option and is disabled in production because the current relay returned upstream 502 errors for the project's nested schemas.

## Acceptance logic

A sample is accepted only when all conditions hold:

1. Candidate rule IDs and expected intent exist in the frozen domain pack.
2. The target answer passes JSON Schema, enum and rule-ID validation.
3. ChatGPT returns `decision=pass`.
4. Every review dimension meets `minimum_review_score`.
5. If selected for GLM audit, the naturalness result is `pass`.

`revise` allows DeepSeek to repair its answer up to `max_revision_rounds`. The repaired answer is reviewed again. If it passes, the original and repaired answers also become a preference pair. `reject`, exhausted revisions, malformed responses and unresolved errors go to `manual_review.jsonl`.

## Micro-batching

Initial answer generation, business review, answer revision and re-review share their domain context across small batches. `answer_batch_size` defaults to 6; `review_batch_size`, `revision_batch_size` and `rereview_batch_size` default to 4. Every batch item carries its original `sample_id`; missing, duplicate and unexpected IDs are never silently accepted.

If a batch call or batch response fails, the pipeline recursively splits that batch in half. A failing single-item batch falls back to the original single-sample path. GLM remains single-sample because its deterministic audit rate is only 2% by default and retries malformed responses once.

## Resume semantics

Run artifacts are append-only. Reusing a `run-id` reloads existing candidates and skips sample IDs already present in terminal files:

- `accepted.jsonl`
- `manual_review.jsonl`

A process interrupted between API calls may repeat the incomplete sample on restart. It will not duplicate a sample that already reached a terminal file.

## Failure policy

- Provider or JSON parsing failures are isolated per sample and routed to manual review.
- Candidate generation fails the run if it cannot reach the requested number of unique valid items within the configured attempt budget.
- GLM failures are warnings by default because GLM is quota-constrained. Set `require_glm: true` to make them blocking.
- Secrets are read only from environment variables and are never included in traces.
