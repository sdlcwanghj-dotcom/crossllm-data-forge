# Agent Working Agreement

## Project scope

This repository generates and validates synthetic training data through online LLM APIs. It does not train a student model and must not be described as a completed distillation pipeline.

## Read first

1. `README.md`
2. `docs/ARCHITECTURE.md`
3. `docs/DATA_CONTRACT.md`
4. `docs/HANDOFF.md`
5. `config/pipeline.yaml`

## Invariants

- Business rules under `domain/` are the only source of truth for generated answers.
- Provider credentials and model IDs come from `.env`; never hard-code or log API keys.
- GLM is quota-constrained. Keep it out of bulk generation and preserve the low sampling rate.
- A sample enters `accepted.jsonl` only after deterministic validation and ChatGPT review.
- A failed optional GLM call is logged but does not fail a sample unless `require_glm: true`.
- Preserve JSONL append-only run artifacts and same-run resume behavior.
- Do not silently turn manual-review samples into accepted training data.
- Prompts should request concise evidence summaries, not hidden chain-of-thought.

## Commands

```powershell
python -m pip install -e ".[dev]"
crossllm-data-forge validate-domain
crossllm-data-forge check-env
pytest
```

No test requires API credentials. Do not run a paid API smoke test without the user's populated `.env` and explicit intent to spend quota.

## Extension points

- Add providers in `clients.py` and declare them in `config/pipeline.yaml`.
- Add a domain by copying the five-file contract under `domain/<name>/`.
- Add pipeline stages in `pipeline.py`; every external call must append a trace record.
- Add deterministic rules in `validators.py` before using another LLM judge.

## Current handoff state

Version `0.1.0` implements question generation, answer writing, independent review, one revision round, deterministic GLM sampling, SFT/preference exports, manual queues, run reports, and offline tests. API compatibility still needs a real credentialed smoke test after the user fills `.env`.

