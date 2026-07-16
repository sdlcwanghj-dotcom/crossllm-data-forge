# Change Log

## 2026-07-16

### Soft structure novelty monitoring (branch: feat/soft-structure-novelty)

- Replaced structure-key hard caps with projected distribution monitoring under the default `novelty_structure_policy: warn`. Exact duplicate and both existing similarity decisions remain hard rejections and run before structure monitoring.
- Added per-run warning/critical ratios (0.15/0.25), combined loaded-history-plus-run ratios (0.15/0.20), and a 20-observation minimum. The combined denominator uses the number of history records actually loaded, not the configured 500-record window.
- Added structured `NoveltyDecision.warnings`, append-only `novelty_warnings.jsonl`, report counts/severity/code/top-structure summaries, and resume idempotency by `sample_id + warning_code`. Structure warnings do not enter generation rejection or manual-review artifacts and do not change novelty acceptance.
- Preserved `legacy_reject` as an emergency rollback mode using the deprecated `novelty_structure_cap_per_run` and `novelty_structure_cap_recent` settings. Existing JSONL artifacts and the retained 179-sample library require no rewrite for rollback.
- Offline replayed the 179-record retained library plus all 95 accepted candidates from `production-final-100-20260715-03` without API calls. The unchanged similarity logic retained 81 candidates and rejected 14 (13 structure-scoped similarity, 1 global similarity); structure hard rejections were 0 and 6 non-blocking structure warnings were produced.

## 2026-07-15

### LLM call-count reduction (branch: feature/reduce-llm-call-count)

- Goal: cut paid LLM call count for financial efficiency. Same token volume costs more when split across more calls, and the 50-sample baseline (`novelty-real-50-20260715`) spent ~72% of its calls on the review/revision/re-review stages, with revision and re-review running at ~1 item/call.
- Root-caused the empty-`gpt-5.5` failure from `production-final-100-20260715-01` (251 reviewer errors) before touching batch sizes. Trace evidence: every empty response consumed real output tokens (min 818, p50 1490) with p50 latency ~200s at concurrency 4, and errors occurred at every batch size down to single items (batch-size distribution `{4:17, 2:47, 1:95, 0:92}`). Conclusion: the failure is driven by reviewer **concurrency**, not batch size — recursive bisection cannot repair it and only amplifies cost.
- Tier 1 (structural, offline-testable): restructured `_process_pending_candidates` into phased pooling. Renamed `_process_candidate_batch`/`_review_candidate_batch`/`_revision_candidate_batch`/`_rereview_candidate_batch` to `_answer_stage`/`_review_stage`/`_revision_stage`/`_rereview_stage`; each now returns the items needing the next stage instead of triggering it inline, and `_process_chunk` pools those items across the whole processing chunk before batching. This lets `revision_batch_size` and `rereview_batch_size` actually fill up. Every routing/validation/bisection/fallback decision is unchanged; only the batching boundary moved from the parent batch to the chunk.
- Tier 2 (config): added `large_run_review_batch_size` (default 3) so the >30-sample reviewer batch size is a dial separate from the concurrency=1 safety lock, which stays fixed. Applied to both review and re-review. Mirrored in `config/pipeline.yaml`.
- Validation (`perf-pooling-50-20260715`, committed defaults): revision_batch 16→6, rereview_batch 16→3, review_batch 27→15, ChatGPT calls 43→27, avg tokens/generated 4204→3439, `acceptance_rate=0.96`, `revision_success_rate=1.0`. Critically, `reviewer_empty_response_errors=0` and zero `business_reviewer` errors — batch size 3 did not reintroduce the empty-JSON failure, confirming the concurrency root cause. The run's 20 technical errors were all `answer_writer` (DeepSeek) `APIConnectionError`s during a transient connectivity window, not reviewer or batch-size failures; the bisection fallback self-healed them (48/50 accepted).
- Offline verification: 32 tests and Ruff checks pass. Updated `test_large_run_throttles_reviewer_batch_size` and `test_large_run_processes_candidates_in_segments` for the renamed phased entry points.

### Candidate novelty filtering (branch: feature/crossllm-novelty-filter)

- Added a deterministic candidate novelty/dedupe filter so generation can reject near-duplicate questions against both the current run and a historical training-library snapshot, reducing paraphrase redundancy before any paid answer/review calls.
- Added `src/crossllm_data_forge/novelty.py` with `NoveltyIndex`, which combines an exact key (`scenario|normalized_user_input`), a structure key (`scenario|expected_intent|sorted_rule_ids`) and 2/3-gram cosine similarity over a scenario/intent/rules/difficulty/risk/user-input feature string.
- Implemented five rejection reasons: `exact_duplicate`, `structure_cap_per_run`, `structure_cap_recent`, `similarity_reject` and `similarity_structure_reject`. The structure-scoped similarity threshold is lower than the global one so same-structure paraphrases are pruned more aggressively.
- The index loads the recent window of a historical library (`accepted.jsonl`), seeds already-generated current-run candidates on resume, and records each accepted candidate as it is generated so intra-run duplicates are caught.
- Wired the filter into `generate_candidates` in `src/crossllm_data_forge/pipeline.py`: rejected candidates are written to a new `novelty_rejections.jsonl` artifact with the matched sample, similarity score and both keys, and are skipped without consuming the generation attempt budget's downstream stages.
- Added report metrics `novelty_rejected`, `novelty_rejection_by_reason` and `novelty_rejection_rate`.
- Added seven `PipelineOptions` fields in `src/crossllm_data_forge/config.py`: `novelty_enabled` (default `false`), `novelty_library_path`, `novelty_recent_window` (default 500), `novelty_structure_cap_per_run` (default 2), `novelty_structure_cap_recent` (default 6), `novelty_similarity_reject` (default 0.97) and `novelty_similarity_structure_reject` (default 0.94), and mirrored them in `config/pipeline.yaml` with novelty disabled by default.
- Added `tests/test_novelty.py` covering exact/structure/similarity rejection paths, library loading and current-run seeding. Offline verification now passes 27 tests and Ruff checks.
- Validated the logic on two mock smoke runs with `glm_audit_rate=0` and no real token spend: `novelty-smoke-20260715-01` and `novelty-smoke-20260715-02`. The second run used a lowered `0.82` similarity threshold against a mock library and correctly rejected one candidate at cosine similarity `0.9734` via `similarity_reject`.
- Status: the feature is implemented, offline-tested and mock-validated only. It has not yet run end-to-end against a real paid production batch, and it remains disabled by default (`novelty_enabled: false`) pending that validation.

### First real paid novelty end-to-end run (branch: feature/crossllm-novelty-filter)

- Analyzed the historical library (`data/library/production-final-4runs-20260715/accepted.jsonl`, 179 samples) before spending: it covers only 6 scenarios and is highly concentrated, with 8 structure keys already at >=6 samples (top key `normal_single_rule|return_request|RETURN_07` alone has 24). Running the aggressive defaults (`structure_cap_per_run=2`, `structure_cap_recent=6`) would have mass-rejected against these saturated keys and mostly exercised the shortfall/degrade path rather than the filter's normal behaviour.
- Ran a real paid 50-sample run `novelty-real-50-20260715` with novelty enabled and relaxed caps (`novelty_structure_cap_per_run=5`, `novelty_structure_cap_recent=20`, `novelty_recent_window=500`, similarity thresholds at defaults 0.97/0.94). Overrides were applied in memory via a throwaway driver so `config/pipeline.yaml` stayed committed with novelty disabled; the driver was deleted after the run.
- Result: 50 candidates kept, 48 accepted, 2 to manual review (both `business_review`), 16 preference pairs. `acceptance_rate=0.96`, `revision_success_rate=0.8889` (16/18), `initial_pass_rate=0.64`, `generation_shortfall=null`.
- Novelty behaviour confirmed on real data: 17 rejections across all four active reason paths — `structure_cap_recent=10`, `similarity_structure_reject=4`, `similarity_reject=1`, `structure_cap_per_run=2` — for a `novelty_rejection_rate` of 0.2537. The `structure_cap_recent` hits line up with the pre-run library concentration analysis (chiefly the `RETURN_07` key).
- Confirmed the #2 dedupe fix on a real run: `novelty_rejections.jsonl` had 17 lines, all with distinct `sample_id`s (no double-logging).
- GLM naturally sampled 2 audits, both returning a valid `{"label":"pass"}` payload. One transient reviewer `ValidationError` (`review_batch`) occurred and was recovered by the existing bisection/retry path (`reviewer_empty_response_errors=0`); `technical_error_rate=0.0122` reflects that single self-healed attempt.
- `average_tokens_per_generated` was 4204, higher than the older 30-sample ~2874 baseline, driven by this batch's lower `initial_pass_rate` (0.64) causing 18 revisions plus 16 re-reviews; this is a property of the generated batch, not of the novelty filter (which only prunes at the generation stage). Token totals: DeepSeek 120,215; ChatGPT 89,170; GLM 804.
- Conclusion: the novelty filter and its budget/degrade/dedupe hardening work end-to-end against real paid providers. Evidence retained under `data/runs/novelty-real-50-20260715/`. The committed default remains `novelty_enabled: false`; enabling it in production still needs cap tuning against the target library's structure-key concentration.

### Novelty generation-budget hardening (branch: feature/crossllm-novelty-filter)

- Root-caused a latent failure in the novelty filter: novelty rejections do not add to the candidate pool but still consume a generation attempt, while `max_generation_attempts` was only `estimated_batches + 2`. Combined with the aggressive default caps, an enabled novelty run could exhaust its attempt budget and raise `RuntimeError`, and because rejected candidates are never persisted to `candidates.jsonl`, every resume re-hit the same wall and dead-locked the run.
- Lever A: `_configure_run_limits` now scales the generation attempt budget by `novelty_expected_yield` when novelty is enabled, so a run genuinely retries enough before giving up. Runs with novelty disabled keep the previous `estimated_batches + 2` budget unchanged.
- Lever B: added stall detection in `generate_candidates` so consecutive batches that add zero accepted candidates stop generation after `novelty_stall_batches` instead of burning paid generation calls against a saturated novel space.
- Lever C: when the shortfall is fully explained by novelty rejections and `novelty_allow_shortfall` is true, the run now degrades gracefully — it proceeds with the candidates already produced and records a `generation_shortfall` object in `report.json` — instead of raising. Shortfalls that are not novelty-dominant (for example provider flakiness or mass deterministic-validation failures) still raise loudly. Setting `novelty_allow_shortfall=false` restores the hard-fail behavior.
- Added three `PipelineOptions` fields (mirrored in `config/pipeline.yaml`): `novelty_expected_yield` (default 0.5), `novelty_allow_shortfall` (default true) and `novelty_stall_batches` (default 3).
- Added `generation_shortfall` to `report.json` (null on complete runs).
- Added regression tests for all three levers: attempt-budget inflation, graceful degradation on novelty saturation, and the hard-fail path when shortfall is disallowed. Offline verification now passes 30 tests and Ruff checks.

### Resume-idempotent novelty rejection logging (branch: feature/crossllm-novelty-filter)

- Root-caused a diagnostic-accuracy defect: `novelty_rejections.jsonl` was never read back at the start of `generate_candidates`, so a candidate rejected in an earlier session (on resume) or repeated by the generator within a single run was appended again on every encounter. This inflated the `novelty_rejected`, `novelty_rejection_by_reason` and `novelty_rejection_rate` report metrics. Data products (`accepted.jsonl`, `sft_train.jsonl`, `preference_pairs.jsonl`) were never affected because they dedupe by `sample_id`. The graceful-degradation change above made this more visible, since a novelty-saturated run now completes and can be resumed instead of hard-failing.
- Fix: `generate_candidates` now loads the set of already-logged rejection `sample_id`s once at start and appends a rejection line at most once per `sample_id`, mirroring the existing `by_id` dedupe for `candidates.jsonl` and preserving append-only artifact semantics (no file rewrite).
- Kept the in-session rejection counter counting every rejection event (renamed `novelty_rejection_events`) so the stall (lever B) and shortfall-dominance (lever C) decisions still see the true novelty pressure; only the persisted log and the metrics derived from it are deduplicated. The `generation_shortfall` object now reports `novelty_rejection_events` instead of the former `novelty_rejected_this_run`.
- Added a regression test that runs a novelty-saturated run to a shortfall, then resumes the same run-id and asserts the on-disk rejection line count and `novelty_rejected` metric stay at 1. Offline verification now passes 31 tests and Ruff checks.

### Novelty similarity micro-optimization and dead-code cleanup (branch: feature/crossllm-novelty-filter)

- `cosine_similarity` in `src/crossllm_data_forge/novelty.py` recomputed the candidate (left) vector norm on every record comparison inside `NoveltyIndex.evaluate`, even though that vector is fixed across the whole record loop. Library records already carried a precomputed `vector_norm`; the candidate side did not, an asymmetry that also wasted CPU proportional to `records × candidates`.
- Added a symmetric optional `left_norm` parameter to `cosine_similarity` (matching the existing `right_norm`) and precompute the candidate norm once per `evaluate` call, reusing it across the record loop. This is a pure performance/consistency change with no effect on similarity values or rejection decisions; it only matters at very large `novelty_recent_window` and run sizes but removes the norm asymmetry now.
- Removed the unused `NoveltyIndex.disabled()` classmethod (dead code — the pipeline handles the disabled case with its own `None` branch).
- Added a regression test asserting the precomputed-norm path returns the same similarity as the recomputed path. Offline verification now passes 32 tests and Ruff checks.

### 100-sample production validation and stabilization

- Ran `production-final-100-20260715-01` to test whether the 30-sample stable configuration scaled to a 100-sample local production run.
- The first 100-sample run generated 100 candidates but accepted only 8, routed 92 to manual review and recorded 251 technical errors.
- Root cause analysis showed the dominant failure was the ChatGPT `business_reviewer` returning empty JSON outputs at scale, which triggered recursive batch splitting without producing valid review records.
- Added reviewer-specific retry handling for empty JSON responses so a transient empty reviewer payload is retried before the sample is marked as a technical failure.
- Added reviewer throttling for larger runs so reviewer batch size and reviewer concurrency are reduced automatically once the run size exceeds the small-batch range validated earlier.
- Added a larger effective generation-attempt budget for large runs so a single unstable stage does not prematurely exhaust the overall attempt counter.
- Added reviewer metrics to `report.json`: `reviewer_retry_count`, `reviewer_empty_response_errors` and `reviewer_success_after_retry_count`.
- Added offline regression coverage for reviewer retry handling and large-run reviewer throttling.

### Segmented large-run processing

- Added segmented processing for larger production runs so candidate groups are processed in smaller chunks instead of pushing the whole 100-sample workload through the pipeline at once.
- Set the effective large-run processing chunk size to 20 samples per segment.
- Reduced the effective reviewer batch size to 2 and reviewer concurrency to 1 during these larger segmented runs.
- Preserved append-only run artifacts and same-run resume semantics while changing only the orchestration strategy.
- Added offline regression tests covering segmented large-run execution and the revised throttling path.

### Multi-JSON parsing fix

- Ran a later 100-sample attempt and observed candidate-generation failures caused by provider outputs that contained multiple concatenated JSON values in one response.
- Root cause analysis showed the previous parser selected only the last complete JSON value, which could be a schema-mismatched fragment rather than the intended payload.
- Added `extract_json_candidates` in `src/crossllm_data_forge/json_tools.py` to enumerate complete JSON candidates from a response.
- Updated the pipeline JSON call path to validate extracted candidates against the target schema and select the schema-matching payload instead of blindly taking the last JSON object.
- Added regression coverage for multi-JSON extraction and schema-aware candidate selection.

### 100-sample run results

- `production-final-100-20260715-03` validated the reviewer retry, throttling and segmentation changes: 95/100 accepted, 5 manual-review items and 7 technical errors.
- `production-final-100-20260715-04` exposed the concatenated multi-JSON candidate-generation parsing failure that led to the schema-aware parser fix.
- `production-final-100-20260715-05` is the latest stable 100-sample local production run.
- The final stable 100-sample run generated 100 candidates, accepted 96, routed 4 to manual review and recorded 0 technical errors.
- The final stable 100-sample run also recorded `reviewer_retry_count=0`, `reviewer_empty_response_errors=0` and `revision_success_rate=92.31%`.
- Conclusion: after reviewer stabilization, segmented orchestration and schema-aware JSON candidate selection, the current local production configuration scales from the stable 30-sample profile to a usable 100-sample run.

### Local retained training-library refresh

- Aggregated the accepted outputs from `production-final-30-20260714-01`, `production-final-30-20260714-02`, `production-final-30-20260714-03` and `production-final-100-20260715-05` into `data/library/production-final-4runs-20260715/`.
- Preserved all original `data/runs/*` artifacts unchanged and kept the library snapshot as a copy-based retained training set rather than a replacement for run evidence.
- Wrote `accepted.jsonl` with 179 retained accepted samples and added `source_run_id` provenance on each record.
- Wrote `sft_train.jsonl` with 179 retained SFT training items and carried `source_run_id` into metadata.
- Wrote `preference_pairs.jsonl` with 39 retained preference pairs and carried `source_run_id` into metadata.
- Wrote `manifest.json` documenting the four source run IDs, the superseded `production-final-3runs-20260715` snapshot and the preserved source-run evidence policy.

### Verification state refresh

- Offline verification now passes 23 tests.
- The latest recommended local retained training-library snapshot is `data/library/production-final-4runs-20260715/`.
- The latest stable local production evidence is `data/runs/production-final-100-20260715-05/report.json`.

## 2026-07-14

### Complete session history

#### Initial repository review

- Performed a read-only review of the repository structure, source modules, domain contracts, documentation and offline tests.
- Identified that optional provider Base URLs were incorrectly treated as required environment variables even though the clients supported SDK defaults.
- Identified that failed provider calls were not appended to `trace.jsonl`, contrary to the repository's audit invariant.
- Identified resume/concurrency, raw-response retention and deterministic business-validation gaps as follow-up risks.
- Initially reported apparent Chinese encoding corruption based on terminal and Python output. The user confirmed the files render correctly in the intended editor/environment; that finding was withdrawn and no encoding conversion was applied.
- The first test attempt used the system temporary directory and hit a Windows `PermissionError`; subsequent tests used a workspace-local `--basetemp` directory and passed.

#### Initial reliability fixes

- Changed environment validation so API keys and model IDs remain required while Base URLs are optional.
- Changed `_call_json` to append both successful and failed provider calls, including status, latency, error type and error details.
- Added regression tests for optional Base URLs and failed-call tracing.
- Verified the initial fixes with 10 passing offline tests; the only remaining warning was the inaccessible pytest cache directory.

#### GLM connection setup

- Confirmed GLM does not require a vendor-specific SDK in this project because it uses the OpenAI-compatible client.
- Confirmed `https://open.bigmodel.cn/api/paas/v4` is the GLM Base URL and that `/chat/completions` is appended by the SDK.
- Kept GLM as a quota-aware deterministic 2% audit provider rather than a bulk generator.

#### Claude relay integration experiment

- Investigated a relay configuration based on `ANTHROPIC_BASE_URL` and `ANTHROPIC_AUTH_TOKEN`.
- Confirmed the installed Anthropic Python SDK accepts `auth_token`, then added temporary support for both API-key and auth-token authentication.
- Confirmed the local machine had Claude Code `2.1.161` and added a temporary `anthropic_cli` provider so Claude Code could select a default model when no API model ID was known.
- Later obtained the explicit relay model ID `claude-fable-5` and configured Claude Code to pass it with `--model`.
- Added safe in-memory mapping from the project's credential variable to `ANTHROPIC_AUTH_TOKEN` without printing or logging the secret.
- A minimal Claude Code relay request using `claude-fable-5` returned `OK`, proving the relay/model/authentication combination worked.
- The user then decided not to use Claude. Removed the Claude provider, Anthropic SDK dependency, Claude Code subprocess adapter, provider configuration and documentation references.
- Reassigned answer writing and revision to DeepSeek while keeping ChatGPT independent review and GLM auditing.
- Existing Claude credentials in `.env` were left untouched by code edits but became unused by the application.

#### First three-provider smoke tests

- The first external smoke attempt failed in the sandbox with `httpx.ConnectError`; reran external calls with approved network access.
- The first three-provider run generated candidates with DeepSeek but all reviewer calls failed because the configured OpenAI relay returned a raw string instead of a standard ChatCompletion object.
- Added compatibility for raw-string Chat Completions responses and a regression test.
- A subsequent probe revealed the raw string was actually the LibreChat HTML application because `OPENAI_BASE_URL` pointed at the site root.
- Corrected the OpenAI relay Base URL from the root URL to the `/v1` API prefix.
- The corrected Chat Completions endpoint recognized `gpt-5.5` but returned `message.content=null` after consuming completion tokens.
- Tested the Responses API on the same relay; it returned valid JSON and usage metadata.
- Added a dedicated `OpenAIResponsesClient` for the OpenAI provider while leaving DeepSeek and GLM on Chat Completions.
- Added Responses API regression coverage and retained raw-string compatibility for third-party Chat Completions relays.

#### JSON and reviewer stabilization

- A three-sample run with the Responses API accepted 1 sample, produced 1 preference pair and routed 2 samples to manual review.
- One failure was a DeepSeek revision using `approved` instead of the allowed `approve`; another was an empty reviewer response.
- Improved JSON extraction to find the last complete JSON value in output containing leading analysis or examples.
- Added configurable reviewer reasoning effort and verbosity.
- Tested `gpt-5.4` with `reasoning_effort=low` and `verbosity=low`; a minimal request returned valid JSON.
- An initial 900-token reviewer budget proved too small for real reviews because reasoning consumed the budget before final output; raised the reviewer output limit.
- A final one-sample `gpt-5.4` smoke run accepted 1/1 after the parser and output-limit fixes, but later larger runs showed the model/relay combination remained unstable.

#### Initial answer/review micro-batching

- Added answer batches and review batches with `sample_id` correlation and recursive bisection fallback.
- Added a two-sample offline test proving one answer call and one review call process both samples.
- Ran `smoke-20260714-microbatch-v1`: 4/4 samples were accepted with one question call, one answer-batch call and one review-batch call.
- The four-sample run reduced the expected call count from approximately 9 to 3 without batch fallback.
- Updated README and architecture documentation to describe micro-batching and fallback semantics.

#### Security and logging policy

- No API key, auth token or full credential value is written to this change log.
- Environment diagnostics only reported variable names and whether values were present.
- Raw provider responses remain in run traces under the existing repository policy; production retention and redaction remain a separate governance follow-up.

#### Test artifact cleanup

- Reviewed all project-root entries matching `.test*` before deletion.
- Confirmed 20 `.test-tmp-*` directories were pytest `--basetemp` artifacts rather than source tests or run data.
- Deleted all 20 `.test-tmp-*` directories and verified none remained.
- The first `.pytest_cache` deletion attempt was denied by its Windows ACL; retried with explicit approval for that exact validated project path.
- Deleted `.pytest_cache` successfully.
- Preserved the `tests/` source directory, `.venv`, domain files and all `data/runs` production artifacts.

#### Handoff documentation refresh

- Audited `docs/HANDOFF.md` against the current code, configuration, run artifacts and incident log.
- Replaced stale references to four providers, missing credentials and OpenAI Chat Completions-only routing.
- Added current three-provider roles, batching settings, stable model choice, final verification state and failed experiments that must not be repeated.
- Added exact new-window preflight commands, the next 30-sample production command, acceptance thresholds and files to inspect after failure.
- Added explicit warnings for paid calls, concurrent run IDs, trace data retention, optional GLM behavior and unused Claude history.
- Updated `docs/ARCHITECTURE.md` to describe ChatGPT Responses API routing and the disabled strict-schema experiment.

### Provider and reliability changes

- Removed Claude and Anthropic runtime dependencies from the production pipeline.
- Assigned DeepSeek to question generation, answer writing and answer revision.
- Kept ChatGPT as the independent business reviewer and GLM as the sampled naturalness auditor.
- Made provider Base URLs optional during environment validation.
- Added success/error status, error type and response diagnostics to provider traces.
- Added support for relay endpoints that return a raw string from Chat Completions.
- Changed the OpenAI provider to the Responses API while keeping DeepSeek and GLM on Chat Completions.
- Corrected the configured OpenAI relay Base URL to include `/v1`.
- Added configurable OpenAI reasoning effort and verbosity; production review uses `low`/`low`.
- Changed the configured reviewer model to `gpt-5.4` and verified it through the Responses API.

### Parsing and batching changes

- Improved JSON extraction to select the last complete JSON value from responses containing leading analysis text.
- Added micro-batched answer generation with a default batch size of 6.
- Added micro-batched initial business review with a default batch size of 4.
- Added `sample_id` correlation, duplicate/missing/unknown ID handling and batch warning artifacts.
- Added recursive batch bisection with single-sample fallback.
- Added batch metadata to trace records.

### Verification

- `smoke-20260714-microbatch-v1`: 4/4 accepted with one batched answer call and one batched review call.
- `production-test-30-20260714`: 24/30 accepted, 6 manual-review items, 6 preference pairs.
- The 30-sample run used 55,539 DeepSeek tokens, 46,610 ChatGPT tokens and 728 GLM tokens.
- The latest offline suite before the next optimization stage passed 14 tests and Ruff checks.

### In progress

- Server-side structured output compatibility testing for third-party endpoints.

### Production optimization follow-up

- Added revision batches and re-review batches, both defaulting to 4 items.
- Added recursive bisection and single-sample fallback to revision and re-review batches.
- Reduced the DeepSeek answer-writer temperature from 0.2 to 0.1.
- Added answer and revision self-check lists for decisions, missing information, privacy and rule coverage.
- Added candidate-specific deterministic checks for intent consistency, duplicate fields and missing-information decision consistency.
- Added one GLM retry for malformed or invalid JSON audit responses.
- Added trace operation names for generation, review, revision, re-review and audit calls.
- Added report metrics for initial pass rate, revision attempts/successes, batch/single calls, technical errors and average tokens.
- Added offline tests proving two samples use one revision batch and one re-review batch.
- Offline verification now passes 16 tests and Ruff checks.
- `production-test-30-optimized-20260714` exposed unstable empty `gpt-5.4` outputs: 14 technical errors, 23/30 accepted and 35 ChatGPT calls after batch bisection.
- Confirmed that the relay supports Responses API strict JSON Schema output with `gpt-5.4`.
- Added automatic Pydantic JSON Schema forwarding for the OpenAI Responses provider.
- Kept DeepSeek and GLM on prompt-driven JSON plus local validation to preserve third-party compatibility.
- Re-ran the 16-test offline suite and Ruff successfully after strict structured output integration.
- `smoke-8-strict-schema-20260714` failed because the relay returned 21 upstream 502 errors for complex review schemas, including recursively split single-item requests.
- Gated strict JSON Schema behind `strict_json_schema` and disabled it for production.
- Restored the reviewer model to `gpt-5.5` after `gpt-5.4` produced frequent empty outputs and upstream failures.
- Retained batch revision/re-review, deterministic validation, GLM retries and expanded reporting.
- `smoke-8-batch-revision-gpt55-20260714`: 8/8 accepted, 4/4 revisions succeeded, no single-sample answer/review fallback.
- The stable 8-sample run used 5 DeepSeek calls and 5 ChatGPT calls; revision and re-review each used 2 batch calls.
- Diagnosed two GLM audit failures as output-budget exhaustion at exactly 240 tokens with empty final content.
- Increased the GLM naturalness-audit output limit from 240 to 800 tokens while preserving the 2% audit rate and one retry.
- Verified GLM produces a final JSON response at the new limit; the minimal probe used 321 output tokens.
- Final offline verification passes 16 tests and Ruff checks.

### Operations, incidents and conclusions

#### Successful baseline production run

- Ran `production-test-30-20260714` with the initial micro-batch implementation.
- Generated 30 candidates, accepted 24, routed 6 to manual review and produced 6 preference pairs.
- Final acceptance rate was 80%; the initial pass rate was 60% and 6 of 12 revisions succeeded.
- Used 55,539 DeepSeek tokens, 46,610 ChatGPT tokens and 728 GLM tokens.
- Initial answer and review batching completed without batch parsing failures or single-item fallback.
- Manual-review reasons were business-quality issues such as privacy minimization, missing rules, incomplete information and premature eligibility decisions.

#### Revision-batching optimization experiment

- Added batch revision and batch re-review to reduce the 12 individual revision and 12 individual re-review calls observed in the baseline run.
- Added deterministic candidate/answer consistency checks, stronger answer self-check prompts and expanded report metrics.
- Ran `production-test-30-optimized-20260714` while the reviewer was configured as `gpt-5.4`.
- The run accepted 23/30 samples, produced 11 preference pairs and recorded a 73.33% revision success rate.
- It also produced 14 technical errors, 35 ChatGPT calls and 99,753 ChatGPT tokens because empty responses triggered recursive batch splitting.
- Error traces showed that `gpt-5.4` consumed 700-2,229 output tokens per failed request but returned an empty `output_text`; failures occurred for both batch and single-item reviews.
- Conclusion: recursive splitting cannot repair provider responses that are empty independently of batch size and instead amplifies cost.

#### Strict JSON Schema experiment

- Verified a minimal `gpt-5.4` Responses API request could return a strict one-field JSON Schema response in 13 output tokens.
- Added automatic Pydantic Schema forwarding and ran `smoke-8-strict-schema-20260714`.
- Complex nested review schemas caused 21 upstream HTTP 502 errors, including recursively split single-item requests; all 8 samples entered the technical-error queue.
- Conclusion: the relay supports simple JSON Schema probes but is not reliable for the project's nested Pydantic review schemas.
- Action: strict Schema support remains implemented behind `strict_json_schema`, but it is disabled in production.

#### Stable reviewer rollback and validation

- Restored `OPENAI_MODEL=gpt-5.5` and retained `reasoning_effort=low`, `verbosity=low` and `strict_json_schema=false`.
- Ran `smoke-8-batch-revision-gpt55-20260714`.
- Accepted 8/8 samples; 4 passed initially and 4 entered batch revision and batch re-review.
- All 4 revisions succeeded, producing a 100% revision success rate and 4 preference pairs.
- The run used 5 DeepSeek calls and 5 ChatGPT calls with no single-sample answer or review fallback.
- Conclusion: `gpt-5.5` is currently the stable reviewer choice for this relay; `gpt-5.4` must not be used for production review unless the relay behavior changes.

#### GLM audit incident

- GLM uses `GLM-4.5-Air` through the configured OpenAI-compatible endpoint.
- In production sampling, two audit attempts each consumed exactly the configured 240 output tokens and returned an empty response.
- Root cause: the output budget was exhausted by model reasoning before the final JSON answer was emitted; authentication, Base URL and model routing were working.
- Because `require_glm=false`, the failure was appended to `audit_warnings.jsonl` and did not block otherwise accepted training samples.
- Increased the naturalness-auditor limit from 240 to 800 tokens and retained one format retry.
- A follow-up probe produced a final JSON response using 321 output tokens, confirming that the higher limit resolves the truncation mechanism.
- Remaining validation: confirm a naturally selected GLM audit in the next full 30-sample run satisfies the exact `pass|awkward|invalid` label contract.

#### Documentation consistency review and fixes

- Reviewed `README.md`, `docs/ARCHITECTURE.md`, `docs/DATA_CONTRACT.md`, `docs/HANDOFF.md`, `config/pipeline.yaml` and the implementation with a code-review mindset.
- Confirmed the apparent Chinese garbling was only a terminal rendering issue; the repository files themselves remained valid UTF-8 and were not re-encoded.
- Identified documentation drift where `README.md` described DeepSeek as generating questions twice instead of distinguishing answer writing and revision.
- Identified that `README.md` incorrectly presented `check-env` as part of an always-pass offline validation path even though it depends on local `.env` state.
- Identified that `README.md` and `docs/HANDOFF.md` omitted `batch_warnings.jsonl` even though the pipeline writes it for missing, duplicate or unexpected batch `sample_id` values.
- Updated `README.md` to fix the DeepSeek role description, separate pure offline checks from local environment checks and document `batch_warnings.jsonl`.
- Updated `docs/HANDOFF.md` so `.env` readiness and reviewer model selection are described as machine-local state rather than repository facts.
- Updated `docs/HANDOFF.md` to remove `check-env` from the guaranteed offline preflight sequence and add it back as a conditional local follow-up step.
- Updated `docs/HANDOFF.md` to document `batch_warnings.jsonl` alongside the other run artifacts.

#### First fresh 30-sample production run after GLM token-limit fix

- Verified `check-env` succeeded locally before paid execution.
- Ran `production-final-30-20260714-01`.
- Generated 30 candidates, accepted 27, routed 3 samples to manual review and produced 9 preference pairs.
- Achieved 90% acceptance, 90% revision success and 0 technical errors.
- Recorded one successful GLM naturalness audit with no `audit_warnings.jsonl`.
- The three manual-review items exposed one deterministic `intent` mismatch and two reviewer-detected policy issues around `MISSING_INFO` and privacy-minimizing order verification.
- Conclusion: the post-GLM-limit configuration met the current 30-sample production acceptance thresholds, but some answer-policy failures were still being detected too late by the reviewer.

#### Deterministic validation and prompt hardening follow-up

- Root-caused the remaining failures into three main buckets: `intent` drift between `quality_issue` and `exchange_request`, missing `MISSING_INFO` rule IDs on `request_information` answers, and requests for full order IDs instead of privacy-minimized order verification.
- Added deterministic validation for `request_information` answers that omit `MISSING_INFO`.
- Added deterministic validation for `response` text and `missing_information` fields that request a full order ID rather than order-number last four digits or another allowed privacy-minimized identifier.
- Added a shared answer/revision prompt checklist requiring exact alignment with `expected_intent`, `MISSING_INFO` on every `request_information` answer, privacy-minimized order verification and manual-review routing for unsupported digital-goods cases.
- Added targeted regression tests for the new deterministic validation rules and the strengthened prompt checklist.
- Updated mocked pipeline tests so `request_information` fixtures include `MISSING_INFO`.
- Verified the first hardening round with Ruff and 18 passing offline tests.
- Strengthened the prompt checklist a second time to make three regressions explicit: keep `quality_issue` when `expected_intent=quality_issue`, always include `MISSING_INFO` when requesting additional evidence, and never ask for a full order number.
- Re-ran Ruff and the 18-test offline suite successfully after the second prompt-only tightening.

#### Second fresh 30-sample production run after validation hardening

- Ran `production-final-30-20260714-02`.
- Generated 30 candidates, accepted 26, routed 4 samples to manual review and produced 3 preference pairs.
- Achieved 86.67% acceptance, 100% revision success and 0 technical errors.
- Recorded one successful GLM naturalness audit with no `audit_warnings.jsonl`.
- All 4 manual-review items were caught by `deterministic_validation`; none were reviewer-only business failures.
- One item was rejected for requesting a full order ID; three were rejected for using `request_information` without adding `MISSING_INFO` to `rule_ids`.
- Conclusion: the new deterministic checks successfully moved these policy failures ahead of the reviewer stage and reduced downstream review cost, but the generator still needs stronger adherence to the new prompt constraints.

#### Third fresh 30-sample production run after second prompt tightening

- Re-ran offline validation successfully before the paid run: Ruff passed, pytest passed with 18 tests and `check-env` returned ready on the local machine.
- Ran `production-final-30-20260714-03`.
- Generated 30 candidates, accepted all 30, routed 0 items to manual review and produced 4 preference pairs.
- Achieved 100% acceptance, 100% revision success and 0 technical errors.
- Used 52,294 DeepSeek tokens and 33,931 ChatGPT tokens, lowering average total tokens per generated sample to 2,874.
- This run did not naturally hit the deterministic 2% GLM sample, so no `naturalness_audit` trace or `audit_warnings.jsonl` file was produced.
- The two immediately preceding 30-sample runs had already naturally hit GLM and returned `pass`, so the label-path validation remains covered by current evidence.
- Conclusion: the second prompt-tightening round eliminated the previously observed deterministic-validation failures in the next full 30-sample production run.

#### Local retained training-library snapshot

- Aggregated the accepted outputs from `production-final-30-20260714-01`, `production-final-30-20260714-02` and `production-final-30-20260714-03` into `data/library/production-final-3runs-20260715/`.
- Preserved the original `data/runs/*` artifacts unchanged to keep append-only run evidence and resume diagnostics intact.
- Wrote `accepted.jsonl` with 83 retained accepted samples and added `source_run_id` provenance on each record.
- Wrote `sft_train.jsonl` with 83 retained SFT training items and carried `source_run_id` into metadata.
- Wrote `preference_pairs.jsonl` with 16 retained preference pairs and carried `source_run_id` into metadata.
- Wrote `manifest.json` documenting the source run IDs, per-file counts and the fact that the snapshot is a copy-based local training library rather than a replacement for run artifacts.
- Updated `docs/HANDOFF.md` so future sessions can find the local training-library snapshot directly.

#### Current production conclusion

- Current production configuration uses DeepSeek for generation/revision, `gpt-5.5` for independent review and GLM for a deterministic 2% naturalness sample.
- Initial answers use batches of 6; initial reviews, revisions and re-reviews use batches of 4.
- Batch calls are correlated by `sample_id`, validate missing/duplicate/unknown IDs and recursively split on batch failure.
- The current code passes 18 offline tests, Ruff checks and environment validation.
- The post-GLM-limit configuration has now completed three fresh 30-sample production runs: 90% acceptance, 86.67% acceptance and then 100% acceptance, all with 0 technical errors.
- Current evidence includes successful naturally selected GLM audits in `production-final-30-20260714-01` and `production-final-30-20260714-02`, plus a clean 30/30 run after the second prompt tightening in `production-final-30-20260714-03`.
- The latest full-run evidence shows the current prompt, validation and batching configuration meets the stated production acceptance thresholds.
