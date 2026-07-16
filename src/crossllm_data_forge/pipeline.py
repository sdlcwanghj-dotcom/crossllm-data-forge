from __future__ import annotations

import asyncio
import math
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from .clients import LLMClient
from .config import AppConfig
from .domain import DomainPack
from .json_tools import extract_json_candidates
from .novelty import NoveltyIndex
from .prompts import (
    answer_batch_prompt,
    answer_prompt,
    naturalness_prompt,
    question_generation_prompt,
    review_batch_prompt,
    review_prompt,
    revision_batch_prompt,
    revision_prompt,
)
from .schemas import (
    AnswerBatch,
    BusinessReview,
    CandidateBatch,
    CandidateQuestion,
    ManualReviewItem,
    NaturalnessAudit,
    ReviewBatch,
    RevisionBatch,
    TargetAnswer,
)
from .storage import RunStore
from .validators import (
    answer_as_json,
    review_passes,
    sample_identifier,
    selected_for_audit,
    validate_answer_for_candidate,
    validate_candidate,
)


ModelT = TypeVar("ModelT", bound=BaseModel)


class DataForgePipeline:
    def __init__(
        self,
        root: Path,
        config: AppConfig,
        domain: DomainPack,
        clients: dict[str, LLMClient],
        run_id: str,
    ) -> None:
        self.root = root
        self.config = config
        self.domain = domain
        self.clients = clients
        self.store = RunStore(root, run_id)
        self.semaphore = asyncio.Semaphore(config.pipeline.concurrency)
        self.reviewer_semaphore = asyncio.Semaphore(config.pipeline.concurrency)
        self.requested_count = 0
        self.max_generation_attempts = config.pipeline.max_generation_attempts
        self.effective_review_batch_size = config.pipeline.review_batch_size
        self.effective_rereview_batch_size = config.pipeline.rereview_batch_size
        self.effective_processing_chunk_size = 0
        self._novelty_index: NoveltyIndex | None = None
        self._generation_shortfall: dict[str, Any] | None = None

    def _configure_run_limits(self, requested_count: int) -> None:
        self.requested_count = requested_count
        estimated_generation_batches = math.ceil(
            requested_count / self.config.pipeline.generation_batch_size
        )
        if self.config.pipeline.novelty_enabled:
            # Novelty rejection does not add to the candidate pool but still consumes
            # a generation attempt, so scale the attempt budget by the expected yield
            # to avoid exhausting attempts before requested_count is reached.
            estimated_generation_batches = math.ceil(
                estimated_generation_batches / self.config.pipeline.novelty_expected_yield
            )
        self.max_generation_attempts = max(
            self.config.pipeline.max_generation_attempts,
            estimated_generation_batches + 2,
        )
        if requested_count > 30:
            # Concurrency is the proven safety lever for the reviewer empty-JSON
            # failure mode, so it stays locked at 1. The batch size is a separate,
            # configurable dial (see large_run_review_batch_size).
            self.reviewer_semaphore = asyncio.Semaphore(1)
            large_batch = self.config.pipeline.large_run_review_batch_size
            self.effective_review_batch_size = min(
                large_batch, self.config.pipeline.review_batch_size
            )
            self.effective_rereview_batch_size = min(
                large_batch, self.config.pipeline.rereview_batch_size
            )
            self.effective_processing_chunk_size = 20
        else:
            self.reviewer_semaphore = asyncio.Semaphore(self.config.pipeline.concurrency)
            self.effective_review_batch_size = self.config.pipeline.review_batch_size
            self.effective_rereview_batch_size = self.config.pipeline.rereview_batch_size
            self.effective_processing_chunk_size = requested_count

    def _semaphore_for_role(self, role: str) -> asyncio.Semaphore:
        if role == "business_reviewer":
            return self.reviewer_semaphore
        return self.semaphore

    @staticmethod
    def _is_empty_json_failure(exc: Exception, result_text: str | None) -> bool:
        return (
            isinstance(exc, ValueError)
            and "no json object or array" in str(exc).lower()
            and not (result_text or "").strip()
        )

    def _reviewer_attempts(self) -> int:
        return 3 if self.requested_count > 30 else 2

    @staticmethod
    def _reviewer_retry_delay(attempt: int) -> float:
        return float(min(2 * attempt, 6))

    async def _call_json(
        self,
        role: str,
        system: str,
        user: str,
        model_type: type[ModelT],
        sample_id: str | None = None,
        sample_ids: list[str] | None = None,
        operation: str | None = None,
    ) -> ModelT:
        max_attempts = self._reviewer_attempts() if role == "business_reviewer" else 1
        for attempt in range(1, max_attempts + 1):
            started = time.perf_counter()
            result = None
            try:
                async with self._semaphore_for_role(role):
                    result = await self.clients[role].generate(
                        system, user, response_schema=model_type.model_json_schema()
                    )
                candidates = extract_json_candidates(result.text)
                if not candidates:
                    raise ValueError("Model response contains no JSON object or array")
                last_validation_error: Exception | None = None
                for parsed in reversed(candidates):
                    try:
                        value = model_type.model_validate(parsed)
                        break
                    except Exception as validation_error:
                        last_validation_error = validation_error
                else:
                    raise last_validation_error or ValueError(
                        "Model response contains no JSON object or array"
                    )
            except Exception as exc:
                response_text = result.text[:2000] if result else None
                should_retry = (
                    role == "business_reviewer"
                    and attempt < max_attempts
                    and self._is_empty_json_failure(exc, result.text if result else None)
                )
                self.store.append(
                    "trace.jsonl",
                    {
                        "sample_id": sample_id,
                        "sample_ids": sample_ids,
                        "operation": operation,
                        "role": role,
                        "provider": result.provider if result else None,
                        "model": result.model if result else None,
                        "latency_ms": round((time.perf_counter() - started) * 1000),
                        "input_tokens": result.input_tokens if result else None,
                        "output_tokens": result.output_tokens if result else None,
                        "total_tokens": result.total_tokens if result else None,
                        "status": "retry_error" if should_retry else "error",
                        "attempt": attempt,
                        "max_attempts": max_attempts,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "response": response_text,
                    },
                )
                if should_retry:
                    await asyncio.sleep(self._reviewer_retry_delay(attempt))
                    continue
                raise

            self.store.append(
                "trace.jsonl",
                {
                    "sample_id": sample_id,
                    "sample_ids": sample_ids,
                    "operation": operation,
                    "role": role,
                    "provider": result.provider,
                    "model": result.model,
                    "latency_ms": round((time.perf_counter() - started) * 1000),
                    "input_tokens": result.input_tokens,
                    "output_tokens": result.output_tokens,
                    "total_tokens": result.total_tokens,
                    "status": "success",
                    "attempt": attempt,
                    "max_attempts": max_attempts,
                    "response": result.text,
                },
            )
            return value
        raise RuntimeError("unreachable_call_json_state")

    def _resolve_optional_path(self, value: str) -> Path:
        candidate = Path(value)
        if candidate.is_absolute():
            return candidate
        root_relative = self.root / candidate
        if root_relative.exists():
            return root_relative
        return candidate

    def _novelty_index_for_candidates(
        self, existing: list[CandidateQuestion]
    ) -> NoveltyIndex | None:
        if not self.config.pipeline.novelty_enabled:
            return None
        if self._novelty_index is not None:
            return self._novelty_index
        index = NoveltyIndex(
            structure_cap_per_run=self.config.pipeline.novelty_structure_cap_per_run,
            structure_cap_recent=self.config.pipeline.novelty_structure_cap_recent,
            similarity_reject=self.config.pipeline.novelty_similarity_reject,
            similarity_structure_reject=(
                self.config.pipeline.novelty_similarity_structure_reject
            ),
            structure_policy=self.config.pipeline.novelty_structure_policy,
            structure_run_warn_ratio=(
                self.config.pipeline.novelty_structure_run_warn_ratio
            ),
            structure_run_critical_ratio=(
                self.config.pipeline.novelty_structure_run_critical_ratio
            ),
            structure_recent_warn_ratio=(
                self.config.pipeline.novelty_structure_recent_warn_ratio
            ),
            structure_recent_critical_ratio=(
                self.config.pipeline.novelty_structure_recent_critical_ratio
            ),
            structure_min_observations=(
                self.config.pipeline.novelty_structure_min_observations
            ),
        )
        if self.config.pipeline.novelty_library_path:
            library_path = self._resolve_optional_path(
                self.config.pipeline.novelty_library_path
            )
            index.load_library(
                library_path, recent_window=self.config.pipeline.novelty_recent_window
            )
        if existing:
            index.seed_current_run(existing, self.store.run_id)
        self._novelty_index = index
        return self._novelty_index

    async def generate_candidates(self, requested_count: int) -> list[CandidateQuestion]:
        existing = [
            CandidateQuestion.model_validate(record["candidate"])
            for record in self.store.read_jsonl("candidates.jsonl")
        ]
        by_id = {candidate.sample_id: candidate for candidate in existing}
        novelty_index = self._novelty_index_for_candidates(existing)
        # Rejections already persisted (by an earlier session of this run) so a resume
        # or an intra-run repeated candidate is not double-logged. Mirrors the by_id
        # dedupe used for candidates.jsonl and keeps report metrics resume-idempotent.
        logged_novelty_rejections = {
            record["sample_id"]
            for record in self.store.read_jsonl("novelty_rejections.jsonl")
            if record.get("sample_id")
        }
        logged_novelty_warnings = {
            (record.get("sample_id"), record.get("warning_code"))
            for record in self.store.read_jsonl("novelty_warnings.jsonl")
            if record.get("sample_id") and record.get("warning_code")
        }
        attempts = 0
        stall_batches = 0
        novelty_rejection_events = 0
        options = self.config.pipeline
        self._generation_shortfall = None

        while len(by_id) < requested_count and attempts < self.max_generation_attempts:
            accepted_before = len(by_id)
            batch_count = min(options.generation_batch_size, requested_count - len(by_id))
            system, user = question_generation_prompt(self.domain, batch_count)
            batch = await self._call_json(
                "question_generator",
                system,
                user,
                CandidateBatch,
                operation="question_generation",
            )
            attempts += 1
            for candidate in batch.items:
                if len(by_id) >= requested_count:
                    break
                candidate.sample_id = sample_identifier(candidate)
                errors = validate_candidate(candidate, self.domain)
                if errors:
                    self.store.append(
                        "generation_rejections.jsonl",
                        {
                            "sample_id": candidate.sample_id,
                            "errors": errors,
                            "candidate": candidate.model_dump(),
                        },
                    )
                    continue
                if candidate.sample_id in by_id:
                    continue
                if novelty_index is not None:
                    decision = novelty_index.evaluate(candidate, self.store.run_id)
                    if not decision.accepted:
                        # Count every rejection event so the stall/shortfall levers see
                        # the true novelty pressure this session, but persist each
                        # rejected sample_id at most once to keep report metrics clean.
                        novelty_rejection_events += 1
                        if candidate.sample_id not in logged_novelty_rejections:
                            logged_novelty_rejections.add(candidate.sample_id)
                            self.store.append(
                                "novelty_rejections.jsonl",
                                {
                                    "sample_id": candidate.sample_id,
                                    "reason": decision.reason,
                                    "top_similarity": round(decision.top_similarity, 4),
                                    "matched_sample_id": decision.matched_sample_id,
                                    "matched_source_run_id": decision.matched_source_run_id,
                                    "matched_scenario": decision.matched_scenario,
                                    "matched_user_input": decision.matched_user_input,
                                    "exact_key": decision.exact_key,
                                    "structure_key": decision.structure_key,
                                    "candidate": candidate.model_dump(),
                                },
                            )
                        continue
                    for warning in decision.warnings:
                        warning_key = (warning.sample_id, warning.warning_code)
                        if warning_key in logged_novelty_warnings:
                            continue
                        logged_novelty_warnings.add(warning_key)
                        warning_record = {
                            "warning_code": warning.warning_code,
                            "severity": warning.severity,
                            "structure_key": warning.structure_key,
                            "count": warning.count,
                            "total": warning.total,
                            "ratio": warning.ratio,
                            "threshold": warning.threshold,
                            "sample_id": warning.sample_id,
                            "source_run_id": warning.source_run_id,
                        }
                        self.store.append("novelty_warnings.jsonl", warning_record)
                by_id[candidate.sample_id] = candidate
                if novelty_index is not None:
                    novelty_index.add_candidate(candidate, self.store.run_id)
                self.store.append(
                    "candidates.jsonl",
                    {"sample_id": candidate.sample_id, "candidate": candidate.model_dump()},
                )

            # Lever B: when novelty can starve the candidate space, stop early after
            # consecutive batches that add nothing rather than burning paid generation
            # calls until the (novelty-inflated) attempt budget is exhausted.
            if novelty_index is not None:
                if len(by_id) == accepted_before:
                    stall_batches += 1
                    if stall_batches >= options.novelty_stall_batches:
                        break
                else:
                    stall_batches = 0

        if len(by_id) < requested_count:
            # Lever C: if the shortfall is fully explained by novelty rejections, the
            # novel candidate space is saturated. Degrade gracefully with the candidates
            # already produced instead of raising and dead-locking every resume.
            novelty_dominant = (
                novelty_index is not None
                and novelty_rejection_events > 0
                and (requested_count - len(by_id)) <= novelty_rejection_events
            )
            if by_id and options.novelty_allow_shortfall and novelty_dominant:
                self._generation_shortfall = {
                    "reason": "novelty_saturation",
                    "requested_count": requested_count,
                    "generated_candidates": len(by_id),
                    "attempts": attempts,
                    "novelty_rejection_events": novelty_rejection_events,
                    "stalled": stall_batches >= options.novelty_stall_batches,
                }
            else:
                raise RuntimeError(
                    f"Generated only {len(by_id)}/{requested_count} valid unique candidates "
                    f"after {attempts} attempts. Increase max_generation_attempts or inspect "
                    f"rejections."
                )
        return list(by_id.values())[:requested_count]

    async def _process_candidate(self, candidate: CandidateQuestion) -> None:
        try:
            system, user = answer_prompt(self.domain, candidate)
            initial_answer = await self._call_json(
                "answer_writer",
                system,
                user,
                TargetAnswer,
                candidate.sample_id,
                operation="answer_generation",
            )
            deterministic_errors = validate_answer_for_candidate(
                initial_answer, candidate, self.domain
            )
            if deterministic_errors:
                self._manual(candidate, "deterministic_validation", deterministic_errors, initial_answer)
                return

            await self._finish_candidate(candidate, initial_answer)
        except Exception as exc:
            self._manual(
                candidate,
                "pipeline_error",
                [f"{type(exc).__name__}:{exc}"],
                None,
            )

    async def _finish_candidate(
        self,
        candidate: CandidateQuestion,
        initial_answer: TargetAnswer,
        last_review: BusinessReview | None = None,
    ) -> None:
        current_answer = initial_answer
        revisions = 0
        while True:
            if last_review is None:
                system, user = review_prompt(self.domain, candidate, current_answer)
                last_review = await self._call_json(
                    "business_reviewer",
                    system,
                    user,
                    BusinessReview,
                    candidate.sample_id,
                    operation="business_review",
                )
            if review_passes(last_review, self.config.pipeline.minimum_review_score):
                break
            if (
                last_review.decision != "revise"
                or revisions >= self.config.pipeline.max_revision_rounds
            ):
                self._manual(
                    candidate,
                    "business_review",
                    last_review.issue_codes or [last_review.feedback or "review_failed"],
                    current_answer,
                )
                return
            system, user = revision_prompt(
                self.domain, candidate, current_answer, last_review
            )
            revised = await self._call_json(
                "answer_writer",
                system,
                user,
                TargetAnswer,
                candidate.sample_id,
                operation="answer_revision",
            )
            revision_errors = validate_answer_for_candidate(
                revised, candidate, self.domain
            )
            if revision_errors:
                self._manual(candidate, "revision_validation", revision_errors, revised)
                return
            current_answer = revised
            revisions += 1
            last_review = None

        await self._audit_and_accept(
            candidate, current_answer, initial_answer, last_review, revisions
        )

    async def _audit_and_accept(
        self,
        candidate: CandidateQuestion,
        answer: TargetAnswer,
        initial_answer: TargetAnswer,
        review: BusinessReview,
        revisions: int,
    ) -> None:
        audit: NaturalnessAudit | None = None
        if selected_for_audit(
            candidate.sample_id,
            self.config.pipeline.glm_audit_rate,
            self.config.pipeline.random_seed,
        ):
            system, user = naturalness_prompt(candidate, answer)
            last_error: Exception | None = None
            for _ in range(self.config.pipeline.glm_format_retries + 1):
                try:
                    audit = await self._call_json(
                        "naturalness_auditor",
                        system,
                        user,
                        NaturalnessAudit,
                        candidate.sample_id,
                        operation="naturalness_audit",
                    )
                    last_error = None
                    break
                except Exception as exc:
                    last_error = exc
            if last_error:
                if self.config.pipeline.require_glm:
                    self._manual(
                        candidate,
                        "glm_audit_error",
                        [f"{type(last_error).__name__}:{last_error}"],
                        answer,
                    )
                    return
                self.store.append(
                    "audit_warnings.jsonl",
                    {
                        "sample_id": candidate.sample_id,
                        "error": f"{type(last_error).__name__}:{last_error}",
                    },
                )
            if audit and (not audit.natural or audit.label != "pass"):
                self._manual(
                    candidate,
                    "naturalness_audit",
                    [audit.issue or audit.label],
                    answer,
                )
                return

        self._accept(
            candidate=candidate,
            answer=answer,
            initial_answer=initial_answer,
            review=review,
            revisions=revisions,
            audit=audit,
        )

    async def _finish_candidate_safely(
        self,
        candidate: CandidateQuestion,
        initial_answer: TargetAnswer,
        review: BusinessReview | None,
    ) -> None:
        try:
            await self._finish_candidate(candidate, initial_answer, review)
        except Exception as exc:
            self._manual(
                candidate,
                "pipeline_error",
                [f"{type(exc).__name__}:{exc}"],
                initial_answer,
            )

    async def _answer_stage(
        self, candidates: list[CandidateQuestion]
    ) -> list[tuple[CandidateQuestion, TargetAnswer]]:
        """Generate answers for a batch and return items that need business review.

        Fallbacks (missing/duplicate answers) are resolved inline via the
        single-candidate path; deterministic failures route to manual review. Only
        items that still need a reviewer call are returned to be pooled and batched.
        """
        try:
            system, user = answer_batch_prompt(self.domain, candidates)
            batch = await self._call_json(
                "answer_writer",
                system,
                user,
                AnswerBatch,
                sample_ids=[candidate.sample_id for candidate in candidates],
                operation="answer_batch",
            )
        except Exception:
            if len(candidates) == 1:
                await self._process_candidate(candidates[0])
                return []
            midpoint = len(candidates) // 2
            halves = await asyncio.gather(
                self._answer_stage(candidates[:midpoint]),
                self._answer_stage(candidates[midpoint:]),
            )
            return [item for half in halves for item in half]

        expected = {candidate.sample_id for candidate in candidates}
        counts = Counter(item.sample_id for item in batch.items)
        answers = {item.sample_id: item.answer for item in batch.items if item.sample_id in expected}
        unexpected = sorted(set(counts) - expected)
        if unexpected:
            self.store.append(
                "batch_warnings.jsonl",
                {"stage": "answer_batch", "unexpected_sample_ids": unexpected},
            )

        review_items: list[tuple[CandidateQuestion, TargetAnswer]] = []
        fallbacks: list[CandidateQuestion] = []
        for candidate in candidates:
            answer = answers.get(candidate.sample_id)
            if answer is None or counts[candidate.sample_id] != 1:
                fallbacks.append(candidate)
                continue
            errors = validate_answer_for_candidate(answer, candidate, self.domain)
            if errors:
                self._manual(candidate, "deterministic_validation", errors, answer)
                continue
            review_items.append((candidate, answer))

        # Fallbacks run their own full single-candidate path (review + revision);
        # they are terminal here and not pooled into the batched review stage.
        await asyncio.gather(
            *(self._process_candidate(candidate) for candidate in fallbacks)
        )
        return review_items

    async def _review_stage(
        self, items: list[tuple[CandidateQuestion, TargetAnswer]]
    ) -> list[tuple[CandidateQuestion, TargetAnswer, BusinessReview]]:
        """Review a batch and return items that need revision.

        Items that pass, fail terminally, or cannot be revised are finished inline.
        Only revise-decision items are returned so the orchestrator can pool them
        across the whole processing chunk before batching the revision stage.
        """
        try:
            system, user = review_batch_prompt(self.domain, items)
            batch = await self._call_json(
                "business_reviewer",
                system,
                user,
                ReviewBatch,
                sample_ids=[candidate.sample_id for candidate, _ in items],
                operation="review_batch",
            )
        except Exception as exc:
            if len(items) == 1:
                candidate, answer = items[0]
                await self._finish_candidate_safely(candidate, answer, None)
                return []
            if self._is_empty_json_failure(exc, None):
                await asyncio.gather(
                    *(
                        self._finish_candidate_safely(candidate, answer, None)
                        for candidate, answer in items
                    )
                )
                return []
            midpoint = len(items) // 2
            halves = await asyncio.gather(
                self._review_stage(items[:midpoint]),
                self._review_stage(items[midpoint:]),
            )
            return [item for half in halves for item in half]

        expected = {candidate.sample_id for candidate, _ in items}
        counts = Counter(item.sample_id for item in batch.items)
        reviews = {item.sample_id: item.review for item in batch.items if item.sample_id in expected}
        unexpected = sorted(set(counts) - expected)
        if unexpected:
            self.store.append(
                "batch_warnings.jsonl",
                {"stage": "review_batch", "unexpected_sample_ids": unexpected},
            )

        tasks = []
        revision_items: list[tuple[CandidateQuestion, TargetAnswer, BusinessReview]] = []
        for candidate, answer in items:
            review = reviews.get(candidate.sample_id)
            if review is None or counts[candidate.sample_id] != 1:
                review = None
            if (
                review is not None
                and review.decision == "revise"
                and self.config.pipeline.max_revision_rounds == 1
            ):
                revision_items.append((candidate, answer, review))
            else:
                tasks.append(self._finish_candidate_safely(candidate, answer, review))
        await asyncio.gather(*tasks)
        return revision_items

    async def _revision_stage(
        self, items: list[tuple[CandidateQuestion, TargetAnswer, BusinessReview]]
    ) -> list[tuple[CandidateQuestion, TargetAnswer, TargetAnswer]]:
        """Revise a batch and return items that need re-review.

        Missing/invalid revisions are finished inline; only successfully revised,
        deterministically-valid items are returned so the orchestrator can pool them
        across the chunk before batching the re-review stage.
        """
        try:
            system, user = revision_batch_prompt(self.domain, items)
            batch = await self._call_json(
                "answer_writer",
                system,
                user,
                RevisionBatch,
                sample_ids=[candidate.sample_id for candidate, _, _ in items],
                operation="revision_batch",
            )
        except Exception:
            if len(items) == 1:
                candidate, answer, review = items[0]
                await self._finish_candidate_safely(candidate, answer, review)
                return []
            midpoint = len(items) // 2
            halves = await asyncio.gather(
                self._revision_stage(items[:midpoint]),
                self._revision_stage(items[midpoint:]),
            )
            return [item for half in halves for item in half]

        expected = {candidate.sample_id for candidate, _, _ in items}
        counts = Counter(item.sample_id for item in batch.items)
        revised_by_id = {
            item.sample_id: item.answer for item in batch.items if item.sample_id in expected
        }
        rereview_items: list[tuple[CandidateQuestion, TargetAnswer, TargetAnswer]] = []
        fallback_tasks = []
        for candidate, initial_answer, review in items:
            revised = revised_by_id.get(candidate.sample_id)
            if revised is None or counts[candidate.sample_id] != 1:
                fallback_tasks.append(
                    self._finish_candidate_safely(candidate, initial_answer, review)
                )
                continue
            errors = validate_answer_for_candidate(revised, candidate, self.domain)
            if errors:
                self._manual(candidate, "revision_validation", errors, revised)
                continue
            rereview_items.append((candidate, initial_answer, revised))

        await asyncio.gather(*fallback_tasks)
        return rereview_items

    async def _rereview_stage(
        self, items: list[tuple[CandidateQuestion, TargetAnswer, TargetAnswer]]
    ) -> None:
        review_inputs = [(candidate, revised) for candidate, _, revised in items]
        try:
            system, user = review_batch_prompt(self.domain, review_inputs)
            batch = await self._call_json(
                "business_reviewer",
                system,
                user,
                ReviewBatch,
                sample_ids=[candidate.sample_id for candidate, _, _ in items],
                operation="rereview_batch",
            )
        except Exception as exc:
            if len(items) == 1:
                candidate, initial_answer, revised = items[0]
                await self._finalize_revised_safely(
                    candidate, initial_answer, revised, None
                )
                return
            if self._is_empty_json_failure(exc, None):
                await asyncio.gather(
                    *(
                        self._finalize_revised_safely(
                            candidate, initial_answer, revised, None
                        )
                        for candidate, initial_answer, revised in items
                    )
                )
                return
            midpoint = len(items) // 2
            await asyncio.gather(
                self._rereview_stage(items[:midpoint]),
                self._rereview_stage(items[midpoint:]),
            )
            return

        expected = {candidate.sample_id for candidate, _, _ in items}
        counts = Counter(item.sample_id for item in batch.items)
        reviews = {item.sample_id: item.review for item in batch.items if item.sample_id in expected}
        await asyncio.gather(
            *(
                self._finalize_revised_safely(
                    candidate,
                    initial_answer,
                    revised,
                    reviews.get(candidate.sample_id)
                    if counts[candidate.sample_id] == 1
                    else None,
                )
                for candidate, initial_answer, revised in items
            )
        )

    async def _finalize_revised_safely(
        self,
        candidate: CandidateQuestion,
        initial_answer: TargetAnswer,
        revised: TargetAnswer,
        review: BusinessReview | None,
    ) -> None:
        try:
            if review is None:
                system, user = review_prompt(self.domain, candidate, revised)
                review = await self._call_json(
                    "business_reviewer",
                    system,
                    user,
                    BusinessReview,
                    candidate.sample_id,
                    operation="business_rereview",
                )
            if not review_passes(review, self.config.pipeline.minimum_review_score):
                self._manual(
                    candidate,
                    "business_review",
                    review.issue_codes or [review.feedback or "review_failed"],
                    revised,
                )
                return
            await self._audit_and_accept(candidate, revised, initial_answer, review, 1)
        except Exception as exc:
            self._manual(
                candidate,
                "pipeline_error",
                [f"{type(exc).__name__}:{exc}"],
                revised,
            )

    @staticmethod
    def _chunks(items: list[Any], size: int) -> list[list[Any]]:
        return [items[index : index + size] for index in range(0, len(items), size)]

    async def _process_pending_candidates(
        self, pending: list[CandidateQuestion]
    ) -> None:
        if not pending:
            return
        processing_chunks = self._chunks(
            pending, max(1, self.effective_processing_chunk_size)
        )
        for index, chunk in enumerate(processing_chunks):
            await self._process_chunk(chunk)
            if index < len(processing_chunks) - 1 and self.requested_count > 30:
                await asyncio.sleep(3)

    async def _process_chunk(self, chunk: list[CandidateQuestion]) -> None:
        """Run each stage across the whole chunk before advancing to the next.

        Pooling revision and re-review items across the entire chunk (instead of
        within each small parent batch) lets ``revision_batch_size`` and
        ``rereview_batch_size`` actually fill up, cutting the number of paid calls.
        Every routing/validation/bisection decision is unchanged; only the batching
        boundary moved from the parent batch to the chunk.
        """
        answer_batches = self._chunks(chunk, self.config.pipeline.answer_batch_size)
        review_nested = await asyncio.gather(
            *(self._answer_stage(batch) for batch in answer_batches)
        )
        review_items = [item for sub in review_nested for item in sub]

        review_batches = self._chunks(review_items, self.effective_review_batch_size)
        revision_nested = await asyncio.gather(
            *(self._review_stage(batch) for batch in review_batches)
        )
        revision_items = [item for sub in revision_nested for item in sub]

        revision_batches = self._chunks(
            revision_items, self.config.pipeline.revision_batch_size
        )
        rereview_nested = await asyncio.gather(
            *(self._revision_stage(batch) for batch in revision_batches)
        )
        rereview_items = [item for sub in rereview_nested for item in sub]

        rereview_batches = self._chunks(
            rereview_items, self.effective_rereview_batch_size
        )
        await asyncio.gather(
            *(self._rereview_stage(batch) for batch in rereview_batches)
        )

    def _manual(
        self,
        candidate: CandidateQuestion,
        stage: str,
        reasons: list[str],
        answer: TargetAnswer | None,
    ) -> None:
        item = ManualReviewItem(
            sample_id=candidate.sample_id,
            stage=stage,
            reasons=reasons,
            candidate=candidate,
            answer=answer,
        )
        self.store.append("manual_review.jsonl", item.model_dump())

    def _accept(
        self,
        candidate: CandidateQuestion,
        answer: TargetAnswer,
        initial_answer: TargetAnswer,
        review: BusinessReview,
        revisions: int,
        audit: NaturalnessAudit | None,
    ) -> None:
        metadata = {
            "sample_id": candidate.sample_id,
            "domain": self.domain.name,
            "scenario": candidate.scenario,
            "difficulty": candidate.difficulty,
            "rule_ids": answer.rule_ids,
            "risk_tags": candidate.risk_tags,
            "review_scores": review.scores.model_dump(),
            "revision_count": revisions,
            "glm_audited": audit is not None,
        }
        self.store.append(
            "accepted.jsonl",
            {
                "sample_id": candidate.sample_id,
                "candidate": candidate.model_dump(),
                "answer": answer.model_dump(),
                "initial_answer": initial_answer.model_dump(),
                "metadata": metadata,
            },
        )

    def export_training_files(self) -> None:
        """Rebuild derived exports atomically from accepted canonical records."""
        accepted = self.store.read_jsonl("accepted.jsonl")
        sft_records: list[dict[str, Any]] = []
        preference_records: list[dict[str, Any]] = []
        for record in accepted:
            candidate = CandidateQuestion.model_validate(record["candidate"])
            answer = TargetAnswer.model_validate(record["answer"])
            initial_answer = TargetAnswer.model_validate(record["initial_answer"])
            metadata = record["metadata"]
            sft_records.append(
                {
                    "sample_id": candidate.sample_id,
                    "messages": [
                        {
                            "role": "system",
                            "content": "你是遵循既定业务规则的电商售后客服。",
                        },
                        {"role": "user", "content": candidate.user_input},
                        {"role": "assistant", "content": answer_as_json(answer)},
                    ],
                    "metadata": metadata,
                }
            )
            if metadata["revision_count"] > 0 and initial_answer != answer:
                preference_records.append(
                    {
                        "sample_id": candidate.sample_id,
                        "prompt": candidate.user_input,
                        "chosen": answer_as_json(answer),
                        "rejected": answer_as_json(initial_answer),
                        "metadata": metadata,
                    }
                )
        self.store.write_jsonl("sft_train.jsonl", sft_records)
        self.store.write_jsonl("preference_pairs.jsonl", preference_records)

    async def run(self, requested_count: int) -> dict[str, Any]:
        self._configure_run_limits(requested_count)
        self.store.write_json(
            "manifest.json",
            {
                "run_id": self.store.run_id,
                "domain": self.domain.name,
                "requested_count": requested_count,
                "started_at": datetime.now(UTC).isoformat(),
                "configuration": {
                    **self.config.pipeline.model_dump(),
                    "effective_max_generation_attempts": self.max_generation_attempts,
                    "effective_review_batch_size": self.effective_review_batch_size,
                    "effective_rereview_batch_size": self.effective_rereview_batch_size,
                    "effective_processing_chunk_size": self.effective_processing_chunk_size,
                    "effective_reviewer_concurrency": 1
                    if requested_count > 30
                    else self.config.pipeline.concurrency,
                },
                "role_providers": {
                    role: settings.provider for role, settings in self.config.roles.items()
                },
            },
        )
        candidates = await self.generate_candidates(requested_count)
        terminal_files = ["accepted.jsonl", "manual_review.jsonl"]
        processed = self.store.processed_ids(terminal_files)
        pending = [item for item in candidates if item.sample_id not in processed]
        await self._process_pending_candidates(pending)
        self.export_training_files()
        report = self.report()
        self.store.write_json("report.json", report)
        return report

    def report(self) -> dict[str, Any]:
        candidates = self.store.read_jsonl("candidates.jsonl")
        accepted = self.store.read_jsonl("accepted.jsonl")
        manual = self.store.read_jsonl("manual_review.jsonl")
        novelty_rejections = self.store.read_jsonl("novelty_rejections.jsonl")
        novelty_warnings = self.store.read_jsonl("novelty_warnings.jsonl")
        preferences = self.store.read_jsonl("preference_pairs.jsonl")
        traces = self.store.read_jsonl("trace.jsonl")
        stage_counts = Counter(item.get("stage", "unknown") for item in manual)
        novelty_counts = Counter(item.get("reason", "unknown") for item in novelty_rejections)
        novelty_warning_severities = Counter(
            item.get("severity", "unknown") for item in novelty_warnings
        )
        novelty_warning_codes = Counter(
            item.get("warning_code", "unknown") for item in novelty_warnings
        )
        novelty_warning_structures = Counter(
            item.get("structure_key", "unknown") for item in novelty_warnings
        )
        provider_calls = Counter(item.get("provider", "unknown") for item in traces)
        operation_calls = Counter(item.get("operation") or "unknown" for item in traces)
        batch_calls = sum(bool(item.get("sample_ids")) for item in traces)
        single_calls = len(traces) - batch_calls
        technical_errors = sum(item.get("status") == "error" for item in traces)
        reviewer_retry_count = sum(
            item.get("status") == "retry_error" and item.get("role") == "business_reviewer"
            for item in traces
        )
        reviewer_empty_response_errors = sum(
            item.get("role") == "business_reviewer"
            and item.get("error_type") == "ValueError"
            and item.get("response") == ""
            for item in traces
            if item.get("status") in {"error", "retry_error"}
        )
        reviewer_success_after_retry_count = sum(
            item.get("role") == "business_reviewer"
            and item.get("status") == "success"
            and (item.get("attempt") or 1) > 1
            for item in traces
        )
        revision_attempted = sum(
            len(item.get("sample_ids") or []) or 1
            for item in traces
            if item.get("operation") in {"answer_revision", "revision_batch"}
            and item.get("status") == "success"
        )
        revision_succeeded = sum(
            (item.get("metadata") or {}).get("revision_count", 0) > 0 for item in accepted
        )
        initial_passed = sum(
            (item.get("metadata") or {}).get("revision_count", 0) == 0 for item in accepted
        )
        provider_tokens: dict[str, dict[str, int]] = {}
        for item in traces:
            provider = item.get("provider", "unknown")
            totals = provider_tokens.setdefault(
                provider, {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
            )
            for field in totals:
                totals[field] += item.get(field) or 0
        return {
            "run_id": self.store.run_id,
            "generated_candidates": len(candidates),
            "accepted": len(accepted),
            "manual_review": len(manual),
            "novelty_rejected": len(novelty_rejections),
            "novelty_rejection_by_reason": dict(novelty_counts),
            "novelty_warning_count": len(novelty_warnings),
            "novelty_warning_by_severity": dict(novelty_warning_severities),
            "novelty_warning_by_code": dict(novelty_warning_codes),
            "novelty_warning_top_structures": [
                {"structure_key": key, "count": count}
                for key, count in novelty_warning_structures.most_common(10)
            ],
            "generation_shortfall": self._generation_shortfall,
            "preference_pairs": len(preferences),
            "acceptance_rate": round(len(accepted) / len(candidates), 4) if candidates else 0,
            "novelty_rejection_rate": (
                round(len(novelty_rejections) / (len(candidates) + len(novelty_rejections)), 4)
                if (len(candidates) + len(novelty_rejections))
                else 0
            ),
            "manual_review_by_stage": dict(stage_counts),
            "provider_calls": dict(provider_calls),
            "operation_calls": dict(operation_calls),
            "batch_calls": batch_calls,
            "single_calls": single_calls,
            "technical_errors": technical_errors,
            "technical_error_rate": round(technical_errors / len(traces), 4) if traces else 0,
            "reviewer_retry_count": reviewer_retry_count,
            "reviewer_empty_response_errors": reviewer_empty_response_errors,
            "reviewer_success_after_retry_count": reviewer_success_after_retry_count,
            "initial_pass_rate": round(initial_passed / len(candidates), 4) if candidates else 0,
            "revision_attempted": revision_attempted,
            "revision_succeeded": revision_succeeded,
            "revision_success_rate": (
                round(revision_succeeded / revision_attempted, 4)
                if revision_attempted
                else 0
            ),
            "provider_tokens": provider_tokens,
            "average_tokens_per_generated": (
                round(sum(values["total_tokens"] for values in provider_tokens.values()) / len(candidates))
                if candidates
                else 0
            ),
            "average_tokens_per_accepted": (
                round(sum(values["total_tokens"] for values in provider_tokens.values()) / len(accepted))
                if accepted
                else 0
            ),
            "generated_at": datetime.now(UTC).isoformat(),
        }
