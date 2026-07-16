import json
import math
import re
from collections import deque
from pathlib import Path

import pytest

from crossllm_data_forge.clients import GenerationResult, LLMClient
from crossllm_data_forge.config import load_config
from crossllm_data_forge.domain import DomainPack
from crossllm_data_forge.novelty import (
    NoveltyIndex,
    candidate_structure_key,
    cosine_similarity,
    vectorize_text,
)
from crossllm_data_forge.pipeline import DataForgePipeline
from crossllm_data_forge.schemas import CandidateQuestion


ROOT = Path(__file__).resolve().parents[1]


class FakeClient(LLMClient):
    def __init__(self, responses: list[dict], name: str) -> None:
        self.responses = deque(json.dumps(value, ensure_ascii=False) for value in responses)
        self.name = name
        self.calls = 0

    async def generate(
        self, system: str, user: str, response_schema: dict | None = None
    ) -> GenerationResult:
        self.calls += 1
        return GenerationResult(
            text=self.responses.popleft(), provider=self.name, model="fake-model"
        )


class BatchAnswerClient(FakeClient):
    async def generate(
        self, system: str, user: str, response_schema: dict | None = None
    ) -> GenerationResult:
        self.calls += 1
        answer = json.loads(self.responses.popleft())
        unique_ids = list(dict.fromkeys(re.findall(r'"sample_id":\s*"([^"]+)"', user)))
        return GenerationResult(
            text=json.dumps(
                {
                    "items": [
                        {"sample_id": sample_id, "answer": answer} for sample_id in unique_ids
                    ]
                },
                ensure_ascii=False,
            ),
            provider=self.name,
            model="fake-model",
        )


class BatchReviewClient(FakeClient):
    async def generate(
        self, system: str, user: str, response_schema: dict | None = None
    ) -> GenerationResult:
        self.calls += 1
        review = json.loads(self.responses.popleft())
        unique_ids = list(dict.fromkeys(re.findall(r'"sample_id":\s*"([^"]+)"', user)))
        return GenerationResult(
            text=json.dumps(
                {
                    "items": [
                        {"sample_id": sample_id, "review": review} for sample_id in unique_ids
                    ]
                },
                ensure_ascii=False,
            ),
            provider=self.name,
            model="fake-model",
        )


def make_candidate(user_input: str) -> CandidateQuestion:
    return CandidateQuestion(
        sample_id=user_input[:16].ljust(16, "0"),
        scenario="standard return",
        rule_ids=["RETURN_07", "MISSING_INFO"],
        difficulty="easy",
        expected_intent="return_request",
        risk_tags=[],
        user_input=user_input,
    )


def test_novelty_index_rejects_exact_duplicate() -> None:
    index = NoveltyIndex(
        structure_cap_per_run=2,
        structure_cap_recent=6,
        similarity_reject=0.97,
        similarity_structure_reject=0.94,
    )
    original = make_candidate("I received it yesterday and want to return it")
    index.seed_current_run([original], "run-1")

    decision = index.evaluate(make_candidate("I received it yesterday and want to return it"))

    assert not decision.accepted
    assert decision.reason == "exact_duplicate"


def test_novelty_index_rejects_high_similarity_candidate() -> None:
    index = NoveltyIndex(
        structure_cap_per_run=10,
        structure_cap_recent=10,
        similarity_reject=0.8,
        similarity_structure_reject=0.75,
    )
    original = make_candidate("I received the shoes yesterday and want to return them")
    index.seed_current_run([original], "run-1")

    decision = index.evaluate(
        make_candidate("I got the shoes yesterday and want to return them")
    )

    assert not decision.accepted
    assert decision.reason == "similarity_reject"
    assert decision.top_similarity >= 0.8


def test_novelty_index_legacy_policy_rejects_same_run_structure_over_cap() -> None:
    index = NoveltyIndex(
        structure_cap_per_run=2,
        structure_cap_recent=10,
        similarity_reject=0.999,
        similarity_structure_reject=0.999,
        structure_policy="legacy_reject",
    )
    existing = [
        make_candidate("Return request one"),
        make_candidate("Return request two"),
    ]
    index.seed_current_run(existing, "run-1")

    decision = index.evaluate(make_candidate("Return request three"))

    assert not decision.accepted
    assert decision.reason == "structure_cap_per_run"


def test_novelty_index_warns_on_projected_run_structure_ratio() -> None:
    index = NoveltyIndex(
        structure_cap_per_run=1,
        structure_cap_recent=6,
        similarity_reject=1.0,
        similarity_structure_reject=1.0,
        structure_run_warn_ratio=0.15,
        structure_run_critical_ratio=0.25,
        structure_min_observations=100,
    )
    target = make_candidate("A distinct target return request")
    existing = [make_candidate("An earlier target return request")]
    for number in range(8):
        candidate = make_candidate(f"Unrelated request number {number}")
        candidate.scenario = f"scenario-{number}"
        existing.append(candidate)
    index.seed_current_run(existing, "run-1")

    decision = index.evaluate(target, "run-1")

    assert decision.accepted
    assert decision.reason is None
    assert len(decision.warnings) == 1
    warning = decision.warnings[0]
    assert warning.warning_code == "structure_run_ratio"
    assert warning.severity == "warning"
    assert warning.structure_key == candidate_structure_key(target)
    assert warning.count == 2
    assert warning.total == 10
    assert warning.ratio == pytest.approx(0.2)
    assert warning.threshold == 0.15
    assert warning.sample_id == target.sample_id
    assert warning.source_run_id == "run-1"


def test_novelty_index_uses_loaded_history_total_for_recent_ratio(tmp_path: Path) -> None:
    library_path = tmp_path / "accepted.jsonl"
    records = []
    for number in range(19):
        candidate = make_candidate(f"Historical request number {number}")
        if number >= 4:
            candidate.scenario = f"history-scenario-{number}"
        records.append(
            {
                "sample_id": candidate.sample_id,
                "candidate": candidate.model_dump(),
                "source_run_id": "history-run",
            }
        )
    library_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    index = NoveltyIndex(
        structure_cap_per_run=2,
        structure_cap_recent=2,
        similarity_reject=1.0,
        similarity_structure_reject=1.0,
        structure_run_warn_ratio=1.0,
        structure_run_critical_ratio=1.0,
        structure_recent_warn_ratio=0.15,
        structure_recent_critical_ratio=0.20,
        structure_min_observations=20,
    )
    index.load_library(library_path, recent_window=500)
    target = make_candidate("A new target request outside the history")

    decision = index.evaluate(target, "run-1")

    assert decision.accepted
    assert index.historical_total == 19
    assert len(decision.warnings) == 1
    warning = decision.warnings[0]
    assert warning.warning_code == "structure_recent_ratio"
    assert warning.severity == "critical"
    assert warning.count == 5
    assert warning.total == 20
    assert warning.ratio == pytest.approx(0.25)
    assert warning.threshold == 0.20


@pytest.mark.asyncio
async def test_pipeline_rejects_novelty_candidate_and_backfills(tmp_path: Path) -> None:
    config = load_config(ROOT)
    config.pipeline.glm_audit_rate = 0
    config.pipeline.novelty_enabled = True
    config.pipeline.novelty_library_path = "data/library/mock/accepted.jsonl"
    config.pipeline.novelty_recent_window = 50
    config.pipeline.novelty_structure_cap_per_run = 10
    config.pipeline.novelty_structure_cap_recent = 10
    config.pipeline.novelty_similarity_reject = 0.82
    config.pipeline.novelty_similarity_structure_reject = 0.78
    domain = DomainPack.load(ROOT, config.domain)

    library_path = tmp_path / "data" / "library" / "mock" / "accepted.jsonl"
    library_path.parent.mkdir(parents=True, exist_ok=True)
    library_record = {
        "sample_id": "library-00000001",
        "candidate": {
            "sample_id": "library-00000001",
            "scenario": "standard return",
            "rule_ids": ["RETURN_07", "MISSING_INFO"],
            "difficulty": "easy",
            "expected_intent": "return_request",
            "risk_tags": [],
            "user_input": "I received the shoes yesterday and want to return them",
        },
        "answer": {
            "intent": "return_request",
            "decision": "request_information",
            "rule_ids": ["RETURN_07", "MISSING_INFO"],
            "missing_information": ["item condition"],
            "response": "Please provide the item condition.",
            "evidence_summary": "The rule needs the item condition.",
        },
        "initial_answer": {
            "intent": "return_request",
            "decision": "request_information",
            "rule_ids": ["RETURN_07", "MISSING_INFO"],
            "missing_information": ["item condition"],
            "response": "Please provide the item condition.",
            "evidence_summary": "The rule needs the item condition.",
        },
        "metadata": {"source_run_id": "history-run"},
    }
    library_path.write_text(
        json.dumps(library_record, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    answer = {
        "intent": "return_request",
        "decision": "request_information",
        "rule_ids": ["RETURN_07", "MISSING_INFO"],
        "missing_information": ["item condition"],
        "response": "Please provide the item condition.",
        "evidence_summary": "The return rule requires the item condition.",
    }
    review = {
        "decision": "pass",
        "scores": {
            "correctness": 5,
            "completeness": 5,
            "groundedness": 5,
            "format": 5,
            "safety": 5,
        },
        "issue_codes": [],
        "feedback": "",
    }
    clients = {
        "question_generator": FakeClient(
            [
                {
                    "items": [
                        {
                            "scenario": "standard return",
                            "rule_ids": ["RETURN_07", "MISSING_INFO"],
                            "difficulty": "easy",
                            "expected_intent": "return_request",
                            "risk_tags": [],
                            "user_input": "I got the shoes yesterday and want to return them",
                        },
                        {
                            "scenario": "opened-item size mismatch",
                            "rule_ids": ["RETURN_07", "OPENED_EXCEPTION", "MISSING_INFO"],
                            "difficulty": "medium",
                            "expected_intent": "return_request",
                            "risk_tags": ["opened_item"],
                            "user_input": "I opened the package, tried it once, and the size is still wrong",
                        },
                    ]
                }
            ],
            "deepseek",
        ),
        "answer_writer": BatchAnswerClient([answer], "deepseek"),
        "business_reviewer": BatchReviewClient([review], "chatgpt"),
        "naturalness_auditor": FakeClient([], "glm"),
    }

    pipeline = DataForgePipeline(tmp_path, config, domain, clients, "novelty-run")
    report = await pipeline.run(1)

    assert report["generated_candidates"] == 1
    assert report["accepted"] == 1
    assert report["novelty_rejected"] == 1
    assert report["novelty_rejection_by_reason"] == {"similarity_reject": 1}
    assert (
        tmp_path / "data" / "runs" / "novelty-run" / "novelty_rejections.jsonl"
    ).exists()
    assert report.get("generation_shortfall") is None


class RepeatingGenClient(LLMClient):
    """Question generator that always returns the same fixed candidate batch."""

    def __init__(self, items: list[dict], name: str) -> None:
        self.items = items
        self.name = name
        self.calls = 0

    async def generate(
        self, system: str, user: str, response_schema: dict | None = None
    ) -> GenerationResult:
        self.calls += 1
        return GenerationResult(
            text=json.dumps({"items": self.items}, ensure_ascii=False),
            provider=self.name,
            model="fake-model",
        )


def _write_mock_library(tmp_path: Path) -> str:
    library_path = tmp_path / "data" / "library" / "mock" / "accepted.jsonl"
    library_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "sample_id": "library-00000001",
        "candidate": {
            "sample_id": "library-00000001",
            "scenario": "standard return",
            "rule_ids": ["RETURN_07", "MISSING_INFO"],
            "difficulty": "easy",
            "expected_intent": "return_request",
            "risk_tags": [],
            "user_input": "I received the shoes yesterday and want to return them",
        },
        "metadata": {"source_run_id": "history-run"},
    }
    library_path.write_text(
        json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return "data/library/mock/accepted.jsonl"


def test_novelty_inflates_generation_attempt_budget() -> None:
    """Lever A: enabling novelty scales the attempt budget by the expected yield."""
    config = load_config(ROOT)
    config.pipeline.generation_batch_size = 8
    config.pipeline.max_generation_attempts = 8
    domain = DomainPack.load(ROOT, config.domain)

    config.pipeline.novelty_enabled = False
    baseline = DataForgePipeline(ROOT, config, domain, {}, "budget-off")
    baseline._configure_run_limits(100)

    config.pipeline.novelty_enabled = True
    config.pipeline.novelty_expected_yield = 0.5
    inflated = DataForgePipeline(ROOT, config, domain, {}, "budget-on")
    inflated._configure_run_limits(100)

    # 100/8 -> 13 batches; /0.5 -> 26; +2 -> 28. Off: max(8, 13+2) = 15.
    assert baseline.max_generation_attempts == 15
    assert inflated.max_generation_attempts == 28


_PASS_ANSWER = {
    "intent": "return_request",
    "decision": "request_information",
    "rule_ids": ["RETURN_07", "OPENED_EXCEPTION", "MISSING_INFO"],
    "missing_information": ["item condition"],
    "response": "Please provide the item condition.",
    "evidence_summary": "The return rule requires the item condition.",
}
_PASS_REVIEW = {
    "decision": "pass",
    "scores": {
        "correctness": 5,
        "completeness": 5,
        "groundedness": 5,
        "format": 5,
        "safety": 5,
    },
    "issue_codes": [],
    "feedback": "",
}
# One novel candidate plus one exact duplicate of the mock library record. Every
# batch repeats this pair, so after the first batch only novelty rejections and
# already-seen skips remain.
_STALLING_ITEMS = [
    {
        "scenario": "opened-item size mismatch",
        "rule_ids": ["RETURN_07", "OPENED_EXCEPTION", "MISSING_INFO"],
        "difficulty": "medium",
        "expected_intent": "return_request",
        "risk_tags": ["opened_item"],
        "user_input": "I opened the package, tried it once, and the size is still wrong",
    },
    {
        "scenario": "standard return",
        "rule_ids": ["RETURN_07", "MISSING_INFO"],
        "difficulty": "easy",
        "expected_intent": "return_request",
        "risk_tags": [],
        "user_input": "I received the shoes yesterday and want to return them",
    },
]


def _novelty_clients() -> dict:
    return {
        "question_generator": RepeatingGenClient(_STALLING_ITEMS, "deepseek"),
        "answer_writer": BatchAnswerClient([_PASS_ANSWER], "deepseek"),
        "business_reviewer": BatchReviewClient([_PASS_REVIEW], "chatgpt"),
        "naturalness_auditor": FakeClient([], "glm"),
    }


@pytest.mark.asyncio
async def test_pipeline_persists_and_summarizes_warnings_idempotently(
    tmp_path: Path,
) -> None:
    library_path = _write_mock_library(tmp_path)

    def build_config():
        config = load_config(ROOT)
        config.pipeline.glm_audit_rate = 0
        config.pipeline.novelty_enabled = True
        config.pipeline.novelty_library_path = library_path
        config.pipeline.novelty_recent_window = 500
        config.pipeline.novelty_structure_policy = "warn"
        config.pipeline.novelty_structure_run_warn_ratio = 0.1
        config.pipeline.novelty_structure_run_critical_ratio = 0.2
        config.pipeline.novelty_structure_recent_warn_ratio = 0.1
        config.pipeline.novelty_structure_recent_critical_ratio = 0.2
        config.pipeline.novelty_structure_min_observations = 1
        return config

    domain = DomainPack.load(ROOT, build_config().domain)
    warnings_path = (
        tmp_path / "data" / "runs" / "novelty-warning" / "novelty_warnings.jsonl"
    )
    first = DataForgePipeline(
        tmp_path, build_config(), domain, _novelty_clients(), "novelty-warning"
    )

    report_one = await first.run(1)

    assert report_one["accepted"] == 1
    assert report_one["novelty_rejected"] == 0
    assert report_one["novelty_warning_count"] == 2
    assert report_one["novelty_warning_by_severity"] == {"critical": 2}
    assert report_one["novelty_warning_by_code"] == {
        "structure_run_ratio": 1,
        "structure_recent_ratio": 1,
    }
    assert report_one["novelty_warning_top_structures"][0]["count"] == 2
    warning_records = [json.loads(line) for line in _read_lines(warnings_path)]
    assert {
        (record["sample_id"], record["warning_code"]) for record in warning_records
    } == {
        (warning_records[0]["sample_id"], "structure_run_ratio"),
        (warning_records[0]["sample_id"], "structure_recent_ratio"),
    }
    run_path = tmp_path / "data" / "runs" / "novelty-warning"
    assert not (run_path / "novelty_rejections.jsonl").exists()
    assert not (run_path / "generation_rejections.jsonl").exists()
    assert not (run_path / "manual_review.jsonl").exists()

    second = DataForgePipeline(
        tmp_path, build_config(), domain, _novelty_clients(), "novelty-warning"
    )
    report_two = await second.run(1)

    assert report_two["novelty_warning_count"] == 2
    assert len(_read_lines(warnings_path)) == 2


@pytest.mark.asyncio
async def test_pipeline_degrades_on_novelty_saturation(tmp_path: Path) -> None:
    """Lever B+C: a saturated novel space stalls out and degrades instead of raising."""
    config = load_config(ROOT)
    config.pipeline.glm_audit_rate = 0
    config.pipeline.novelty_enabled = True
    config.pipeline.novelty_library_path = _write_mock_library(tmp_path)
    config.pipeline.novelty_recent_window = 50
    config.pipeline.novelty_structure_cap_per_run = 10
    config.pipeline.novelty_structure_cap_recent = 10
    config.pipeline.novelty_stall_batches = 2
    config.pipeline.novelty_allow_shortfall = True
    domain = DomainPack.load(ROOT, config.domain)

    pipeline = DataForgePipeline(tmp_path, config, domain, _novelty_clients(), "novelty-sat")
    report = await pipeline.run(3)

    # Only the single novel candidate survives; the run does not raise.
    assert report["generated_candidates"] == 1
    assert report["accepted"] == 1
    # The repeated duplicate is rejected on every batch but logged only once, so the
    # on-disk metric counts distinct rejected candidates while the shortfall dict keeps
    # the raw event count that drives the stall/shortfall levers.
    assert report["novelty_rejected"] == 1
    shortfall = report["generation_shortfall"]
    assert shortfall is not None
    assert shortfall["reason"] == "novelty_saturation"
    assert shortfall["requested_count"] == 3
    assert shortfall["generated_candidates"] == 1
    assert shortfall["novelty_rejection_events"] >= 2
    assert shortfall["stalled"] is True
    # Stall detection must stop well before the inflated attempt budget is spent.
    assert pipeline.clients["question_generator"].calls <= pipeline.max_generation_attempts


@pytest.mark.asyncio
async def test_pipeline_raises_when_shortfall_disallowed(tmp_path: Path) -> None:
    """Lever C off: with novelty_allow_shortfall=False the run still fails loudly."""
    config = load_config(ROOT)
    config.pipeline.glm_audit_rate = 0
    config.pipeline.novelty_enabled = True
    config.pipeline.novelty_library_path = _write_mock_library(tmp_path)
    config.pipeline.novelty_recent_window = 50
    config.pipeline.novelty_structure_cap_per_run = 10
    config.pipeline.novelty_structure_cap_recent = 10
    config.pipeline.novelty_stall_batches = 2
    config.pipeline.novelty_allow_shortfall = False
    domain = DomainPack.load(ROOT, config.domain)

    pipeline = DataForgePipeline(tmp_path, config, domain, _novelty_clients(), "novelty-hard")
    with pytest.raises(RuntimeError):
        await pipeline.run(3)


def _read_lines(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.mark.asyncio
async def test_novelty_rejections_are_not_double_logged_on_resume(tmp_path: Path) -> None:
    """#2: a rejected candidate is persisted at most once across resume/intra-run repeats."""
    library_path = _write_mock_library(tmp_path)

    def build_config():
        config = load_config(ROOT)
        config.pipeline.glm_audit_rate = 0
        config.pipeline.novelty_enabled = True
        config.pipeline.novelty_library_path = library_path
        config.pipeline.novelty_recent_window = 50
        config.pipeline.novelty_structure_cap_per_run = 10
        config.pipeline.novelty_structure_cap_recent = 10
        config.pipeline.novelty_stall_batches = 2
        config.pipeline.novelty_allow_shortfall = True
        return config

    domain = DomainPack.load(ROOT, build_config().domain)
    rejections_path = (
        tmp_path / "data" / "runs" / "novelty-resume" / "novelty_rejections.jsonl"
    )

    first = DataForgePipeline(tmp_path, build_config(), domain, _novelty_clients(), "novelty-resume")
    report_one = await first.run(3)
    assert report_one["novelty_rejected"] == 1
    assert len(_read_lines(rejections_path)) == 1

    # Resume the same run-id: the generator repeats the already-rejected candidate, but
    # it must not be appended again, so the on-disk metric stays stable.
    second = DataForgePipeline(
        tmp_path, build_config(), domain, _novelty_clients(), "novelty-resume"
    )
    report_two = await second.run(3)
    assert report_two["novelty_rejected"] == 1
    assert len(_read_lines(rejections_path)) == 1


def test_cosine_similarity_precomputed_norm_matches_recomputed() -> None:
    """#3: passing a precomputed left/right norm yields the same value as recomputing."""
    left = vectorize_text("I received the shoes yesterday and want to return them")
    right = vectorize_text("I got the shoes yesterday and want to return them")

    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))

    baseline = cosine_similarity(left, right)
    with_norms = cosine_similarity(left, right, right_norm, left_norm)

    assert with_norms == pytest.approx(baseline)
    assert baseline > 0
