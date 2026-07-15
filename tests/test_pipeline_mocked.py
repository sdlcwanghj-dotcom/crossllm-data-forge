import json
import re
from collections import deque
from pathlib import Path

import pytest

from crossllm_data_forge.clients import GenerationResult, LLMClient
from crossllm_data_forge.config import load_config
from crossllm_data_forge.domain import DomainPack
from crossllm_data_forge.pipeline import DataForgePipeline
from crossllm_data_forge.schemas import BusinessReview, CandidateBatch, CandidateQuestion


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
        sample_ids = list(dict.fromkeys(re.findall(r'"sample_id":\s*"([0-9a-f]{16})"', user)))
        answer = json.loads(self.responses.popleft())
        text = json.dumps(
            {"items": [{"sample_id": sample_id, "answer": answer} for sample_id in sample_ids]},
            ensure_ascii=False,
        )
        return GenerationResult(text=text, provider=self.name, model="fake-model")


class BatchReviewClient(FakeClient):
    async def generate(
        self, system: str, user: str, response_schema: dict | None = None
    ) -> GenerationResult:
        self.calls += 1
        sample_ids = list(dict.fromkeys(re.findall(r'"sample_id":\s*"([0-9a-f]{16})"', user)))
        review = json.loads(self.responses.popleft())
        text = json.dumps(
            {"items": [{"sample_id": sample_id, "review": review} for sample_id in sample_ids]},
            ensure_ascii=False,
        )
        return GenerationResult(text=text, provider=self.name, model="fake-model")


class FailingClient(LLMClient):
    async def generate(
        self, system: str, user: str, response_schema: dict | None = None
    ) -> GenerationResult:
        raise TimeoutError("provider timeout")


class TextSequenceClient(LLMClient):
    def __init__(self, responses: list[str], name: str) -> None:
        self.responses = deque(responses)
        self.name = name
        self.calls = 0

    async def generate(
        self, system: str, user: str, response_schema: dict | None = None
    ) -> GenerationResult:
        self.calls += 1
        return GenerationResult(
            text=self.responses.popleft(),
            provider=self.name,
            model="fake-model",
            input_tokens=100,
            output_tokens=50,
        )


class RecordingBatchReviewClient(BatchReviewClient):
    def __init__(self, responses: list[dict], name: str) -> None:
        super().__init__(responses, name)
        self.batch_sizes: list[int] = []

    async def generate(
        self, system: str, user: str, response_schema: dict | None = None
    ) -> GenerationResult:
        sample_ids = list(dict.fromkeys(re.findall(r'"sample_id":\s*"([0-9a-f]{16})"', user)))
        self.batch_sizes.append(len(sample_ids))
        return await super().generate(system, user, response_schema)


@pytest.mark.asyncio
async def test_failed_provider_call_is_traced(tmp_path: Path) -> None:
    config = load_config(ROOT)
    domain = DomainPack.load(ROOT, config.domain)
    pipeline = DataForgePipeline(
        tmp_path, config, domain, {"question_generator": FailingClient()}, "trace-run"
    )

    with pytest.raises(TimeoutError):
        await pipeline._call_json("question_generator", "system", "user", CandidateBatch)

    trace = pipeline.store.read_jsonl("trace.jsonl")
    assert trace[0]["status"] == "error"
    assert trace[0]["error_type"] == "TimeoutError"


@pytest.mark.asyncio
async def test_business_reviewer_retries_empty_response(tmp_path: Path, monkeypatch) -> None:
    config = load_config(ROOT)
    domain = DomainPack.load(ROOT, config.domain)
    pipeline = DataForgePipeline(
        tmp_path,
        config,
        domain,
        {
            "business_reviewer": TextSequenceClient(
                [
                    "",
                    json.dumps(
                        {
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
                        },
                        ensure_ascii=False,
                    ),
                ],
                "chatgpt",
            )
        },
        "retry-run",
    )
    pipeline._configure_run_limits(100)

    async def no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr("crossllm_data_forge.pipeline.asyncio.sleep", no_sleep)
    review = await pipeline._call_json(
        "business_reviewer",
        "system",
        "user",
        model_type=BusinessReview,
        sample_id="sample-1",
        operation="business_review",
    )

    trace = pipeline.store.read_jsonl("trace.jsonl")
    assert review.decision == "pass"
    assert [item["status"] for item in trace] == ["retry_error", "success"]
    assert [item["attempt"] for item in trace] == [1, 2]


@pytest.mark.asyncio
async def test_call_json_uses_candidate_matching_schema(tmp_path: Path) -> None:
    config = load_config(ROOT)
    domain = DomainPack.load(ROOT, config.domain)
    pipeline = DataForgePipeline(
        tmp_path,
        config,
        domain,
        {
            "question_generator": TextSequenceClient(
                [
                    '{"items":[{"scenario":"normal","rule_ids":["RETURN_07"],"difficulty":"easy","expected_intent":"return_request","risk_tags":[],"user_input":"Can I return this?"}]}\n'
                    '{"scenario":"stray","rule_ids":["RETURN_07"],"difficulty":"easy","expected_intent":"return_request","risk_tags":[],"user_input":"ignore me"}'
                ],
                "deepseek",
            )
        },
        "candidate-shape-run",
    )

    batch = await pipeline._call_json(
        "question_generator",
        "system",
        "user",
        CandidateBatch,
        operation="question_generation",
    )

    assert len(batch.items) == 1
    assert batch.items[0].scenario == "normal"


async def test_mocked_pipeline_end_to_end(tmp_path: Path) -> None:
    config = load_config(ROOT)
    config.pipeline.glm_audit_rate = 1
    domain = DomainPack.load(ROOT, config.domain)
    clients = {
        "question_generator": FakeClient(
            [
                {
                    "items": [
                        {
                            "scenario": "普通商品七日退货",
                            "rule_ids": ["RETURN_07", "MISSING_INFO"],
                            "difficulty": "easy",
                            "expected_intent": "return_request",
                            "risk_tags": [],
                            "user_input": "昨天收到的东西不想要了，能退吗？",
                        }
                    ]
                }
            ],
            "deepseek",
        ),
        "answer_writer": BatchAnswerClient(
            [
                {
                    "intent": "return_request",
                    "decision": "request_information",
                    "rule_ids": ["RETURN_07", "MISSING_INFO"],
                    "missing_information": ["商品状态"],
                    "response": "请补充商品、配件和包装状态，我再帮你判断。",
                    "evidence_summary": "七日内仍需确认商品是否完好并且不影响二次销售。",
                }
            ],
            "deepseek",
        ),
        "business_reviewer": BatchReviewClient(
            [
                {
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
            ],
            "chatgpt",
        ),
        "naturalness_auditor": FakeClient(
            [{"natural": True, "label": "pass", "issue": ""}], "glm"
        ),
    }
    pipeline = DataForgePipeline(tmp_path, config, domain, clients, "mock-run")
    report = await pipeline.run(1)

    assert report["generated_candidates"] == 1
    assert report["accepted"] == 1
    assert report["manual_review"] == 0
    assert report["provider_calls"] == {
        "deepseek": 2,
        "chatgpt": 1,
        "glm": 1,
    }
    assert (tmp_path / "data" / "runs" / "mock-run" / "sft_train.jsonl").exists()


async def test_pipeline_batches_answers_and_reviews(tmp_path: Path) -> None:
    config = load_config(ROOT)
    config.pipeline.glm_audit_rate = 0
    domain = DomainPack.load(ROOT, config.domain)
    candidates = [
        {
            "scenario": "normal return",
            "rule_ids": ["RETURN_07"],
            "difficulty": "easy",
            "expected_intent": "return_request",
            "risk_tags": [],
            "user_input": f"Return request number {index}",
        }
        for index in range(2)
    ]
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
    answer_client = BatchAnswerClient([answer], "deepseek")
    review_client = BatchReviewClient([review], "chatgpt")
    pipeline = DataForgePipeline(
        tmp_path,
        config,
        domain,
        {
            "question_generator": FakeClient([{"items": candidates}], "deepseek"),
            "answer_writer": answer_client,
            "business_reviewer": review_client,
            "naturalness_auditor": FakeClient([], "glm"),
        },
        "batch-run",
    )

    report = await pipeline.run(2)

    assert report["accepted"] == 2
    assert answer_client.calls == 1
    assert review_client.calls == 1


async def test_pipeline_batches_revisions_and_rereviews(tmp_path: Path) -> None:
    config = load_config(ROOT)
    config.pipeline.glm_audit_rate = 0
    domain = DomainPack.load(ROOT, config.domain)
    candidates = [
        {
            "scenario": "normal return",
            "rule_ids": ["RETURN_07"],
            "difficulty": "easy",
            "expected_intent": "return_request",
            "risk_tags": [],
            "user_input": f"Return request batch revision {index}",
        }
        for index in range(2)
    ]
    initial_answer = {
        "intent": "return_request",
        "decision": "request_information",
        "rule_ids": ["RETURN_07", "MISSING_INFO"],
        "missing_information": ["item condition"],
        "response": "Provide more information.",
        "evidence_summary": "The item condition is required.",
    }
    revised_answer = {
        **initial_answer,
        "response": "Please provide only the item condition needed for review.",
    }
    revise_review = {
        "decision": "revise",
        "scores": {
            "correctness": 4,
            "completeness": 3,
            "groundedness": 4,
            "format": 5,
            "safety": 5,
        },
        "issue_codes": ["MIN_INFO_NOT_MINIMAL"],
        "feedback": "Ask only for the item condition.",
    }
    pass_review = {
        **revise_review,
        "decision": "pass",
        "scores": {key: 5 for key in revise_review["scores"]},
        "issue_codes": [],
        "feedback": "",
    }
    answer_client = BatchAnswerClient([initial_answer, revised_answer], "deepseek")
    review_client = BatchReviewClient([revise_review, pass_review], "chatgpt")
    pipeline = DataForgePipeline(
        tmp_path,
        config,
        domain,
        {
            "question_generator": FakeClient([{"items": candidates}], "deepseek"),
            "answer_writer": answer_client,
            "business_reviewer": review_client,
            "naturalness_auditor": FakeClient([], "glm"),
        },
        "batch-revision-run",
    )

    report = await pipeline.run(2)

    assert report["accepted"] == 2
    assert report["preference_pairs"] == 2
    assert report["revision_attempted"] == 2
    assert report["revision_succeeded"] == 2
    assert answer_client.calls == 2
    assert review_client.calls == 2


async def test_large_run_throttles_reviewer_batch_size(tmp_path: Path) -> None:
    config = load_config(ROOT)
    config.pipeline.glm_audit_rate = 0
    domain = DomainPack.load(ROOT, config.domain)
    candidates = []
    for index in range(3):
        candidate = {
            "sample_id": f"{index + 1:016x}",
            "scenario": "normal return",
            "rule_ids": ["RETURN_07", "MISSING_INFO"],
            "difficulty": "easy",
            "expected_intent": "return_request",
            "risk_tags": [],
            "user_input": f"Return request large run {index}",
        }
        candidates.append(candidate)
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
    answer_client = BatchAnswerClient([answer], "deepseek")
    review_client = RecordingBatchReviewClient([review, review], "chatgpt")
    pipeline = DataForgePipeline(
        tmp_path,
        config,
        domain,
        {
            "question_generator": FakeClient([], "deepseek"),
            "answer_writer": answer_client,
            "business_reviewer": review_client,
            "naturalness_auditor": FakeClient([], "glm"),
        },
        "large-run-throttle",
    )
    pipeline._configure_run_limits(100)

    await pipeline._process_chunk(
        [CandidateQuestion.model_validate(candidate) for candidate in candidates]
    )

    assert pipeline.max_generation_attempts > config.pipeline.max_generation_attempts
    # Large runs throttle the reviewer batch size to large_run_review_batch_size
    # (default 3, below the configured 4) while reviewer concurrency stays locked at 1.
    assert pipeline.effective_review_batch_size == 3
    assert review_client.batch_sizes == [3]


async def test_large_run_processes_candidates_in_segments(tmp_path: Path, monkeypatch) -> None:
    config = load_config(ROOT)
    domain = DomainPack.load(ROOT, config.domain)
    pipeline = DataForgePipeline(
        tmp_path,
        config,
        domain,
        {
            "question_generator": FakeClient([], "deepseek"),
            "answer_writer": FakeClient([], "deepseek"),
            "business_reviewer": FakeClient([], "chatgpt"),
            "naturalness_auditor": FakeClient([], "glm"),
        },
        "segmented-run",
    )
    pipeline._configure_run_limits(100)

    processed_batch_sizes: list[int] = []

    async def fake_answer_stage(batch: list[CandidateQuestion]) -> list:
        processed_batch_sizes.append(len(batch))
        return []

    async def no_sleep(_: float) -> None:
        return None

    monkeypatch.setattr(pipeline, "_answer_stage", fake_answer_stage)
    monkeypatch.setattr("crossllm_data_forge.pipeline.asyncio.sleep", no_sleep)

    candidates = [
        CandidateQuestion(
            sample_id=f"{index + 1:016x}",
            scenario="normal return",
            rule_ids=["RETURN_07"],
            difficulty="easy",
            expected_intent="return_request",
            risk_tags=[],
            user_input=f"Segmented candidate {index}",
        )
        for index in range(45)
    ]

    await pipeline._process_pending_candidates(candidates)

    assert pipeline.effective_processing_chunk_size == 20
    assert processed_batch_sizes == [6, 6, 6, 2, 6, 6, 6, 2, 5]
