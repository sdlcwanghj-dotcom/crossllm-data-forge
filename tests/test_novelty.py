import json
import re
from collections import deque
from pathlib import Path

import pytest

from crossllm_data_forge.clients import GenerationResult, LLMClient
from crossllm_data_forge.config import load_config
from crossllm_data_forge.domain import DomainPack
from crossllm_data_forge.novelty import NoveltyIndex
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


def test_novelty_index_rejects_same_run_structure_over_cap() -> None:
    index = NoveltyIndex(
        structure_cap_per_run=2,
        structure_cap_recent=10,
        similarity_reject=0.999,
        similarity_structure_reject=0.999,
    )
    existing = [
        make_candidate("Return request one"),
        make_candidate("Return request two"),
    ]
    index.seed_current_run(existing, "run-1")

    decision = index.evaluate(make_candidate("Return request three"))

    assert not decision.accepted
    assert decision.reason == "structure_cap_per_run"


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
