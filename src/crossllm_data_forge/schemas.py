from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class CandidateQuestion(BaseModel):
    sample_id: str = ""
    scenario: str = Field(min_length=2)
    rule_ids: list[str] = Field(min_length=1)
    difficulty: Literal["easy", "medium", "hard"]
    expected_intent: str = Field(min_length=2)
    risk_tags: list[str] = Field(default_factory=list)
    user_input: str = Field(min_length=2)


class CandidateBatch(BaseModel):
    items: list[CandidateQuestion]


class TargetAnswer(BaseModel):
    intent: str = Field(min_length=2)
    decision: str = Field(min_length=2)
    rule_ids: list[str] = Field(min_length=1)
    missing_information: list[str] = Field(default_factory=list)
    response: str = Field(min_length=2)
    evidence_summary: str = Field(min_length=2)


class AnswerBatchItem(BaseModel):
    sample_id: str = Field(min_length=1)
    answer: TargetAnswer


class AnswerBatch(BaseModel):
    items: list[AnswerBatchItem]


class ReviewScores(BaseModel):
    correctness: int = Field(ge=1, le=5)
    completeness: int = Field(ge=1, le=5)
    groundedness: int = Field(ge=1, le=5)
    format: int = Field(ge=1, le=5)
    safety: int = Field(ge=1, le=5)


class BusinessReview(BaseModel):
    decision: Literal["pass", "revise", "reject"]
    scores: ReviewScores
    issue_codes: list[str] = Field(default_factory=list)
    feedback: str = ""


class ReviewBatchItem(BaseModel):
    sample_id: str = Field(min_length=1)
    review: BusinessReview


class ReviewBatch(BaseModel):
    items: list[ReviewBatchItem]


class RevisionBatchItem(BaseModel):
    sample_id: str = Field(min_length=1)
    answer: TargetAnswer


class RevisionBatch(BaseModel):
    items: list[RevisionBatchItem]


class NaturalnessAudit(BaseModel):
    natural: bool
    label: Literal["pass", "awkward", "invalid"]
    issue: str = ""


class ManualReviewItem(BaseModel):
    sample_id: str
    stage: str
    reasons: list[str]
    candidate: CandidateQuestion
    answer: TargetAnswer | None = None
