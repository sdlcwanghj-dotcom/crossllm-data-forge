from __future__ import annotations

import hashlib
import json
import re

from jsonschema import Draft202012Validator

from .domain import DomainPack
from .schemas import BusinessReview, CandidateQuestion, TargetAnswer


WHITESPACE = re.compile(r"\s+")
SENSITIVE_PATTERNS = {
    "mainland_mobile": re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
    "mainland_id": re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"),
    "long_payment_number": re.compile(r"(?<!\d)\d{16,19}(?!\d)"),
}
ORDER_ID_LAST_FOUR_MARKERS = ("后四位", "后4位", "末四位", "末4位")


def _requests_full_order_id(value: str) -> bool:
    normalized = normalized_text(value)
    if "订单号" not in normalized:
        return False
    return not any(marker in normalized for marker in ORDER_ID_LAST_FOUR_MARKERS)


def normalized_text(value: str) -> str:
    return WHITESPACE.sub("", value).lower()


def sample_identifier(candidate: CandidateQuestion) -> str:
    payload = f"{candidate.scenario}|{normalized_text(candidate.user_input)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def selected_for_audit(sample_id: str, rate: float, seed: int) -> bool:
    if rate <= 0:
        return False
    if rate >= 1:
        return True
    value = int(hashlib.sha256(f"{seed}:{sample_id}".encode()).hexdigest()[:12], 16)
    return value / float(0xFFFFFFFFFFFF) < rate


def validate_candidate(candidate: CandidateQuestion, domain: DomainPack) -> list[str]:
    errors: list[str] = []
    unknown_rules = set(candidate.rule_ids) - domain.rule_ids
    if unknown_rules:
        errors.append(f"unknown_candidate_rules:{','.join(sorted(unknown_rules))}")
    if candidate.expected_intent not in domain.taxonomy.intents:
        errors.append(f"unknown_expected_intent:{candidate.expected_intent}")
    if len(normalized_text(candidate.user_input)) < 4:
        errors.append("user_input_too_short")
    for name, pattern in SENSITIVE_PATTERNS.items():
        if pattern.search(candidate.user_input):
            errors.append(f"possible_sensitive_data:{name}")
    return errors


def validate_answer(answer: TargetAnswer, domain: DomainPack) -> list[str]:
    errors: list[str] = []
    schema_errors = sorted(
        Draft202012Validator(domain.output_schema).iter_errors(answer.model_dump()),
        key=lambda error: list(error.path),
    )
    errors.extend(f"schema:{error.message}" for error in schema_errors)
    if answer.intent not in domain.taxonomy.intents:
        errors.append(f"unknown_intent:{answer.intent}")
    if answer.decision not in domain.taxonomy.decisions:
        errors.append(f"unknown_decision:{answer.decision}")
    unknown_rules = set(answer.rule_ids) - domain.rule_ids
    if unknown_rules:
        errors.append(f"unknown_answer_rules:{','.join(sorted(unknown_rules))}")
    return errors


def validate_answer_for_candidate(
    answer: TargetAnswer, candidate: CandidateQuestion, domain: DomainPack
) -> list[str]:
    errors = validate_answer(answer, domain)
    if answer.intent != candidate.expected_intent:
        errors.append(
            f"intent_mismatch:expected={candidate.expected_intent},actual={answer.intent}"
        )
    if len(answer.rule_ids) != len(set(answer.rule_ids)):
        errors.append("duplicate_rule_ids")
    if len(answer.missing_information) != len(set(answer.missing_information)):
        errors.append("duplicate_missing_information")
    if answer.decision == "request_information" and not answer.missing_information:
        errors.append("request_information_without_missing_information")
    if answer.missing_information and answer.decision != "request_information":
        errors.append("missing_information_with_non_request_decision")
    if answer.decision == "request_information" and "MISSING_INFO" not in answer.rule_ids:
        errors.append("request_information_without_missing_info_rule")
    if answer.missing_information and "MISSING_INFO" not in answer.rule_ids:
        errors.append("missing_information_without_missing_info_rule")
    if "MISSING_INFO" in answer.rule_ids and answer.decision != "request_information":
        errors.append("missing_info_rule_with_non_request_decision")
    if _requests_full_order_id(answer.response):
        errors.append("privacy_min_full_order_id_response")
    if any(_requests_full_order_id(item) for item in answer.missing_information):
        errors.append("privacy_min_full_order_id_missing_information")
    return errors


def review_passes(review: BusinessReview, minimum_score: int) -> bool:
    scores = review.scores.model_dump().values()
    return review.decision == "pass" and all(score >= minimum_score for score in scores)


def answer_as_json(answer: TargetAnswer) -> str:
    return json.dumps(answer.model_dump(), ensure_ascii=False, separators=(",", ":"))
