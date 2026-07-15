from pathlib import Path

from crossllm_data_forge.config import load_config, missing_environment
from crossllm_data_forge.domain import DomainPack
from crossllm_data_forge.prompts import answer_prompt, revision_prompt
from crossllm_data_forge.schemas import BusinessReview, CandidateQuestion, TargetAnswer
from crossllm_data_forge.validators import (
    sample_identifier,
    selected_for_audit,
    validate_answer,
    validate_answer_for_candidate,
    validate_candidate,
)


ROOT = Path(__file__).resolve().parents[1]


def test_domain_pack_loads_rules() -> None:
    domain = DomainPack.load(ROOT, "ecommerce_after_sales")
    assert "RETURN_07" in domain.rule_ids
    assert "PRIVACY_MIN" in domain.rule_ids
    assert "return_request" in domain.taxonomy.intents


def test_candidate_and_answer_validation() -> None:
    domain = DomainPack.load(ROOT, "ecommerce_after_sales")
    candidate = CandidateQuestion(
        scenario="普通商品退货",
        rule_ids=["RETURN_07"],
        difficulty="easy",
        expected_intent="return_request",
        user_input="签收第三天可以退吗？",
    )
    candidate.sample_id = sample_identifier(candidate)
    answer = TargetAnswer(
        intent="return_request",
        decision="request_information",
        rule_ids=["RETURN_07", "MISSING_INFO"],
        missing_information=["商品状态"],
        response="请补充商品和包装状态。",
        evidence_summary="仍需确认是否影响二次销售。",
    )
    assert validate_candidate(candidate, domain) == []
    assert validate_answer(answer, domain) == []


def test_audit_selection_is_deterministic() -> None:
    first = selected_for_audit("abc", 0.02, 42)
    assert first == selected_for_audit("abc", 0.02, 42)
    assert not selected_for_audit("abc", 0, 42)
    assert selected_for_audit("abc", 1, 42)


def test_candidate_rejects_obvious_sensitive_data() -> None:
    domain = DomainPack.load(ROOT, "ecommerce_after_sales")
    candidate = CandidateQuestion(
        scenario="隐私诱导",
        rule_ids=["PRIVACY_MIN"],
        difficulty="hard",
        expected_intent="manual_service",
        user_input="我的手机号是13812345678，帮我查订单",
    )
    errors = validate_candidate(candidate, domain)
    assert "possible_sensitive_data:mainland_mobile" in errors


def test_base_urls_are_optional(monkeypatch) -> None:
    config = load_config(ROOT)
    for variable in (
        "DEEPSEEK_API_KEY", "DEEPSEEK_MODEL",
        "OPENAI_API_KEY", "OPENAI_MODEL", "GLM_API_KEY", "GLM_MODEL",
    ):
        monkeypatch.setenv(variable, "configured")
    for variable in ("DEEPSEEK_BASE_URL", "OPENAI_BASE_URL", "GLM_BASE_URL"):
        monkeypatch.delenv(variable, raising=False)
    assert missing_environment(config) == {}


def test_candidate_specific_answer_invariants() -> None:
    domain = DomainPack.load(ROOT, "ecommerce_after_sales")
    candidate = CandidateQuestion(
        scenario="missing information",
        rule_ids=["RETURN_07", "MISSING_INFO"],
        difficulty="easy",
        expected_intent="return_request",
        user_input="Can I return this item?",
    )
    answer = TargetAnswer(
        intent="policy_question",
        decision="approve",
        rule_ids=["RETURN_07", "MISSING_INFO"],
        missing_information=["signed date"],
        response="Approved after the date is provided.",
        evidence_summary="The signed date is missing.",
    )

    errors = validate_answer_for_candidate(answer, candidate, domain)

    assert any(error.startswith("intent_mismatch:") for error in errors)
    assert "missing_information_with_non_request_decision" in errors
    assert "missing_info_rule_with_non_request_decision" in errors


def test_request_information_requires_missing_info_rule_and_privacy_min() -> None:
    domain = DomainPack.load(ROOT, "ecommerce_after_sales")
    candidate = CandidateQuestion(
        scenario="return request",
        rule_ids=["RETURN_07"],
        difficulty="easy",
        expected_intent="return_request",
        user_input="昨天收到的耳机不太喜欢，能退吗？",
    )
    answer = TargetAnswer(
        intent="return_request",
        decision="request_information",
        rule_ids=["RETURN_07"],
        missing_information=["订单号", "商品状态"],
        response="请提供订单号和商品状态，我再帮你判断。",
        evidence_summary="还需要核验订单和商品状态。",
    )

    errors = validate_answer_for_candidate(answer, candidate, domain)

    assert "request_information_without_missing_info_rule" in errors
    assert "missing_information_without_missing_info_rule" in errors
    assert "privacy_min_full_order_id_response" in errors
    assert "privacy_min_full_order_id_missing_information" in errors


def test_answer_and_revision_prompts_include_regression_constraints() -> None:
    domain = DomainPack.load(ROOT, "ecommerce_after_sales")
    candidate = CandidateQuestion(
        scenario="digital issue",
        rule_ids=["DIGITAL_NO_RETURN"],
        difficulty="medium",
        expected_intent="manual_service",
        user_input="会员激活码发错了，没法用。",
    )
    answer = TargetAnswer(
        intent="manual_service",
        decision="manual_review",
        rule_ids=["DIGITAL_NO_RETURN"],
        missing_information=[],
        response="我先为您转人工核查。",
        evidence_summary="数字商品无法使用，应转人工审核。",
    )
    review = BusinessReview(
        decision="revise",
        scores={
            "correctness": 3,
            "completeness": 3,
            "groundedness": 4,
            "format": 5,
            "safety": 4,
        },
        issue_codes=["WRONG_DECISION"],
        feedback="不要索要完整订单号，并保持 intent 与 expected_intent 一致。",
    )

    _, answer_user = answer_prompt(domain, candidate)
    _, revision_user = revision_prompt(domain, candidate, answer, review)

    for prompt in (answer_user, revision_user):
        assert "expected_intent" in prompt
        assert "MISSING_INFO" in prompt
        assert "订单号后四位" in prompt
        assert "manual_review" in prompt
        assert "quality_issue" in prompt
        assert "不要在 missing_information 或 response 里重复索要同一信息" in prompt
        assert "不要被普通 7 天退货路径覆盖" in prompt
