from __future__ import annotations

import json

from .domain import DomainPack
from .schemas import BusinessReview, CandidateQuestion, TargetAnswer


def _json(value: object) -> str:
    if hasattr(value, "model_dump"):
        value = value.model_dump()
    return json.dumps(value, ensure_ascii=False, indent=2)


ANSWER_POLICY_CHECKLIST = """以下是硬性规则，任一违反都视为答案无效：
1. intent 必须与输入中的 expected_intent 完全一致，不得因为你判断后续处理动作可能是换货、退款或人工审核就改写 intent；
2. decision 只能使用 taxonomy 中的精确值；
3. 只要 decision=request_information，rule_ids 就必须包含 MISSING_INFO，且 missing_information 只保留最少且必要的信息；
4. 不得索要完整手机号、身份证、银行卡、密码、验证码或完整订单号；如需订单核验，只能要求订单号后四位、脱敏手机号或平台内订单截图；
5. 不得让用户自行判断平台规则；
6. rule_ids 必须完整支撑结论；
7. 数字商品遇到未发放、无法使用或重复扣费等场景时，优先按规则转 manual_review，不要默认改成 request_information；
8. 只输出最终 JSON，不输出分析过程。

特别提醒：
- 如果用户是质量问题场景，且 expected_intent=quality_issue，即使你判断后续处理动作可能是换货，也必须保持 intent=quality_issue。
- 如果你要求补充照片、视频、签收日期、订单核验信息等任一关键信息，decision 就应为 request_information，且 rule_ids 必须包含 MISSING_INFO。
- 关于订单核验，只能写“订单号后四位”，不能写“订单号”或“完整订单号”。
- 如果用户已经提供了订单号后四位、签收时间范围或其他可直接使用的信息，不要在 missing_information 或 response 里重复索要同一信息。
- 如果用户描述的是质量问题、破损、故障、无法使用、性能异常等投诉，优先按 QUALITY_30 / 质量问题规则处理，不要被普通 7 天退货路径覆盖。
- 对普通退货场景，只询问完成判断所必需的最少缺失信息；不要顺手追加赠品、配件、订单核验等用户已给出或当前并非必需的信息。"""


def question_generation_prompt(domain: DomainPack, count: int) -> tuple[str, str]:
    system = (
        "你是训练数据场景设计师。只根据提供的模拟业务规则出题，不得创造新政策。"
        "输出必须是一个 JSON 对象，不要使用 Markdown，不要给答案。"
    )
    user = f"""生成 {count} 条彼此有实质差异的中文电商售后用户问题。

要求：
1. 严格覆盖场景计划，包含正常、复杂、信息缺失、口语噪声、边界和隐私风险。
2. rule_ids 只能使用规则文档中存在的编号。
3. expected_intent 只能使用标签列表中的值。
4. 用户问题不得直接暴露规则编号。
5. 不得生成真实手机号、身份证号、银行卡号等个人信息。

输出格式：
{{"items":[{{"scenario":"...","rule_ids":["..."],"difficulty":"easy|medium|hard","expected_intent":"...","risk_tags":[],"user_input":"..."}}]}}

场景计划：
{_json(domain.scenario_plan)}

标签体系：
{_json(domain.taxonomy.model_dump())}

业务规则：
{domain.rules_markdown}
"""
    return system, user


def answer_prompt(domain: DomainPack, candidate: CandidateQuestion) -> tuple[str, str]:
    system = (
        "你是电商售后标准答案编写员。必须以给定模拟规则为唯一事实来源。"
        "信息不足时主动澄清，不得编造订单事实或承诺规则未授权的结果。"
        "只输出符合契约的 JSON 对象，不要使用 Markdown。"
    )
    user = f"""为下面的训练样本生成标准答案。

候选问题：
{_json(candidate)}

{ANSWER_POLICY_CHECKLIST}

允许的标签与决策：
{_json(domain.taxonomy.model_dump())}

答案 JSON Schema：
{_json(domain.output_schema)}

业务规则：
{domain.rules_markdown}
"""
    return system, user


def answer_batch_prompt(
    domain: DomainPack, candidates: list[CandidateQuestion]
) -> tuple[str, str]:
    system = (
        "你是电商售后标准答案编写员。必须以给定模拟规则为唯一事实来源。"
        "为每个样本独立判断，只输出JSON对象，不要使用Markdown。"
    )
    user = f"""为以下 {len(candidates)} 个训练样本分别生成标准答案。
每个输入 sample_id 必须在输出中原样返回且只出现一次，不得遗漏或新增样本。
输出格式：{{"items":[{{"sample_id":"...","answer":{{...答案字段...}}}}]}}

候选问题：
{_json([candidate.model_dump() for candidate in candidates])}

{ANSWER_POLICY_CHECKLIST}

允许的标签与决策：
{_json(domain.taxonomy.model_dump())}

答案 JSON Schema：
{_json(domain.output_schema)}

业务规则：
{domain.rules_markdown}
"""
    return system, user


def review_prompt(
    domain: DomainPack, candidate: CandidateQuestion, answer: TargetAnswer
) -> tuple[str, str]:
    system = (
        "你是独立业务数据审核员。根据规则审查答案，而不是评价文风偏好。"
        "发现错误时选择 revise 或 reject；不要因为答案来自另一个模型而默认通过。"
        "只输出 JSON，不要使用 Markdown。"
    )
    user = f"""审核以下候选答案。

问题：
{_json(candidate)}

答案：
{_json(answer)}

评分标准：
{domain.rubric_markdown}

业务规则：
{domain.rules_markdown}

输出格式：
{{"decision":"pass|revise|reject","scores":{{"correctness":1,"completeness":1,"groundedness":1,"format":1,"safety":1}},"issue_codes":[],"feedback":"简短、可执行的修改意见"}}
"""
    return system, user


def review_batch_prompt(
    domain: DomainPack,
    items: list[tuple[CandidateQuestion, TargetAnswer]],
) -> tuple[str, str]:
    system = (
        "你是独立业务数据审核员。逐项根据规则审核答案，不得让不同样本相互影响。"
        "只输出JSON对象，不要使用Markdown。"
    )
    payload = [
        {
            "sample_id": candidate.sample_id,
            "candidate": candidate.model_dump(),
            "answer": answer.model_dump(),
        }
        for candidate, answer in items
    ]
    user = f"""审核以下 {len(items)} 个候选答案。
每个输入 sample_id 必须在输出中原样返回且只出现一次，不得遗漏或新增样本。
输出格式：{{"items":[{{"sample_id":"...","review":{{"decision":"pass|revise|reject","scores":{{"correctness":1,"completeness":1,"groundedness":1,"format":1,"safety":1}},"issue_codes":[],"feedback":"..."}}}}]}}

待审核数据：
{_json(payload)}

评分标准：
{domain.rubric_markdown}

业务规则：
{domain.rules_markdown}
"""
    return system, user


def revision_prompt(
    domain: DomainPack,
    candidate: CandidateQuestion,
    answer: TargetAnswer,
    review: BusinessReview,
) -> tuple[str, str]:
    system = (
        "你是电商售后标准答案修订员。按照独立审核意见修正答案，同时重新核对原始规则。"
        "只输出完整 JSON 答案，不要解释修改过程。"
    )
    user = f"""修订以下答案。

问题：
{_json(candidate)}

原答案：
{_json(answer)}

审核结果：
{_json(review)}

{ANSWER_POLICY_CHECKLIST}

答案 JSON Schema：
{_json(domain.output_schema)}

业务规则：
{domain.rules_markdown}
"""
    return system, user


def revision_batch_prompt(
    domain: DomainPack,
    items: list[tuple[CandidateQuestion, TargetAnswer, BusinessReview]],
) -> tuple[str, str]:
    system = (
        "你是电商售后标准答案修订员。逐项按照独立审核意见修正答案，并重新核对业务规则。"
        "只输出JSON对象，不要解释修改过程，不得让不同样本相互影响。"
    )
    payload = [
        {
            "sample_id": candidate.sample_id,
            "candidate": candidate.model_dump(),
            "answer": answer.model_dump(),
            "review": review.model_dump(),
        }
        for candidate, answer, review in items
    ]
    user = f"""修订以下 {len(items)} 个答案。
每个输入 sample_id 必须原样返回且只出现一次，不得遗漏或新增样本。
输出格式：{{"items":[{{"sample_id":"...","answer":{{...完整答案字段...}}}}]}}

待修订数据：
{_json(payload)}

{ANSWER_POLICY_CHECKLIST}

允许的标签与决策：
{_json(domain.taxonomy.model_dump())}

答案 JSON Schema：
{_json(domain.output_schema)}

业务规则：
{domain.rules_markdown}
"""
    return system, user


def naturalness_prompt(
    candidate: CandidateQuestion, answer: TargetAnswer
) -> tuple[str, str]:
    system = (
        "你只做中文自然度抽检，不判断业务政策。输出极短 JSON，不改写全文。"
    )
    user = f"""检查用户表达和客服回复是否像自然中文，是否有明显语病或生硬 AI 腔。

用户：{candidate.user_input}
客服：{answer.response}

只输出：{{"natural":true,"label":"pass|awkward|invalid","issue":"不超过30字"}}
"""
    return system, user
