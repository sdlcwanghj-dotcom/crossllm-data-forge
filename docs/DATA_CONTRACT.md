# Data Contract

## Candidate question

```json
{
  "sample_id": "sha256-prefix",
  "scenario": "已拆封普通商品申请退货",
  "rule_ids": ["RETURN_07", "OPENED_EXCEPTION"],
  "difficulty": "hard",
  "expected_intent": "return_request",
  "risk_tags": ["opened_item"],
  "user_input": "拆开试了一次，不合适还能退吗？"
}
```

`sample_id` is a stable hash of scenario plus normalized input. It supports exact semantic-template dedupe and resume. It is not a globally unique business identifier.

## Target answer

```json
{
  "intent": "return_request",
  "decision": "request_information",
  "rule_ids": ["RETURN_07", "OPENED_EXCEPTION", "MISSING_INFO"],
  "missing_information": ["签收时间", "商品类别", "使用和商品状态"],
  "response": "请补充签收时间、商品类别以及是否使用或影响二次销售，我再帮你判断。",
  "evidence_summary": "普通商品需同时满足七日时限和不影响二次销售；当前信息不足。"
}
```

The answer must match `domain/<domain>/output_schema.json`. `evidence_summary` is a concise, externally auditable rationale. Do not request or store hidden chain-of-thought.

## SFT export

`sft_train.jsonl` uses a portable messages representation:

```json
{
  "sample_id": "...",
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "{...}"}
  ],
  "metadata": {
    "domain": "ecommerce_after_sales",
    "rule_ids": ["RETURN_07"],
    "review_scores": {"correctness": 5},
    "revision_count": 0,
    "glm_audited": false
  }
}
```

Provider-specific fine-tuning formats should be derived from this file in a separate conversion step. Do not weaken the canonical contract to fit one provider.

## Preference export

`preference_pairs.jsonl` is created only when an answer fails review, is revised, and the revision passes:

```json
{
  "sample_id": "...",
  "prompt": "用户问题",
  "chosen": "修订后的 JSON 答案",
  "rejected": "修订前的 JSON 答案",
  "metadata": {}
}
```

These are model-derived preferences, not human gold labels. Keep that provenance in downstream experiments.

## Novelty rejection

`novelty_rejections.jsonl` is written only when candidate novelty filtering is enabled (`novelty_enabled: true`) and a candidate is rejected at the generation stage:

```json
{
  "sample_id": "...",
  "reason": "similarity_reject",
  "top_similarity": 0.9734,
  "matched_sample_id": "library-00000001",
  "matched_source_run_id": "history-run",
  "matched_scenario": "standard return",
  "matched_user_input": "...",
  "exact_key": "scenario|normalized-input",
  "structure_key": "scenario|intent|sorted-rule-ids",
  "candidate": {"...": "the rejected CandidateQuestion"}
}
```

`reason` is one of `exact_duplicate`, `structure_cap_per_run`, `structure_cap_recent`, `similarity_reject` or `similarity_structure_reject`. These are deterministic dedupe rejections, not business-quality failures, and are kept separate from `manual_review.jsonl` and `generation_rejections.jsonl`.

## Train/evaluation split

This repository does not automatically create a gold evaluation set. For a credible portfolio experiment, manually review 100 to 200 samples and split by scenario and rule combination rather than randomly splitting paraphrases. Store human labels outside generated run artifacts so reruns cannot overwrite them.

