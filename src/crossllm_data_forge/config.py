from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


class ProviderConfig(BaseModel):
    kind: Literal["openai", "openai_compatible"]
    api_key_env: str
    model_env: str
    base_url_env: str | None = None
    timeout_seconds: float = 120
    max_retries: int = 3


class RoleConfig(BaseModel):
    provider: str
    temperature: float = 0.0
    max_tokens: int = 1500
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh"] | None = None
    verbosity: Literal["low", "medium", "high"] | None = None
    strict_json_schema: bool = False


class PipelineOptions(BaseModel):
    generation_batch_size: int = Field(default=8, ge=1, le=50)
    answer_batch_size: int = Field(default=6, ge=1, le=20)
    review_batch_size: int = Field(default=4, ge=1, le=20)
    revision_batch_size: int = Field(default=4, ge=1, le=20)
    rereview_batch_size: int = Field(default=4, ge=1, le=20)
    # Reviewer batch size used once a run exceeds the small-batch range (>30). Root
    # cause of the earlier empty-JSON incident was reviewer concurrency (4), not batch
    # size, so this can safely exceed the old hard-coded 2 while concurrency stays at 1.
    large_run_review_batch_size: int = Field(default=3, ge=1, le=20)
    concurrency: int = Field(default=4, ge=1, le=32)
    max_generation_attempts: int = Field(default=8, ge=1, le=100)
    max_revision_rounds: int = Field(default=1, ge=0, le=3)
    minimum_review_score: int = Field(default=4, ge=1, le=5)
    glm_audit_rate: float = Field(default=0.02, ge=0, le=1)
    glm_format_retries: int = Field(default=1, ge=0, le=3)
    require_glm: bool = False
    random_seed: int = 20260714
    novelty_enabled: bool = False
    novelty_library_path: str | None = None
    novelty_recent_window: int = Field(default=500, ge=1, le=100000)
    novelty_structure_policy: Literal["warn", "legacy_reject"] = "warn"
    novelty_structure_run_warn_ratio: float = Field(default=0.15, ge=0, le=1)
    novelty_structure_run_critical_ratio: float = Field(default=0.25, ge=0, le=1)
    novelty_structure_recent_warn_ratio: float = Field(default=0.15, ge=0, le=1)
    novelty_structure_recent_critical_ratio: float = Field(default=0.20, ge=0, le=1)
    novelty_structure_min_observations: int = Field(default=20, ge=1, le=100000)
    # Deprecated: retained only as rollback controls for legacy_reject.
    novelty_structure_cap_per_run: int = Field(default=2, ge=1, le=1000)
    novelty_structure_cap_recent: int = Field(default=6, ge=1, le=1000)
    novelty_similarity_reject: float = Field(default=0.97, ge=0, le=1)
    novelty_similarity_structure_reject: float = Field(default=0.94, ge=0, le=1)
    novelty_expected_yield: float = Field(default=0.5, gt=0, le=1)
    novelty_allow_shortfall: bool = True
    novelty_stall_batches: int = Field(default=3, ge=1, le=1000)


class AppConfig(BaseModel):
    version: int
    domain: str
    providers: dict[str, ProviderConfig]
    roles: dict[str, RoleConfig]
    pipeline: PipelineOptions

    def validate_roles(self) -> None:
        required = {
            "question_generator",
            "answer_writer",
            "business_reviewer",
            "naturalness_auditor",
        }
        missing = required - self.roles.keys()
        if missing:
            raise ValueError(f"Missing roles: {', '.join(sorted(missing))}")
        unknown = {role.provider for role in self.roles.values()} - self.providers.keys()
        if unknown:
            raise ValueError(f"Roles reference unknown providers: {', '.join(sorted(unknown))}")


def load_config(root: Path, config_path: Path | None = None) -> AppConfig:
    load_dotenv(root / ".env", override=False)
    path = config_path or root / "config" / "pipeline.yaml"
    with path.open("r", encoding="utf-8") as handle:
        config = AppConfig.model_validate(yaml.safe_load(handle))
    config.validate_roles()
    return config


def required_environment(config: AppConfig) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    for name, provider in config.providers.items():
        variables = [provider.api_key_env, provider.model_env]
        result[name] = variables
    return result


def missing_environment(config: AppConfig) -> dict[str, list[str]]:
    missing: dict[str, list[str]] = {}
    for provider, variables in required_environment(config).items():
        absent = [name for name in variables if not os.getenv(name, "").strip()]
        if absent:
            missing[provider] = absent
    return missing
