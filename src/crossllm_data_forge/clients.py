from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass

from .config import AppConfig, ProviderConfig, RoleConfig


@dataclass(frozen=True)
class GenerationResult:
    text: str
    provider: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None

    @property
    def total_tokens(self) -> int | None:
        if self.input_tokens is None and self.output_tokens is None:
            return None
        return (self.input_tokens or 0) + (self.output_tokens or 0)


class LLMClient(ABC):
    @abstractmethod
    async def generate(
        self, system: str, user: str, response_schema: dict | None = None
    ) -> GenerationResult:
        raise NotImplementedError


class OpenAIChatClient(LLMClient):
    def __init__(self, name: str, provider: ProviderConfig, role: RoleConfig) -> None:
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise RuntimeError("Install project dependencies before calling providers") from exc

        api_key = os.environ[provider.api_key_env]
        model = os.environ[provider.model_env]
        base_url = os.getenv(provider.base_url_env or "", "").strip() or None
        self.name = name
        self.model = model
        self.role = role
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=provider.timeout_seconds,
            max_retries=provider.max_retries,
        )

    async def generate(
        self, system: str, user: str, response_schema: dict | None = None
    ) -> GenerationResult:
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=self.role.temperature,
            max_tokens=self.role.max_tokens,
        )
        if isinstance(response, str):
            return GenerationResult(
                text=response,
                provider=self.name,
                model=self.model,
            )
        text = response.choices[0].message.content or ""
        usage = response.usage
        return GenerationResult(
            text=text,
            provider=self.name,
            model=self.model,
            input_tokens=usage.prompt_tokens if usage else None,
            output_tokens=usage.completion_tokens if usage else None,
        )


class OpenAIResponsesClient(OpenAIChatClient):
    async def generate(
        self, system: str, user: str, response_schema: dict | None = None
    ) -> GenerationResult:
        options = {
            "model": self.model,
            "instructions": system,
            "input": user,
            "max_output_tokens": self.role.max_tokens,
        }
        if self.role.reasoning_effort:
            options["reasoning"] = {"effort": self.role.reasoning_effort}
        text_options = {}
        if self.role.verbosity:
            text_options["verbosity"] = self.role.verbosity
        if response_schema and self.role.strict_json_schema:
            text_options["format"] = {
                "type": "json_schema",
                "name": "structured_response",
                "strict": True,
                "schema": response_schema,
            }
        if text_options:
            options["text"] = text_options
        response = await self.client.responses.create(
            **options,
        )
        usage = response.usage
        return GenerationResult(
            text=response.output_text or "",
            provider=self.name,
            model=response.model or self.model,
            input_tokens=usage.input_tokens if usage else None,
            output_tokens=usage.output_tokens if usage else None,
        )


def build_clients(config: AppConfig) -> dict[str, LLMClient]:
    clients: dict[str, LLMClient] = {}
    for role_name, role in config.roles.items():
        provider = config.providers[role.provider]
        client_type = OpenAIResponsesClient if provider.kind == "openai" else OpenAIChatClient
        clients[role_name] = client_type(role.provider, provider, role)
    return clients
