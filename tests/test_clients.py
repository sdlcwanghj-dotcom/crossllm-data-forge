from types import SimpleNamespace

import pytest

from crossllm_data_forge.clients import OpenAIChatClient, OpenAIResponsesClient
from crossllm_data_forge.config import RoleConfig


class StringCompletions:
    async def create(self, **kwargs):
        return '{"decision":"pass"}'


@pytest.mark.asyncio
async def test_openai_compatible_client_accepts_string_response() -> None:
    client = OpenAIChatClient.__new__(OpenAIChatClient)
    client.name = "relay"
    client.model = "relay-model"
    client.role = RoleConfig(provider="relay")
    client.client = SimpleNamespace(
        chat=SimpleNamespace(completions=StringCompletions())
    )

    result = await client.generate("system", "user")

    assert result.text == '{"decision":"pass"}'
    assert result.provider == "relay"
    assert result.model == "relay-model"


class FakeResponses:
    def __init__(self):
        self.options = None

    async def create(self, **kwargs):
        self.options = kwargs
        return SimpleNamespace(
            output_text='{"ok":true}',
            model="gpt-test",
            usage=SimpleNamespace(input_tokens=12, output_tokens=4),
        )


@pytest.mark.asyncio
async def test_openai_client_uses_responses_output() -> None:
    client = OpenAIResponsesClient.__new__(OpenAIResponsesClient)
    client.name = "chatgpt"
    client.model = "gpt-test"
    client.role = RoleConfig(
        provider="chatgpt",
        max_tokens=200,
        reasoning_effort="low",
        verbosity="low",
        strict_json_schema=True,
    )
    responses = FakeResponses()
    client.client = SimpleNamespace(responses=responses)

    schema = {
        "type": "object",
        "properties": {"ok": {"type": "boolean"}},
        "required": ["ok"],
        "additionalProperties": False,
    }
    result = await client.generate("system", "user", response_schema=schema)

    assert result.text == '{"ok":true}'
    assert result.total_tokens == 16
    assert responses.options["reasoning"] == {"effort": "low"}
    assert responses.options["text"]["verbosity"] == "low"
    assert responses.options["text"]["format"]["type"] == "json_schema"
    assert responses.options["text"]["format"]["schema"] == schema
