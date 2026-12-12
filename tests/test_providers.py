import json
import os
from types import SimpleNamespace

import anthropic
import openai
import pytest

from sced_matcher import (
    AnthropicProvider,
    GeminiProvider,
    OpenAIProvider,
    RefusalError,
    SCEDMatcher,
    get_provider,
)

ANSWER = json.dumps({"code": "02121", "confidence": "high", "rationale": "Calculus."})


class Recorder:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def claude_response(text=ANSWER, stop_reason="end_turn"):
    blocks = [SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)]
    return SimpleNamespace(content=blocks, stop_reason=stop_reason, stop_details=None)


def openai_response(content=ANSWER, refusal=None):
    message = SimpleNamespace(content=content, refusal=refusal)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


# -------------------------------------------------------------------- choosing


def test_default_provider_is_gemini(no_keys, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    provider = get_provider()
    assert isinstance(provider, GeminiProvider)
    assert provider.model == GeminiProvider.default_model


def test_provider_from_env(no_keys, monkeypatch):
    monkeypatch.setenv("SCED_MATCHER_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    assert isinstance(get_provider(), OpenAIProvider)


def test_unknown_provider():
    with pytest.raises(ValueError, match="Unknown provider"):
        get_provider("nope")


def test_matcher_reports_provider_and_model():
    client = anthropic.Anthropic(api_key="test")
    matcher = SCEDMatcher(provider="anthropic", client=client, model="claude-haiku-5-5")
    assert (matcher.provider, matcher.model, matcher.client) == ("anthropic", "claude-haiku-5-5", client)


def test_custom_llm_callable():
    seen = {}

    def llm(system, prompt, schema):
        seen.update(system=system, prompt=prompt, schema=schema)
        return ANSWER

    matcher = SCEDMatcher(llm=llm)
    assert matcher.provider == "custom"
    assert matcher.match("Calculus").code == "02121"
    assert "02121 | Calculus" in seen["system"]
    assert seen["schema"]["required"] == ["code", "confidence", "rationale"]


def test_llm_and_provider_settings_conflict():
    with pytest.raises(ValueError, match="either llm"):
        SCEDMatcher(llm=lambda *a: ANSWER, provider="openai")


# ------------------------------------------------------------------- anthropic


def test_anthropic_request_shape():
    client = anthropic.Anthropic(api_key="test")
    create = Recorder(claude_response())
    client.beta.messages.create = create
    provider = AnthropicProvider(client=client)
    assert provider.model == "claude-opus-5-5"

    assert provider("SYSTEM", "PROMPT", {"type": "object"}) == ANSWER
    call = create.calls[0]
    assert call["system"] == [{"type": "text", "text": "SYSTEM", "cache_control": {"type": "ephemeral"}}]
    assert call["messages"] == [{"role": "user", "content": "PROMPT"}]
    assert call["output_config"] == {
        "format": {"type": "json_schema", "schema": {"type": "object"}},
        "effort": "medium",
    }
    assert call["fallbacks"] == "default"
    assert call["betas"] == ["server-side-fallback-2026-07-01"]
    assert "temperature" not in call


def test_anthropic_no_fallbacks_where_unsupported():
    client = anthropic.Anthropic(api_key="test")
    create = Recorder(claude_response())
    client.messages.create = create
    provider = AnthropicProvider(client=client, model="claude-haiku-5-5", effort=None)
    provider("S", "P", {})
    assert "fallbacks" not in create.calls[0]
    assert "effort" not in create.calls[0]["output_config"]

    # Other platforms' clients (Bedrock, Vertex, ...) have no server-side fallbacks.
    other = SimpleNamespace(messages=SimpleNamespace(create=Recorder(claude_response())))
    assert AnthropicProvider(client=other).refusal_fallbacks is False
    assert AnthropicProvider(client=client, refusal_fallbacks=False).refusal_fallbacks is False


def test_anthropic_refusal_is_not_retried():
    client = anthropic.Anthropic(api_key="test")
    create = Recorder(claude_response(text="", stop_reason="refusal"))
    client.beta.messages.create = create
    matcher = SCEDMatcher(provider="anthropic", client=client)
    with pytest.raises(RefusalError):
        matcher.match("Calculus")
    assert len(create.calls) == 1


# ---------------------------------------------------------------------- openai


def test_openai_request_shape():
    client = openai.OpenAI(api_key="test")
    create = Recorder(openai_response())
    client.chat.completions.create = create
    provider = OpenAIProvider(client=client)
    assert provider.model == "gpt-6-luna"

    assert provider("SYSTEM", "PROMPT", {"type": "object"}) == ANSWER
    call = create.calls[0]
    assert call["messages"][0] == {"role": "system", "content": "SYSTEM"}
    assert call["response_format"]["type"] == "json_schema"
    assert call["response_format"]["json_schema"]["strict"] is True
    assert call["prompt_cache_key"] == "sced-matcher"
    assert "temperature" not in call and "reasoning_effort" not in call


def test_openai_compatible_server(no_keys):
    provider = OpenAIProvider(base_url="http://localhost:11434/v1", model="llama4", reasoning_effort="low")
    create = Recorder(openai_response())
    provider.client.chat.completions.create = create
    provider("S", "P", {})
    call = create.calls[0]
    assert "prompt_cache_key" not in call  # not sent to non-OpenAI servers
    assert call["reasoning_effort"] == "low"
    assert call["model"] == "llama4"


def test_openai_refusal():
    client = openai.OpenAI(api_key="test")
    client.chat.completions.create = Recorder(openai_response(content=None, refusal="no"))
    with pytest.raises(RefusalError):
        OpenAIProvider(client=client)("S", "P", {})


# ---------------------------------------------------------------------- gemini


def test_gemini_schema_drops_additional_properties(fake_client):
    client = fake_client(ANSWER)
    schema = {"type": "object", "additionalProperties": False}
    GeminiProvider(client=client)("S", "P", schema)
    sent = client.models.calls[0]["config"].response_json_schema
    assert "additionalProperties" not in sent
    assert schema["additionalProperties"] is False  # caller's schema untouched


def test_retry_on_status_code(fake_client):
    class RateLimited(Exception):
        status_code = 429

    calls = []

    def llm(system, prompt, schema):
        calls.append(1)
        if len(calls) == 1:
            raise RateLimited()
        return ANSWER

    assert SCEDMatcher(llm=llm).match("Calculus").code == "02121"
    assert len(calls) == 2


def test_dotenv_read_from_working_folder(tmp_path, monkeypatch):
    from sced_matcher.providers import _load_dotenv

    (tmp_path / ".env").write_text("SCED_MATCHER_TEST_KEY=from-dotenv\n", encoding="utf-8")
    sub = tmp_path / "project"
    sub.mkdir()
    monkeypatch.chdir(sub)  # found in a parent folder too
    monkeypatch.delenv("SCED_MATCHER_TEST_KEY", raising=False)
    try:
        _load_dotenv()
        assert os.environ.get("SCED_MATCHER_TEST_KEY") == "from-dotenv"
    finally:
        os.environ.pop("SCED_MATCHER_TEST_KEY", None)
