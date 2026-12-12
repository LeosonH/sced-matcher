"""Language model providers for :class:`~sced_matcher.SCEDMatcher`.

A provider is any callable ``llm(system, prompt, schema) -> str`` that sends
``system`` as the system prompt and ``prompt`` as the user message, asks for JSON
that follows the JSON Schema ``schema``, and returns the reply text. The
built-in providers wrap the Gemini, Anthropic and OpenAI SDKs; pass your own
callable as ``SCEDMatcher(llm=...)`` to use anything else.
"""

from __future__ import annotations

import copy
import os
from typing import Any, Callable, Protocol


class LLM(Protocol):
    def __call__(self, system: str, prompt: str, schema: dict) -> str: ...


class RefusalError(RuntimeError):
    """The model declined to answer. Not retried."""


def _require(module: str, extra: str):
    try:
        return __import__(module, fromlist=["_"])
    except ImportError as exc:
        raise ImportError(
            f"The {extra} provider needs an extra package: pip install 'sced-matcher[{extra}]'"
        ) from exc


def _model(model: str | None, default: str) -> str:
    return model or os.getenv("SCED_MATCHER_MODEL") or default


class GeminiProvider:
    """Google Gemini, through the ``google-genai`` SDK (installed by default).

    The key comes from ``api_key``, ``GEMINI_API_KEY`` or ``GOOGLE_API_KEY``. Pass
    ``client=`` to use a configured ``google.genai.Client``, for example on Vertex AI.
    """

    name = "gemini"
    default_model = "gemini-3.5-flash-lite"

    def __init__(self, api_key: str | None = None, model: str | None = None, *, client: Any = None):
        self.model = _model(model, self.default_model)
        if client is None:
            api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError(
                    "A Gemini API key is required. Pass api_key=... or set GEMINI_API_KEY. "
                    "To use another provider, pass provider='anthropic' or 'openai'."
                )
            from google import genai

            client = genai.Client(api_key=api_key)
        self.client = client

    def __call__(self, system: str, prompt: str, schema: dict) -> str:
        from google.genai import types

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system,
                response_mime_type="application/json",
                response_json_schema=_without_additional_properties(schema),
            ),
        )
        return response.text or ""


# Models that take Anthropic's server-side refusal fallbacks ("default" mode).
_ANTHROPIC_FALLBACK_MODELS = frozenset(
    {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1"}
)


class AnthropicProvider:
    """Anthropic Claude, through the ``anthropic`` SDK (``pip install 'sced-matcher[anthropic]'``).

    Credentials come from ``api_key``, ``ANTHROPIC_API_KEY``, or an ``ant auth login``
    profile. Pass ``client=`` for a configured client, such as ``AnthropicBedrockMantle``
    or ``AnthropicVertex``.

    The list of SCED codes, which every request repeats, is marked for prompt caching.
    On models that support them, server-side refusal fallbacks are on: if the model
    declines a request, the API retries it on Anthropic's recommended fallback model.
    Turn them off with ``refusal_fallbacks=False``.

    Args:
        effort: ``output_config.effort`` (``"low"`` to ``"max"``), or ``None`` to omit it.
    """

    name = "anthropic"
    default_model = "claude-opus-5-5"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        *,
        client: Any = None,
        effort: str | None = "medium",
        refusal_fallbacks: bool = True,
        max_tokens: int = 16000,
    ):
        anthropic = _require("anthropic", "anthropic")
        self.model = _model(model, self.default_model)
        self.client = client if client is not None else anthropic.Anthropic(api_key=api_key)
        self.effort = effort
        self.max_tokens = max_tokens
        # Server-side fallbacks exist on the first-party API only.
        self.refusal_fallbacks = (
            refusal_fallbacks
            and self.model in _ANTHROPIC_FALLBACK_MODELS
            and isinstance(self.client, anthropic.Anthropic)
        )

    def __call__(self, system: str, prompt: str, schema: dict) -> str:
        output_config: dict[str, Any] = {"format": {"type": "json_schema", "schema": schema}}
        if self.effort:
            output_config["effort"] = self.effort
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": prompt}],
            "output_config": output_config,
        }
        if self.refusal_fallbacks:
            response = self.client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **params
            )
        else:
            response = self.client.messages.create(**params)
        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None)
            raise RefusalError(f"Claude declined the request (category: {category})")
        return next((b.text for b in response.content if b.type == "text"), "")


class OpenAIProvider:
    """OpenAI, through the ``openai`` SDK (``pip install 'sced-matcher[openai]'``).

    Uses Chat Completions with strict JSON-schema output, so it also works with
    OpenAI-compatible servers (Ollama, vLLM, LM Studio, Azure OpenAI): pass
    ``base_url=`` and the server's model name.

    Credentials come from ``api_key`` or ``OPENAI_API_KEY``.

    Args:
        reasoning_effort: Passed through when set, e.g. ``"none"`` or ``"low"``.
    """

    name = "openai"
    default_model = "gpt-6-luna"

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        *,
        client: Any = None,
        base_url: str | None = None,
        reasoning_effort: str | None = None,
    ):
        openai = _require("openai", "openai")
        self.model = _model(model, self.default_model)
        if client is None:
            if base_url and not (api_key or os.getenv("OPENAI_API_KEY")):
                api_key = "not-needed"  # local servers usually ignore the key
            client = openai.OpenAI(api_key=api_key, base_url=base_url)
        self.client = client
        self.reasoning_effort = reasoning_effort
        # Helps OpenAI route requests that share the long system prompt to the same cache.
        # Only sent to OpenAI itself; other servers may reject unknown parameters.
        on_openai = "api.openai.com" in str(getattr(client, "base_url", ""))
        self._cache_key = "sced-matcher" if on_openai else None

    def __call__(self, system: str, prompt: str, schema: dict) -> str:
        params: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "sced_match", "strict": True, "schema": schema},
            },
        }
        if self._cache_key:
            params["prompt_cache_key"] = self._cache_key
        if self.reasoning_effort:
            params["reasoning_effort"] = self.reasoning_effort
        response = self.client.chat.completions.create(**params)
        message = response.choices[0].message
        if getattr(message, "refusal", None):
            raise RefusalError(f"The model declined the request: {message.refusal}")
        return message.content or ""


PROVIDERS: dict[str, Callable[..., LLM]] = {
    "gemini": GeminiProvider,
    "google": GeminiProvider,
    "anthropic": AnthropicProvider,
    "claude": AnthropicProvider,
    "openai": OpenAIProvider,
}


KEYWORD = "keyword"
"""Provider name for offline keyword matching, handled by :class:`SCEDMatcher` itself."""


def resolve_provider_name(name: str | None = None) -> str:
    """The provider to use: ``name``, else ``SCED_MATCHER_PROVIDER``, else ``"gemini"``."""
    _load_dotenv()
    return (name or os.getenv("SCED_MATCHER_PROVIDER") or "gemini").strip().lower()


def get_provider(name: str | None = None, **kwargs: Any) -> LLM:
    """Create a built-in provider by name: ``"gemini"`` (default), ``"anthropic"`` or ``"openai"``.

    With no name, ``SCED_MATCHER_PROVIDER`` is used, then Gemini. A ``.env`` file in
    the working directory is read first, if ``python-dotenv`` is installed.
    """
    name = resolve_provider_name(name)
    try:
        cls = PROVIDERS[name]
    except KeyError:
        hint = " (use SCEDMatcher(provider='keyword'))" if name == KEYWORD else ""
        raise ValueError(f"Unknown provider {name!r}; choose gemini, anthropic or openai{hint}") from None
    return cls(**kwargs)


def _load_dotenv() -> None:
    try:
        from dotenv import find_dotenv, load_dotenv
    except ImportError:
        return
    # usecwd: search from the working folder (and up). Without it python-dotenv
    # searches from this installed file's folder, which never holds the user's .env.
    load_dotenv(find_dotenv(usecwd=True))


def _without_additional_properties(schema: dict) -> dict:
    """Gemini's schema subset is stricter; the answer is validated afterwards anyway."""
    schema = copy.deepcopy(schema)
    schema.pop("additionalProperties", None)
    return schema
