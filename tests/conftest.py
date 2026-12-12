import json
from types import SimpleNamespace

import pytest


class FakeModels:
    """Stands in for client.models; returns queued answers and records requests."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def generate_content(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        text = answer if isinstance(answer, str) else json.dumps(answer)
        return SimpleNamespace(text=text)


@pytest.fixture
def fake_client():
    def make(*answers):
        return SimpleNamespace(models=FakeModels(answers))

    return make


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr("sced_matcher.matcher._sleep_backoff", lambda attempt: None)


@pytest.fixture
def no_keys(monkeypatch):
    """No provider credentials and no .env file."""
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY",
                "SCED_MATCHER_PROVIDER", "SCED_MATCHER_MODEL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("sced_matcher.providers._load_dotenv", lambda: None)
