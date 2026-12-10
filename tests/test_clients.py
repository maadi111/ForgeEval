import pytest

from agent.llm_agent import AnthropicClient, GeminiClient, OpenAICompatClient, make_client


def test_make_client_routes_by_prefix(monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.setenv(var, "test-value")
    assert isinstance(make_client("claude-haiku-5-5"), AnthropicClient)
    assert isinstance(make_client("anthropic:claude-haiku-5-5"), AnthropicClient)
    assert isinstance(make_client("gemini:some-model"), GeminiClient)
    assert isinstance(make_client("groq:some-model"), OpenAICompatClient)
    assert isinstance(make_client("openrouter:org/some-model:free"), OpenAICompatClient)
    assert make_client("openrouter:org/some-model:free").model == "org/some-model:free"


def test_missing_key_and_unknown_provider(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        make_client("groq:some-model")
    with pytest.raises(ValueError):
        make_client("nope:some-model")
