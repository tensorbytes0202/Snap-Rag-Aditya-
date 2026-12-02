"""The provider layer must leave the default behaviour untouched and route
the opt-in providers correctly. No network, no model downloads."""

import pytest

from app.core.config import settings
from app.services import llm_provider, verification_service


class _Completion:
    class _Msg:
        content = "ok"
    class _Choice:
        message = None
    usage = None

    def __init__(self):
        self.choices = [type("C", (), {"message": self._Msg()})()]


class _FakeClient:
    def __init__(self, calls, tag):
        self.calls, self.tag = calls, tag
        self.chat = type("Chat", (), {"completions": self})()

    def create(self, **kw):
        self.calls.append((self.tag, kw))
        return _Completion()


@pytest.fixture
def calls(monkeypatch):
    seen = []
    monkeypatch.setattr(llm_provider, "_get_client", lambda provider="gateway": _FakeClient(seen, provider))
    return seen


def test_default_goes_to_gateway_with_gateway_model_and_reasoning(calls):
    llm_provider.chat([{"role": "user", "content": "hi"}])
    tag, kw = calls[0]
    assert tag == "gateway"
    assert kw["model"] == settings.LLM_MODEL
    if settings.LLM_REASONING_EFFORT:
        assert kw["reasoning_effort"] == settings.LLM_REASONING_EFFORT


def test_llamacpp_uses_local_model_and_no_gateway_only_params(calls):
    llm_provider.chat([{"role": "user", "content": "hi"}], provider="llamacpp")
    tag, kw = calls[0]
    assert tag == "llamacpp"
    assert kw["model"] == settings.LLAMACPP_MODEL
    assert "reasoning_effort" not in kw


def test_unknown_provider_is_a_provider_error():
    from app.core.exceptions import LLMProviderError
    with pytest.raises(LLMProviderError):
        llm_provider._endpoint("nope")


def test_verifier_defaults_follow_the_generator(calls, monkeypatch):
    monkeypatch.setattr(settings, "VERIFIER_MODEL", "")
    monkeypatch.setattr(settings, "VERIFIER_PROVIDER", "")
    verification_service.verify_answer("q", "a", "c")
    tag, kw = calls[0]
    assert tag == settings.LLM_PROVIDER and kw["model"] == settings.LLM_MODEL
    assert kw["temperature"] == 0


def test_verifier_can_be_a_different_provider_and_model(calls, monkeypatch):
    monkeypatch.setattr(settings, "VERIFIER_MODEL", "judge-x")
    monkeypatch.setattr(settings, "VERIFIER_PROVIDER", "llamacpp")
    verification_service.verify_answer("q", "a", "c")
    tag, kw = calls[0]
    assert tag == "llamacpp" and kw["model"] == "judge-x"


def test_unknown_embedding_and_reranker_providers_raise(monkeypatch):
    from app.inference.embedders import build_embedder
    from app.inference.rerankers import build_reranker
    monkeypatch.setattr(settings, "EMBEDDING_PROVIDER", "nope")
    monkeypatch.setattr(settings, "RERANKER_PROVIDER", "nope")
    with pytest.raises(ValueError):
        build_embedder()
    with pytest.raises(ValueError):
        build_reranker()
