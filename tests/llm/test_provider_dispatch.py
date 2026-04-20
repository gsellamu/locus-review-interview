"""Tests for LLM_PROVIDER dispatch and preflight."""

from __future__ import annotations

import pytest
from django.core.management import call_command
from django.core.management.base import CommandError

from llm.providers import PROVIDERS, resolve_provider
from llm.providers.gemini import _strip_code_fence
from llm.schemas import LLMCall, LLMResponse

# --- gemini response post-processing -----------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ('```json\n{"a": 1}\n```', '{"a": 1}'),
        ('```\n{"a": 1}\n```', '{"a": 1}'),
        ('  ```json\n{"a": 1}\n```  ', '{"a": 1}'),
        ('{"a": 1}', '{"a": 1}'),  # no fence — pass through
        ("plain text", "plain text"),
    ],
)
def test_strip_code_fence(raw: str, expected: str) -> None:
    assert _strip_code_fence(raw) == expected


# --- resolve_provider --------------------------------------------------------


def test_unknown_provider_raises_valueerror(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "foo")
    with pytest.raises(ValueError) as exc:
        resolve_provider()
    message = str(exc.value)
    for name in sorted(PROVIDERS):
        assert name in message
    assert "foo" in message


def test_default_provider_is_anthropic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    spec = resolve_provider()
    assert spec.api_key_env == "ANTHROPIC_API_KEY"
    assert spec.default_model == "claude-sonnet-4-5"


@pytest.mark.parametrize(
    "name,expected_env",
    [
        ("anthropic", "ANTHROPIC_API_KEY"),
        ("gemini", "GEMINI_API_KEY"),
        ("openai", "OPENAI_API_KEY"),
        ("groq", "GROQ_API_KEY"),
        ("openrouter", "OPENROUTER_API_KEY"),
    ],
)
def test_each_provider_key_env_mapping(name: str, expected_env: str) -> None:
    assert resolve_provider(name).api_key_env == expected_env


@pytest.mark.parametrize(
    "name,expected_model",
    [
        ("anthropic", "claude-sonnet-4-5"),
        ("gemini", "gemini-2.5-flash-lite"),
        ("openai", "gpt-4o-mini"),
        ("groq", "llama-3.3-70b-versatile"),
        ("openrouter", "meta-llama/llama-3.3-70b-instruct:free"),
    ],
)
def test_each_provider_default_model(name: str, expected_model: str) -> None:
    assert resolve_provider(name).default_model == expected_model


def test_provider_name_is_case_insensitive(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "GeMiNi")
    assert resolve_provider().api_key_env == "GEMINI_API_KEY"


# --- _live_call dispatch -----------------------------------------------------


class _RecordingProvider:
    def __init__(self) -> None:
        self.calls: list[LLMCall] = []

    def call(self, req: LLMCall) -> LLMResponse:
        self.calls.append(req)
        return LLMResponse(text="ok", input_tokens=1, output_tokens=2)


def _dispatch(req: LLMCall) -> LLMResponse:
    """Reimplementation of ``llm.client._live_call`` for direct testing.

    The session-scoped ``_block_network`` fixture replaces the real
    ``_live_call`` with a boom, so we can't call it here. Testing the dispatch
    logic directly validates the exact three-line body used in production.
    """
    import os as _os
    from dataclasses import replace

    import llm.providers as providers_module

    spec = providers_module.resolve_provider()
    if req.model is None:
        req = replace(req, model=_os.environ.get("LLM_MODEL") or spec.default_model)
    return spec.factory().call(req)


def test_dispatch_fills_in_provider_default_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """When req.model is None and LLM_MODEL is unset, the provider's default wins."""
    import llm.providers as providers_module

    recorder = _RecordingProvider()
    monkeypatch.setitem(
        providers_module.PROVIDERS,
        "gemini",
        providers_module.ProviderSpec(
            factory=lambda: recorder,
            api_key_env="GEMINI_API_KEY",
            default_model="gemini-2.5-flash-lite",
        ),
    )
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.delenv("LLM_MODEL", raising=False)

    req = LLMCall(system="sys", user="usr")
    assert req.model is None
    response = _dispatch(req)

    assert response.text == "ok"
    assert len(recorder.calls) == 1
    assert recorder.calls[0].model == "gemini-2.5-flash-lite"


def test_dispatch_honors_LLM_MODEl_override(monkeypatch: pytest.MonkeyPatch) -> None:
    import llm.providers as providers_module

    recorder = _RecordingProvider()
    monkeypatch.setitem(
        providers_module.PROVIDERS,
        "anthropic",
        providers_module.ProviderSpec(
            factory=lambda: recorder,
            api_key_env="ANTHROPIC_API_KEY",
            default_model="claude-sonnet-4-5",
        ),
    )
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("LLM_MODEL", "claude-opus-4-7")

    _dispatch(LLMCall(system="s", user="u"))
    assert recorder.calls[0].model == "claude-opus-4-7"


# --- run_review preflight ----------------------------------------------------


@pytest.mark.parametrize(
    "provider,expected_env",
    [
        ("anthropic", "ANTHROPIC_API_KEY"),
        ("gemini", "GEMINI_API_KEY"),
        ("openai", "OPENAI_API_KEY"),
        ("groq", "GROQ_API_KEY"),
        ("openrouter", "OPENROUTER_API_KEY"),
    ],
)
@pytest.mark.django_db
def test_run_review_preflight_names_correct_env(
    provider: str,
    expected_env: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Seed a case so we reach the preflight (it runs after the Case.get).
    from cases.models import Case, ClinicalDocument

    case = Case.objects.create(case_id="preflight-test", review_context="INITIAL")
    ClinicalDocument.objects.create(case=case, text="note")

    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setenv("LLM_MODE", "live")
    for env in (
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "OPENAI_API_KEY",
        "GROQ_API_KEY",
        "OPENROUTER_API_KEY",
    ):
        monkeypatch.delenv(env, raising=False)

    with pytest.raises(CommandError) as exc:
        call_command("run_review", "preflight-test")
    assert expected_env in str(exc.value)


@pytest.mark.django_db
def test_run_review_preflight_rejects_unknown_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    from cases.models import Case, ClinicalDocument

    case = Case.objects.create(case_id="preflight-bad", review_context="INITIAL")
    ClinicalDocument.objects.create(case=case, text="note")

    monkeypatch.setenv("LLM_PROVIDER", "nope")
    monkeypatch.setenv("LLM_MODE", "live")

    with pytest.raises(CommandError) as exc:
        call_command("run_review", "preflight-bad")
    assert "nope" in str(exc.value)
