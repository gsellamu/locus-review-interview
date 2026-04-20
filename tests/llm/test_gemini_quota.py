"""Gemini quota handling: per-day detection + session-level circuit breaker.

When Gemini returns 429 with ``RESOURCE_EXHAUSTED`` + a ``QuotaFailure``
whose ``quotaId`` names "PerDay", we know retrying won't help — the day's
quota is gone. The provider must fail fast and stay failed for the rest of
the process to avoid burning minutes per call.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from llm.providers import gemini as gemini_module
from llm.providers.gemini import (
    GeminiProvider,
    GeminiQuotaExhausted,
    _extract_quota_id,
    _parse_retry_delay,
)
from llm.schemas import LLMCall


@pytest.fixture(autouse=True)
def _reset_provider_state() -> None:
    """Each test gets a fresh circuit breaker + call window."""
    GeminiProvider._daily_quota_dead = False
    GeminiProvider._call_timestamps.clear()


# --- helper parsing ----------------------------------------------------------


def test_extract_quota_id_finds_per_day() -> None:
    payload = {
        "error": {
            "code": 429,
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [
                        {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}
                    ],
                },
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "30s"},
            ],
        }
    }
    assert _extract_quota_id(payload) == "GenerateRequestsPerDayPerProjectPerModel-FreeTier"
    assert _parse_retry_delay(payload) == 30.0


def test_extract_quota_id_returns_none_on_shape_mismatch() -> None:
    assert _extract_quota_id(None) is None
    assert _extract_quota_id({}) is None
    assert _extract_quota_id({"error": {"details": [{"@type": "Other"}]}}) is None


# --- circuit breaker --------------------------------------------------------


def _fake_api_error(quota_id: str | None) -> Exception:
    """Build an object that quacks like google.genai.errors.APIError with code 429."""
    from google.genai import errors as genai_errors

    details: dict[str, object] = {
        "error": {
            "code": 429,
            "message": "quota exceeded",
            "status": "RESOURCE_EXHAUSTED",
            "details": [],
        }
    }
    if quota_id:
        details["error"]["details"].append(  # type: ignore[union-attr,index]
            {
                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [{"quotaId": quota_id}],
            }
        )
    exc = genai_errors.APIError(429, details, None)
    return exc


def test_daily_quota_error_trips_circuit_breaker(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake")

    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = _fake_api_error(
        "GenerateRequestsPerDayPerProjectPerModel-FreeTier"
    )
    fake_genai = MagicMock()
    fake_genai.Client.return_value = fake_client
    monkeypatch.setattr("google.genai.Client", fake_genai.Client)

    provider = GeminiProvider()
    with pytest.raises(GeminiQuotaExhausted):
        provider.call(LLMCall(system="s", user="u", model="gemini-2.5-flash-lite"))

    assert GeminiProvider._daily_quota_dead is True
    # Second call must fail fast WITHOUT hitting the SDK again.
    fake_client.models.generate_content.reset_mock()
    with pytest.raises(GeminiQuotaExhausted):
        provider.call(LLMCall(system="s", user="u", model="gemini-2.5-flash-lite"))
    fake_client.models.generate_content.assert_not_called()


def test_non_daily_429_does_not_trip_circuit_breaker(monkeypatch: pytest.MonkeyPatch) -> None:
    """Per-minute quota hits should still fail after retries but NOT poison the session."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    monkeypatch.setattr(gemini_module, "_DEFAULT_RETRY_SLEEP", 0.0)
    monkeypatch.setattr(gemini_module.time, "sleep", lambda _s: None)

    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = _fake_api_error(
        "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"
    )
    fake_genai = MagicMock()
    fake_genai.Client.return_value = fake_client
    monkeypatch.setattr("google.genai.Client", fake_genai.Client)

    provider = GeminiProvider()
    # _MAX_RETRIES=2 → 3 attempts, all 429, final raises APIError (not GeminiQuotaExhausted).
    from google.genai import errors as genai_errors

    with pytest.raises(genai_errors.APIError):
        provider.call(LLMCall(system="s", user="u", model="gemini-2.5-flash-lite"))

    # Circuit breaker must NOT trip on per-minute exhaustion.
    assert GeminiProvider._daily_quota_dead is False
