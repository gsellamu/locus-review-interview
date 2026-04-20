"""Record-mode safeguards: never persist empty or schema-invalid responses.

Record mode used to blindly cache whatever ``_live_call`` returned. That meant
HTTP 200 responses with empty bodies (e.g. Gemini truncating on max_tokens) or
malformed JSON could poison ``fixtures/cached_llm_responses/``. These tests pin
down the new guards in ``LLMClient.call`` and ``LLMClient.call_json``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import BaseModel

import llm.client as llm_client
from llm.client import LLMClient
from llm.schemas import LLMCall, LLMInvalidJSON, LLMResponse


@pytest.fixture
def tmp_cache_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(llm_client, "_CACHE_DIR", tmp_path)
    return tmp_path


class _Schema(BaseModel):
    result: str


# --- LLMClient.call: empty-body guard ---------------------------------------


def test_record_does_not_cache_empty_response_text(
    monkeypatch: pytest.MonkeyPatch, tmp_cache_dir: Path
) -> None:
    monkeypatch.setenv("LLM_MODE", "record")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setattr(
        llm_client,
        "_live_call",
        lambda req: LLMResponse(text="", input_tokens=5, output_tokens=0),
    )

    client = LLMClient()
    response = client.call(LLMCall(system="s", user="u", cache_key="roh/empty/1"))

    assert response.text == ""
    assert not (tmp_cache_dir / "roh" / "empty" / "1.json").exists()


def test_record_caches_non_empty_response_text(
    monkeypatch: pytest.MonkeyPatch, tmp_cache_dir: Path
) -> None:
    monkeypatch.setenv("LLM_MODE", "record")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setattr(
        llm_client,
        "_live_call",
        lambda req: LLMResponse(text="ok", input_tokens=1, output_tokens=1),
    )

    client = LLMClient()
    client.call(LLMCall(system="s", user="u", cache_key="roh/good/1"))

    assert (tmp_cache_dir / "roh" / "good" / "1.json").exists()


# --- LLMClient.call_json: cache only after successful validation ------------


def test_record_call_json_caches_on_valid_first_response(
    monkeypatch: pytest.MonkeyPatch, tmp_cache_dir: Path
) -> None:
    monkeypatch.setenv("LLM_MODE", "record")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setattr(
        llm_client,
        "_live_call",
        lambda req: LLMResponse(text='{"result": "ok"}', input_tokens=1, output_tokens=1),
    )

    client = LLMClient()
    parsed = client.call_json(
        LLMCall(system="s", user="u", cache_key="roh/json/happy"), _Schema
    )

    assert parsed.result == "ok"
    assert (tmp_cache_dir / "roh" / "json" / "happy.json").exists()


def test_call_json_strips_markdown_fences_on_first_response(
    monkeypatch: pytest.MonkeyPatch, tmp_cache_dir: Path
) -> None:
    """Some providers wrap JSON in ```json ... ``` fences. We parse it anyway
    and cache the stripped form so fixture files stay clean JSON."""
    monkeypatch.setenv("LLM_MODE", "record")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    fenced = '```json\n{"result": "ok"}\n```'
    monkeypatch.setattr(
        llm_client,
        "_live_call",
        lambda req: LLMResponse(text=fenced, input_tokens=1, output_tokens=1),
    )

    client = LLMClient()
    parsed = client.call_json(
        LLMCall(system="s", user="u", cache_key="roh/json/fenced"), _Schema
    )

    assert parsed.result == "ok"
    cached_path = tmp_cache_dir / "roh" / "json" / "fenced.json"
    assert cached_path.exists()
    import json as _json

    assert _json.loads(cached_path.read_text())["text"] == '{"result": "ok"}'


def test_record_call_json_does_not_cache_when_retry_rescues(
    monkeypatch: pytest.MonkeyPatch, tmp_cache_dir: Path
) -> None:
    """If the first response is malformed and the retry (which uses a different
    system prompt) rescues the call, the original bad response must NOT be
    cached under the original key — the cached text would be a lie.
    """
    monkeypatch.setenv("LLM_MODE", "record")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    calls: list[str] = []

    def fake_live(req: LLMCall) -> LLMResponse:
        calls.append(req.system)
        if len(calls) == 1:
            return LLMResponse(text="not json", input_tokens=1, output_tokens=1)
        return LLMResponse(text='{"result": "rescued"}', input_tokens=1, output_tokens=1)

    monkeypatch.setattr(llm_client, "_live_call", fake_live)

    client = LLMClient()
    parsed = client.call_json(
        LLMCall(system="s", user="u", cache_key="roh/json/retry"), _Schema
    )

    assert parsed.result == "rescued"
    assert len(calls) == 2, "retry path must have fired"
    assert not (tmp_cache_dir / "roh" / "json" / "retry.json").exists()


def test_record_call_json_does_not_cache_when_both_attempts_fail(
    monkeypatch: pytest.MonkeyPatch, tmp_cache_dir: Path
) -> None:
    monkeypatch.setenv("LLM_MODE", "record")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setattr(
        llm_client,
        "_live_call",
        lambda req: LLMResponse(text="still not json", input_tokens=1, output_tokens=1),
    )

    client = LLMClient()
    with pytest.raises(LLMInvalidJSON):
        client.call_json(
            LLMCall(system="s", user="u", cache_key="roh/json/broken"), _Schema
        )

    assert not (tmp_cache_dir / "roh" / "json" / "broken.json").exists()


def test_record_call_json_does_not_cache_on_live_call_exception(
    monkeypatch: pytest.MonkeyPatch, tmp_cache_dir: Path
) -> None:
    """Exception from _live_call (e.g. 429 after retries) must bubble up with
    nothing written to cache."""
    monkeypatch.setenv("LLM_MODE", "record")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    def boom(req: LLMCall) -> LLMResponse:
        raise RuntimeError("429 after retries")

    monkeypatch.setattr(llm_client, "_live_call", boom)

    client = LLMClient()
    with pytest.raises(RuntimeError):
        client.call_json(LLMCall(system="s", user="u", cache_key="roh/json/429"), _Schema)

    assert not (tmp_cache_dir / "roh" / "json" / "429.json").exists()
