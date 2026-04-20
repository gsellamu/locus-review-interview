"""Tests for provider-aware cache read/write path resolution in ``llm.client``.

Covers:
  - record mode writes to <provider>/<key>.json when LLM_PROVIDER is set
  - record mode writes to the shared (top-level) location when unset
  - cache mode prefers the provider-scoped file over the shared file
  - cache mode falls back to the shared file when provider file is missing
  - cache mode uses the shared file directly when LLM_PROVIDER is unset
  - total miss raises LLMCacheMiss naming both paths checked
  - an unknown LLM_PROVIDER value raises ValueError loudly
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import llm.client as llm_client
from llm.client import LLMClient
from llm.schemas import LLMCacheMiss, LLMCall, LLMResponse


@pytest.fixture
def tmp_cache_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Redirect the module-level cache dir into a tmp path so writes don't
    touch the real fixtures tree under ``fixtures/cached_llm_responses/``.
    """
    monkeypatch.setattr(llm_client, "_CACHE_DIR", tmp_path)
    return tmp_path


def _write_cache_file(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"text": text, "input_tokens": 1, "output_tokens": 2}))


# --- record mode writes ------------------------------------------------------


def test_record_writes_to_provider_subdir_when_provider_set(
    monkeypatch: pytest.MonkeyPatch, tmp_cache_dir: Path
) -> None:
    monkeypatch.setenv("LLM_MODE", "record")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")

    fake_response = LLMResponse(text="hi", input_tokens=3, output_tokens=4)
    monkeypatch.setattr(llm_client, "_live_call", lambda req: fake_response)

    client = LLMClient()
    req = LLMCall(system="s", user="u", cache_key="roh/foo/abc")
    response = client.call(req)

    assert response.text == "hi"
    provider_path = tmp_cache_dir / "gemini" / "roh" / "foo" / "abc.json"
    shared_path = tmp_cache_dir / "roh" / "foo" / "abc.json"
    assert provider_path.exists(), "write should land under <provider>/"
    assert not shared_path.exists(), "shared baseline must not be clobbered"
    data = json.loads(provider_path.read_text())
    assert data == {"text": "hi", "input_tokens": 3, "output_tokens": 4}


def test_record_writes_to_shared_when_provider_unset(
    monkeypatch: pytest.MonkeyPatch, tmp_cache_dir: Path
) -> None:
    monkeypatch.setenv("LLM_MODE", "record")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    fake_response = LLMResponse(text="shared", input_tokens=1, output_tokens=1)
    monkeypatch.setattr(llm_client, "_live_call", lambda req: fake_response)

    client = LLMClient()
    client.call(LLMCall(system="s", user="u", cache_key="roh/bar/xyz"))

    shared_path = tmp_cache_dir / "roh" / "bar" / "xyz.json"
    assert shared_path.exists()


# --- cache mode lookup order ------------------------------------------------


def test_cache_prefers_provider_over_shared(
    monkeypatch: pytest.MonkeyPatch, tmp_cache_dir: Path
) -> None:
    monkeypatch.setenv("LLM_MODE", "cache")
    monkeypatch.setenv("LLM_PROVIDER", "openai")

    key = "roh/pref/1"
    _write_cache_file(tmp_cache_dir / f"{key}.json", "shared-text")
    _write_cache_file(tmp_cache_dir / "openai" / f"{key}.json", "provider-text")

    client = LLMClient()
    response = client.call(LLMCall(system="s", user="u", cache_key=key))
    assert response.text == "provider-text"
    assert response.cached is True


def test_cache_falls_back_to_shared_when_provider_file_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_cache_dir: Path
) -> None:
    monkeypatch.setenv("LLM_MODE", "cache")
    monkeypatch.setenv("LLM_PROVIDER", "groq")

    key = "roh/fallback/1"
    _write_cache_file(tmp_cache_dir / f"{key}.json", "from-shared")
    # Note: no file in tmp_cache_dir/groq/...

    client = LLMClient()
    response = client.call(LLMCall(system="s", user="u", cache_key=key))
    assert response.text == "from-shared"


def test_cache_uses_shared_directly_when_provider_unset(
    monkeypatch: pytest.MonkeyPatch, tmp_cache_dir: Path
) -> None:
    monkeypatch.setenv("LLM_MODE", "cache")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    key = "roh/plain/1"
    _write_cache_file(tmp_cache_dir / f"{key}.json", "legacy-default")

    client = LLMClient()
    response = client.call(LLMCall(system="s", user="u", cache_key=key))
    assert response.text == "legacy-default"


# --- cache miss -------------------------------------------------------------


def test_cache_total_miss_mentions_both_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_cache_dir: Path
) -> None:
    monkeypatch.setenv("LLM_MODE", "cache")
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")

    key = "roh/missing/1"
    client = LLMClient()
    with pytest.raises(LLMCacheMiss) as exc:
        client.call(LLMCall(system="s", user="u", cache_key=key))

    msg = str(exc.value)
    assert "openrouter" in msg
    assert f"{key}.json" in msg
    # Both checked paths should be referenced so the dev knows what to do.
    assert str(tmp_cache_dir / "openrouter" / f"{key}.json") in msg
    assert str(tmp_cache_dir / f"{key}.json") in msg


def test_cache_total_miss_without_provider_mentions_shared_path(
    monkeypatch: pytest.MonkeyPatch, tmp_cache_dir: Path
) -> None:
    monkeypatch.setenv("LLM_MODE", "cache")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    key = "roh/missing/2"
    client = LLMClient()
    with pytest.raises(LLMCacheMiss) as exc:
        client.call(LLMCall(system="s", user="u", cache_key=key))
    msg = str(exc.value)
    assert str(tmp_cache_dir / f"{key}.json") in msg


# --- provider name validation ----------------------------------------------


def test_unknown_provider_in_cache_mode_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_cache_dir: Path
) -> None:
    monkeypatch.setenv("LLM_MODE", "cache")
    monkeypatch.setenv("LLM_PROVIDER", "not-a-provider")

    client = LLMClient()
    with pytest.raises(ValueError) as exc:
        client.call(LLMCall(system="s", user="u", cache_key="whatever"))
    assert "not-a-provider" in str(exc.value)


def test_empty_provider_treated_as_unset(
    monkeypatch: pytest.MonkeyPatch, tmp_cache_dir: Path
) -> None:
    """An empty string LLM_PROVIDER should not be treated as a valid provider —
    it behaves the same as being unset. This avoids accidentally creating an
    empty-named subdirectory in the fixtures tree.
    """
    monkeypatch.setenv("LLM_MODE", "cache")
    monkeypatch.setenv("LLM_PROVIDER", "")

    key = "roh/plain/empty"
    _write_cache_file(tmp_cache_dir / f"{key}.json", "shared-wins")

    client = LLMClient()
    response = client.call(LLMCall(system="s", user="u", cache_key=key))
    assert response.text == "shared-wins"


def test_provider_name_lookup_is_case_insensitive(
    monkeypatch: pytest.MonkeyPatch, tmp_cache_dir: Path
) -> None:
    monkeypatch.setenv("LLM_MODE", "cache")
    monkeypatch.setenv("LLM_PROVIDER", "GeMiNi")

    key = "roh/case/1"
    _write_cache_file(tmp_cache_dir / "gemini" / f"{key}.json", "lowercased")

    client = LLMClient()
    response = client.call(LLMCall(system="s", user="u", cache_key=key))
    assert response.text == "lowercased"
