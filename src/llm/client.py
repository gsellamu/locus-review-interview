import hashlib
import json
import os
import re
from dataclasses import replace
from pathlib import Path

from pydantic import BaseModel, ValidationError

from llm.providers import PROVIDERS, resolve_provider
from llm.schemas import LLMCacheMiss, LLMCall, LLMInvalidJSON, LLMResponse

_FENCED_JSON = re.compile(r"^\s*```(?:json)?\s*\n(.*?)\n```\s*$", re.DOTALL)


def _strip_markdown_fences(text: str) -> str:
    """Strip a single ```json ... ``` (or ``` ... ```) wrapper if present."""
    match = _FENCED_JSON.match(text)
    return match.group(1) if match else text


def stable_hash(value: str | BaseModel) -> str:
    """Compute a 16-char hex digest for a string or Pydantic model (byte-stable)."""
    payload = value.model_dump_json() if isinstance(value, BaseModel) else value
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_CACHE_DIR = _REPO_ROOT / "fixtures" / "cached_llm_responses"


def _current_provider_name() -> str | None:
    """Return the normalized LLM_PROVIDER name, or None if unset/empty.

    Unset/empty means "use the shared cache layout" — distinct from the
    ``resolve_provider()`` default of anthropic — so we read the env var
    directly. A typo still fails loudly via the PROVIDERS check.
    """
    raw = os.environ.get("LLM_PROVIDER")
    if not raw:
        return None
    name = raw.lower()
    if name not in PROVIDERS:
        valid = ", ".join(sorted(PROVIDERS))
        raise ValueError(f"Unknown LLM_PROVIDER={raw!r}. Valid options: {valid}.")
    return name


def _shared_cache_path(cache_key: str) -> Path:
    return _CACHE_DIR / f"{cache_key}.json"


def _provider_cache_path(cache_key: str, provider: str) -> Path:
    return _CACHE_DIR / provider / f"{cache_key}.json"


def _cache_path(cache_key: str) -> Path:
    """Resolve the write target: ``<provider>/`` subdir if set, else shared top-level."""
    provider = _current_provider_name()
    if provider is None:
        return _shared_cache_path(cache_key)
    return _provider_cache_path(cache_key, provider)


def _load_cache(cache_key: str) -> LLMResponse:
    """Read a cached response, preferring ``<provider>/<key>.json`` over the shared baseline."""
    provider = _current_provider_name()
    paths_checked: list[Path] = []
    if provider is not None:
        paths_checked.append(_provider_cache_path(cache_key, provider))
    paths_checked.append(_shared_cache_path(cache_key))

    for path in paths_checked:
        if path.exists():
            data = json.loads(path.read_text())
            return LLMResponse(
                text=data["text"],
                input_tokens=data["input_tokens"],
                output_tokens=data["output_tokens"],
                cached=True,
            )

    checked_str = ", ".join(str(p) for p in paths_checked)
    raise LLMCacheMiss(
        f"Cache miss for key '{cache_key}'. Checked: {checked_str}. "
        f"Run with LLM_MODE=record to generate, or set LLM_MODE=live. "
        f"If you have a shared fixture, unset LLM_PROVIDER to use it."
    )


def _save_cache(cache_key: str, response: LLMResponse) -> None:
    path = _cache_path(cache_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "text": response.text,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
            },
            indent=2,
        )
    )


def _live_call(req: LLMCall) -> LLMResponse:
    spec = resolve_provider()
    if req.model is None:
        model = os.environ.get("LLM_MODEL") or spec.default_model
        req = replace(req, model=model)
    return spec.factory().call(req)


class LLMClient:
    """Multi-provider LLM client with ``LLM_MODE`` of cache / record / live.

    Provider is chosen by ``LLM_PROVIDER`` (default ``anthropic``). See the
    README's cache-layout section for the fixture path rules.
    """

    def __init__(self) -> None:
        self._mode = os.environ.get("LLM_MODE", "cache")

    def _dispatch(self, req: LLMCall) -> LLMResponse:
        """Mode-aware fetch with no cache-write side effect."""
        if self._mode == "cache":
            if req.cache_key is None:
                raise LLMCacheMiss("cache_key is required when LLM_MODE=cache")
            return _load_cache(req.cache_key)
        return _live_call(req)

    def call(self, req: LLMCall) -> LLMResponse:
        response = self._dispatch(req)
        # Skip empty bodies — happens when Gemini hits max_output_tokens on
        # hidden reasoning — so we don't poison the cache with blanks.
        if self._mode == "record" and req.cache_key and response.text:
            _save_cache(req.cache_key, response)
        return response

    def call_json(self, req: LLMCall, schema: type[BaseModel]) -> BaseModel:
        response = self._dispatch(req)
        stripped = _strip_markdown_fences(response.text)
        if stripped is not response.text:
            response = replace(response, text=stripped)
        try:
            parsed = schema.model_validate_json(response.text)
        except (ValidationError, ValueError) as exc:
            if self._mode == "cache":
                raise LLMInvalidJSON(
                    f"Cached response did not match schema {schema.__name__}: {exc}. "
                    f"Regenerate fixtures with: python scripts/generate_fixtures.py"
                ) from exc
            # Retry once with a correction appended to the system prompt. The
            # retry's response is never cached — its prompt differs from the
            # original, so caching it under the original key would be a lie.
            schema_def = json.dumps(schema.model_json_schema(), indent=2)
            correction_req = LLMCall(
                system=(
                    req.system
                    + f"\n\nYour previous response did not parse as JSON matching the schema: "
                    f"{exc}. The expected JSON schema is:\n{schema_def}\n"
                    f"Return ONLY valid JSON that conforms to this schema, "
                    f"with no markdown fences or surrounding prose."
                ),
                user=req.user,
                model=req.model,
                max_tokens=req.max_tokens,
                response_format="json",
                cache_key=None,
            )
            retry_response = self._dispatch(correction_req)
            try:
                return schema.model_validate_json(
                    _strip_markdown_fences(retry_response.text)
                )
            except (ValidationError, ValueError) as retry_exc:
                raise LLMInvalidJSON(
                    f"LLM response failed schema validation after retry: {retry_exc}"
                ) from retry_exc
        if self._mode == "record" and req.cache_key:
            _save_cache(req.cache_key, response)
        return parsed
