import logging
import os
import re
import time
from collections import deque
from typing import Any, ClassVar

from llm.schemas import LLMCall, LLMResponse

logger = logging.getLogger(__name__)

# Free-tier Gemini has tight, bursty rate limits that don't always match the
# advertised RPM. Keep the default conservative; override via GEMINI_RPM_LIMIT
# on a paid tier.
_RPM_LIMIT = int(os.environ.get("GEMINI_RPM_LIMIT", "4"))
_WINDOW_SECONDS = 60.0
_DEFAULT_RETRY_SLEEP = float(os.environ.get("GEMINI_RETRY_SLEEP", "30"))
_MAX_RETRIES = 2


class GeminiQuotaExhausted(RuntimeError):
    """Raised when Gemini signals daily/unrecoverable quota exhaustion.

    Separate from rate-limit 429s so callers can tell "retry later in the run
    won't help" from "briefly throttled."
    """


class GeminiProvider:
    _call_timestamps: ClassVar[deque[float]] = deque()
    # Session-level circuit breaker: once Gemini tells us the day's quota is
    # gone, subsequent calls fail fast instead of each burning _MAX_RETRIES
    # worth of wall-clock. Reset on process restart.
    _daily_quota_dead: ClassVar[bool] = False

    def call(self, req: LLMCall) -> LLMResponse:
        if GeminiProvider._daily_quota_dead:
            raise GeminiQuotaExhausted(
                "Gemini daily quota was reported exhausted earlier in this run. "
                "Switch to LLM_MODE=cache, try a different LLM_PROVIDER, or wait "
                "for the quota window to reset."
            )

        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise OSError(
                "GEMINI_API_KEY is not set. Export it or use LLM_MODE=cache to replay fixtures."
            )
        from google import genai
        from google.genai import errors as genai_errors
        from google.genai import types

        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(req.timeout * 1000)),
        )
        json_mode = req.response_format == "json"
        config = types.GenerateContentConfig(
            system_instruction=req.system,
            max_output_tokens=req.max_tokens,
            temperature=0,
            # Disable "thinking" — 2.5-flash otherwise spends max_output_tokens
            # on hidden reasoning and returns truncated/empty JSON. No-op on
            # non-thinking models (2.5-flash-lite).
            thinking_config=types.ThinkingConfig(thinking_budget=0),
            **({"response_mime_type": "application/json"} if json_mode else {}),
        )

        for attempt in range(_MAX_RETRIES + 1):
            self._reserve_slot()
            try:
                response = client.models.generate_content(
                    model=req.model, contents=req.user, config=config
                )
                break
            except genai_errors.APIError as exc:
                if exc.code != 429:
                    raise
                quota_id = _extract_quota_id(exc.details)
                if quota_id and "PerDay" in quota_id:
                    GeminiProvider._daily_quota_dead = True
                    logger.error(
                        "Gemini daily quota exhausted (%s). Failing fast for the rest "
                        "of this run. Switch to LLM_MODE=cache or a different provider.",
                        quota_id,
                    )
                    raise GeminiQuotaExhausted(
                        f"Gemini daily quota exhausted: {quota_id}. {exc.message}"
                    ) from exc
                if attempt >= _MAX_RETRIES:
                    raise
                sleep_s = _parse_retry_delay(exc.details) or _DEFAULT_RETRY_SLEEP
                logger.warning(
                    "Gemini 429 %s (attempt %d/%d); sleeping %.1fs before retry.",
                    quota_id or "rate-limit",
                    attempt + 1,
                    _MAX_RETRIES,
                    sleep_s,
                )
                self._call_timestamps.clear()
                time.sleep(sleep_s)

        usage = response.usage_metadata
        return LLMResponse(
            text=_strip_code_fence(response.text or ""),
            input_tokens=usage.prompt_token_count or 0,
            output_tokens=usage.candidates_token_count or 0,
            cached=False,
        )

    @classmethod
    def _reserve_slot(cls) -> None:
        """Sliding-window limiter: block until a new call fits under _RPM_LIMIT."""
        now = time.monotonic()
        cls._evict_expired(now)
        if len(cls._call_timestamps) >= _RPM_LIMIT:
            wait = _WINDOW_SECONDS - (now - cls._call_timestamps[0]) + 0.25
            if wait > 0:
                time.sleep(wait)
            cls._evict_expired(time.monotonic())
        cls._call_timestamps.append(time.monotonic())

    @classmethod
    def _evict_expired(cls, now: float) -> None:
        while cls._call_timestamps and now - cls._call_timestamps[0] > _WINDOW_SECONDS:
            cls._call_timestamps.popleft()


_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?```\s*$", re.DOTALL)
_DELAY_RE = re.compile(r"(\d+(?:\.\d+)?)s")


def _strip_code_fence(text: str) -> str:
    """Remove ```json ... ``` fences Gemini sometimes wraps output in.

    LLMClient.call_json() also strips fences for all providers, so for the
    JSON path this is belt-and-suspenders.  Kept here for the raw call() path.
    """
    match = _FENCE_RE.match(text)
    return match.group(1) if match else text


def _error_block(details: Any) -> dict[str, Any] | None:
    if not isinstance(details, dict):
        return None
    error = details.get("error", details)
    return error if isinstance(error, dict) else None


def _parse_retry_delay(details: Any) -> float | None:
    """Extract retryInfo.retryDelay (e.g. "25s") from a Google API error payload."""
    error = _error_block(details)
    if error is None:
        return None
    for detail in error.get("details", []) or []:
        if not isinstance(detail, dict):
            continue
        if "RetryInfo" in str(detail.get("@type", "")):
            match = _DELAY_RE.match(str(detail.get("retryDelay", "")))
            if match:
                return float(match.group(1))
    return None


def _extract_quota_id(details: Any) -> str | None:
    """Return the first QuotaFailure violation's quotaId (e.g. "...PerDay..."), if any."""
    error = _error_block(details)
    if error is None:
        return None
    for detail in error.get("details", []) or []:
        if not isinstance(detail, dict):
            continue
        if "QuotaFailure" not in str(detail.get("@type", "")):
            continue
        for violation in detail.get("violations", []) or []:
            if isinstance(violation, dict) and violation.get("quotaId"):
                return str(violation["quotaId"])
    return None
