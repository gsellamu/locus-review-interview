import os
from dataclasses import dataclass, field
from typing import Literal


class LLMCacheMiss(Exception):
    """Raised when LLM_MODE=cache and the cache file is absent."""


class LLMInvalidJSON(Exception):
    """Raised when LLM output could not be parsed as valid JSON after retry."""


@dataclass
class LLMCall:
    """A request to an LLM.

    ``model`` is resolved at call time: if ``LLM_MODEL`` is set it wins,
    otherwise the selected provider's default is used. Callers may still set
    ``model`` explicitly to override both.
    """

    system: str
    user: str
    model: str | None = field(default_factory=lambda: os.environ.get("LLM_MODEL") or None)
    max_tokens: int = 2048
    response_format: Literal["text", "json"] = "text"
    timeout: float = 30.0
    cache_key: str | None = None


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    cached: bool = field(default=False)
