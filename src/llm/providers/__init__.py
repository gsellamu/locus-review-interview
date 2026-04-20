import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from llm.schemas import LLMCall, LLMResponse


class Provider(Protocol):
    def call(self, req: LLMCall) -> LLMResponse: ...


@dataclass(frozen=True)
class ProviderSpec:
    factory: Callable[[], Provider]
    api_key_env: str
    default_model: str


def _anthropic_factory() -> Provider:
    from llm.providers.anthropic import AnthropicProvider

    return AnthropicProvider()


def _gemini_factory() -> Provider:
    from llm.providers.gemini import GeminiProvider

    return GeminiProvider()


def _openai_compat_factory(base_url: str | None, api_key_env: str) -> Callable[[], Provider]:
    def _build() -> Provider:
        from llm.providers.openai_compat import OpenAICompatibleProvider

        return OpenAICompatibleProvider(base_url=base_url, api_key_env=api_key_env)

    return _build


PROVIDERS: dict[str, ProviderSpec] = {
    "anthropic": ProviderSpec(
        factory=_anthropic_factory,
        api_key_env="ANTHROPIC_API_KEY",
        default_model="claude-sonnet-4-5",
    ),
    "gemini": ProviderSpec(
        factory=_gemini_factory,
        api_key_env="GEMINI_API_KEY",
        # 2.5-flash-lite has the largest free-tier quota (15 RPM, 1K RPD) and no
        # thinking mode — 2.5-flash burns max_output_tokens on hidden reasoning
        # and flakes under load for structured-output calls like ours.
        default_model="gemini-2.5-flash-lite",
    ),
    "openai": ProviderSpec(
        factory=_openai_compat_factory(None, "OPENAI_API_KEY"),
        api_key_env="OPENAI_API_KEY",
        default_model="gpt-4o-mini",
    ),
    "groq": ProviderSpec(
        factory=_openai_compat_factory("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
        api_key_env="GROQ_API_KEY",
        default_model="llama-3.3-70b-versatile",
    ),
    "openrouter": ProviderSpec(
        factory=_openai_compat_factory("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
        api_key_env="OPENROUTER_API_KEY",
        default_model="meta-llama/llama-3.3-70b-instruct:free",
    ),
}


def resolve_provider(name: str | None = None) -> ProviderSpec:
    resolved = (name or os.environ.get("LLM_PROVIDER") or "anthropic").lower()
    if resolved not in PROVIDERS:
        valid = ", ".join(sorted(PROVIDERS))
        raise ValueError(f"Unknown LLM_PROVIDER={resolved!r}. Valid options: {valid}.")
    return PROVIDERS[resolved]
