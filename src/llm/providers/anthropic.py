import os

from llm.schemas import LLMCall, LLMResponse


class AnthropicProvider:
    def call(self, req: LLMCall) -> LLMResponse:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise OSError(
                "ANTHROPIC_API_KEY is not set. Export it or use LLM_MODE=cache to replay fixtures."
            )
        import anthropic

        client = anthropic.Anthropic(api_key=api_key, timeout=req.timeout)
        message = client.messages.create(
            model=req.model,
            max_tokens=req.max_tokens,
            system=req.system,
            messages=[{"role": "user", "content": req.user}],
        )
        text = message.content[0].text if message.content else ""
        return LLMResponse(
            text=text,
            input_tokens=message.usage.input_tokens,
            output_tokens=message.usage.output_tokens,
            cached=False,
        )
