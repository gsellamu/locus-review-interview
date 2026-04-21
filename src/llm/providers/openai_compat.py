import os

from llm.schemas import LLMCall, LLMResponse


class OpenAICompatibleProvider:
    """Provider for any service speaking the OpenAI chat-completions wire format.

    Used for OpenAI, Groq, OpenRouter, and others. Parameterize by ``base_url``
    (None for OpenAI's default) and ``api_key_env``.
    """

    def __init__(self, base_url: str | None, api_key_env: str) -> None:
        self.base_url = base_url
        self.api_key_env = api_key_env

    def call(self, req: LLMCall) -> LLMResponse:
        api_key = os.environ.get(self.api_key_env)
        if not api_key:
            raise OSError(
                f"{self.api_key_env} is not set. "
                "Export it or use LLM_MODE=cache to replay fixtures."
            )
        from openai import OpenAI

        client = OpenAI(api_key=api_key, base_url=self.base_url, timeout=req.timeout)
        json_mode = req.response_format == "json"
        completion = client.chat.completions.create(
            model=req.model,
            max_tokens=req.max_tokens,
            temperature=0,
            messages=[
                {"role": "system", "content": req.system},
                {"role": "user", "content": req.user},
            ],
            **({"response_format": {"type": "json_object"}} if json_mode else {}),
        )
        choice = completion.choices[0].message.content or ""
        usage = completion.usage
        return LLMResponse(
            text=choice,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            cached=False,
        )
