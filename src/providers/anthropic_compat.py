"""Anthropic-compatible provider for Claude models."""

from __future__ import annotations

import time

import httpx

from src.providers.base import BaseProvider, ProviderResponse

ANTHROPIC_PRICING: dict[str, dict[str, float]] = {
    "claude-3-5-sonnet-20241022": {"input": 0.003, "output": 0.015},
    "claude-3-opus-20240229": {"input": 0.015, "output": 0.075},
    "claude-3-haiku-20240307": {"input": 0.00025, "output": 0.00125},
    "claude-sonnet-4-20250514": {"input": 0.003, "output": 0.015},
}


class AnthropicProvider(BaseProvider):
    """Provider for Anthropic's Claude API."""

    def __init__(
        self,
        name: str = "anthropic",
        api_key: str = "",
        base_url: str = "https://api.anthropic.com",
        default_model: str = "claude-sonnet-4-20250514",
        api_version: str = "2023-06-01",
        **kwargs,
    ):
        super().__init__(name=name, api_key=api_key, base_url=base_url, **kwargs)
        self.default_model = default_model
        self.api_version = api_version
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": self.api_version,
                    "Content-Type": "application/json",
                },
                timeout=httpx.Timeout(120.0, connect=10.0),
            )
        return self._client

    def _convert_messages(
        self, messages: list[dict[str, str]]
    ) -> tuple[str, list[dict[str, str]]]:
        """Convert OpenAI-style messages to Anthropic format."""
        system = ""
        anthropic_msgs = []
        for msg in messages:
            if msg["role"] == "system":
                system = msg["content"]
            else:
                anthropic_msgs.append(
                    {"role": msg["role"], "content": msg["content"]}
                )
        return system, anthropic_msgs

    async def complete(
        self,
        messages: list[dict[str, str]],
        model: str = "",
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs,
    ) -> ProviderResponse:
        model = model or self.default_model
        client = await self._get_client()
        start = time.monotonic()

        try:
            system, anthropic_msgs = self._convert_messages(messages)

            payload: dict = {
                "model": model,
                "messages": anthropic_msgs,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            if system:
                payload["system"] = system
            payload.update(kwargs)

            resp = await client.post("/v1/messages", json=payload)
            resp.raise_for_status()
            data = resp.json()

            latency_ms = (time.monotonic() - start) * 1000
            usage = data.get("usage", {})

            content_blocks = data.get("content", [])
            content = "".join(
                b.get("text", "") for b in content_blocks if b.get("type") == "text"
            )

            self.record_metrics(latency_ms)

            return ProviderResponse(
                content=content,
                model=data.get("model", model),
                provider=self.name,
                prompt_tokens=usage.get("input_tokens", 0),
                completion_tokens=usage.get("output_tokens", 0),
                total_tokens=usage.get("input_tokens", 0)
                + usage.get("output_tokens", 0),
                latency_ms=latency_ms,
                finish_reason=data.get("stop_reason", "stop"),
                raw_response=data,
            )
        except Exception as e:
            latency_ms = (time.monotonic() - start) * 1000
            self.record_metrics(latency_ms, error=True)
            raise RuntimeError(f"Anthropic API error: {e}") from e

    async def list_models(self) -> list[str]:
        return list(ANTHROPIC_PRICING.keys())

    async def close(self):
        if self._client and not self._client.is_closed:
            await self._client.aclose()
