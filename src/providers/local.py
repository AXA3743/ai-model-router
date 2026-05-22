"""Local model provider for self-hosted models (vLLM, Ollama, llama.cpp, etc.)."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx

from src.providers.base import BaseProvider, ProviderResponse


class LocalModelProvider(BaseProvider):
    """Provider for locally hosted models via OpenAI-compatible server."""

    def __init__(
        self,
        name: str = "local",
        base_url: str = "http://localhost:11434/v1",
        default_model: str = "local-model",
        api_key: str = "not-needed",
        **kwargs,
    ):
        super().__init__(name=name, api_key=api_key, base_url=base_url, **kwargs)
        self.default_model = default_model
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.base_url,
                headers={"Content-Type": "application/json"},
                timeout=httpx.Timeout(300.0, connect=10.0),
            )
        return self._client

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
            payload = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            payload.update(kwargs)

            resp = await client.post("/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()

            latency_ms = (time.monotonic() - start) * 1000
            usage = data.get("usage", {})
            choice = data.get("choices", [{}])[0]

            self.record_metrics(latency_ms)

            return ProviderResponse(
                content=choice.get("message", {}).get("content", ""),
                model=data.get("model", model),
                provider=self.name,
                prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=usage.get("completion_tokens", 0),
                total_tokens=usage.get("total_tokens", 0),
                latency_ms=latency_ms,
                finish_reason=choice.get("finish_reason", "stop"),
                raw_response=data,
            )
        except Exception as e:
            latency_ms = (time.monotonic() - start) * 1000
            self.record_metrics(latency_ms, error=True)
            raise RuntimeError(f"Local model error: {e}") from e

    async def list_models(self) -> list[str]:
        try:
            client = await self._get_client()
            resp = await client.get("/models")
            resp.raise_for_status()
            data = resp.json()
            return [m["id"] for m in data.get("data", [])]
        except Exception:
            return [self.default_model]

    async def close(self):
        if self._client and not self._client.is_closed:
            await self._client.aclose()
