"""Base provider interface for LLM API backends."""

from __future__ import annotations

import abc
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator


class ProviderStatus(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"


@dataclass
class ProviderResponse:
    """Standardized response from any provider."""

    content: str
    model: str
    provider: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    finish_reason: str = "stop"
    raw_response: dict[str, Any] = field(default_factory=dict)

    @property
    def cost(self) -> float:
        """Calculate cost based on token counts and model pricing."""
        from src.providers.openai_compat import MODEL_PRICING

        pricing = MODEL_PRICING.get(self.model, {"input": 0, "output": 0})
        return (
            self.prompt_tokens * pricing["input"]
            + self.completion_tokens * pricing["output"]
        ) / 1000


class BaseProvider(abc.ABC):
    """Abstract base class for LLM providers."""

    def __init__(self, name: str, api_key: str = "", base_url: str = "", **kwargs):
        self.name = name
        self.api_key = api_key
        self.base_url = base_url
        self.status = ProviderStatus.HEALTHY
        self._config = kwargs
        # Metrics tracking
        self._total_requests = 0
        self._total_errors = 0
        self._total_latency_ms = 0.0

    @abc.abstractmethod
    async def complete(
        self,
        messages: list[dict[str, str]],
        model: str,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs,
    ) -> ProviderResponse:
        """Send a completion request to the provider."""
        ...

    @abc.abstractmethod
    async def list_models(self) -> list[str]:
        """Return list of available model identifiers."""
        ...

    async def health_check(self) -> ProviderStatus:
        """Check provider health by listing models."""
        try:
            models = await self.list_models()
            if models:
                self.status = ProviderStatus.HEALTHY
            else:
                self.status = ProviderStatus.DEGRADED
        except Exception:
            self.status = ProviderStatus.UNHEALTHY
        return self.status

    def record_metrics(self, latency_ms: float, error: bool = False):
        """Record request metrics for load balancing decisions."""
        self._total_requests += 1
        self._total_latency_ms += latency_ms
        if error:
            self._total_errors += 1

    @property
    def avg_latency_ms(self) -> float:
        if self._total_requests == 0:
            return 0.0
        return self._total_latency_ms / self._total_requests

    @property
    def success_rate(self) -> float:
        if self._total_requests == 0:
            return 1.0
        return 1.0 - (self._total_errors / self._total_requests)

    @property
    def is_available(self) -> bool:
        return self.status != ProviderStatus.UNHEALTHY

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status.value,
            "total_requests": self._total_requests,
            "avg_latency_ms": round(self.avg_latency_ms, 2),
            "success_rate": round(self.success_rate, 4),
        }
