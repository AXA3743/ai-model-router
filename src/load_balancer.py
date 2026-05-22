"""Load balancer with round-robin, weighted, and least-latency strategies.

Includes a circuit breaker pattern to automatically disable failing providers.
"""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from src.providers.base import BaseProvider, ProviderStatus


class Strategy(str, Enum):
    ROUND_ROBIN = "round_robin"
    WEIGHTED = "weighted"
    LEAST_LATENCY = "least_latency"


@dataclass
class CircuitBreakerState:
    """Track circuit breaker status for a provider."""

    failure_count: int = 0
    last_failure_time: float = 0.0
    is_open: bool = False
    half_open_time: float = 0.0
    # Config
    failure_threshold: int = 5
    recovery_timeout: float = 60.0  # seconds before trying again

    def record_success(self):
        self.failure_count = 0
        self.is_open = False

    def record_failure(self):
        self.failure_count += 1
        self.last_failure_time = time.monotonic()
        if self.failure_count >= self.failure_threshold:
            self.is_open = True
            self.half_open_time = self.last_failure_time + self.recovery_timeout

    def should_allow(self) -> bool:
        if not self.is_open:
            return True
        # Check if recovery timeout has passed (half-open state)
        if time.monotonic() >= self.half_open_time:
            return True
        return False

    @property
    def state_name(self) -> str:
        if not self.is_open:
            return "closed"
        if time.monotonic() >= self.half_open_time:
            return "half-open"
        return "open"


@dataclass
class ProviderEntry:
    """A provider instance with its weight and circuit breaker."""

    provider: BaseProvider
    weight: float = 1.0
    circuit_breaker: CircuitBreakerState = field(default_factory=CircuitBreakerState)


class LoadBalancer:
    """Distributes requests across providers using configurable strategies."""

    def __init__(self, strategy: Strategy = Strategy.LEAST_LATENCY):
        self.strategy = strategy
        self._entries: dict[str, ProviderEntry] = {}
        self._round_robin_index = 0
        self._health_check_interval = 30.0  # seconds
        self._health_check_task: asyncio.Task | None = None

    def add_provider(self, provider: BaseProvider, weight: float = 1.0):
        """Register a provider with the load balancer."""
        self._entries[provider.name] = ProviderEntry(
            provider=provider, weight=weight
        )

    def remove_provider(self, name: str):
        """Remove a provider from the load balancer."""
        self._entries.pop(name, None)

    def get_available_entries(self) -> list[ProviderEntry]:
        """Return entries that are available and not circuit-broken."""
        available = []
        for entry in self._entries.values():
            if (
                entry.provider.is_available
                and entry.circuit_breaker.should_allow()
            ):
                available.append(entry)
        return available

    def select(
        self,
        preferred_provider: str | None = None,
        candidate_names: list[str] | None = None,
    ) -> ProviderEntry:
        """Select a provider based on the configured strategy.

        Args:
            preferred_provider: If set and available, use this provider.
            candidate_names: Restrict selection to these provider names.

        Returns:
            The selected ProviderEntry.

        Raises:
            RuntimeError: If no providers are available.
        """
        available = self.get_available_entries()

        if candidate_names:
            available = [
                e for e in available if e.provider.name in candidate_names
            ]

        if not available:
            raise RuntimeError(
                "No providers available. All circuit breakers may be open."
            )

        # If a preferred provider is specified and available, use it
        if preferred_provider:
            for entry in available:
                if entry.provider.name == preferred_provider:
                    return entry

        if self.strategy == Strategy.ROUND_ROBIN:
            return self._select_round_robin(available)
        elif self.strategy == Strategy.WEIGHTED:
            return self._select_weighted(available)
        elif self.strategy == Strategy.LEAST_LATENCY:
            return self._select_least_latency(available)
        else:
            return available[0]

    def _select_round_robin(self, entries: list[ProviderEntry]) -> ProviderEntry:
        if not entries:
            raise RuntimeError("No available providers for round-robin")
        idx = self._round_robin_index % len(entries)
        self._round_robin_index += 1
        return entries[idx]

    def _select_weighted(self, entries: list[ProviderEntry]) -> ProviderEntry:
        """Select based on weight, with availability factored in."""
        if not entries:
            raise RuntimeError("No available providers for weighted selection")

        # Adjust weights by success rate
        best = None
        best_score = -1.0
        for entry in entries:
            score = entry.weight * entry.provider.success_rate
            if score > best_score:
                best_score = score
                best = entry
        return best  # type: ignore

    def _select_least_latency(self, entries: list[ProviderEntry]) -> ProviderEntry:
        """Select the provider with the lowest average latency."""
        if not entries:
            raise RuntimeError("No available providers for least-latency selection")

        best = None
        best_latency = float("inf")
        for entry in entries:
            lat = entry.provider.avg_latency_ms
            # If no data yet, treat as very fast (to explore)
            if entry.provider._total_requests == 0:
                return entry
            if lat < best_latency:
                best_latency = lat
                best = entry
        return best  # type: ignore

    def record_success(self, provider_name: str):
        """Record a successful request for circuit breaker tracking."""
        entry = self._entries.get(provider_name)
        if entry:
            entry.circuit_breaker.record_success()

    def record_failure(self, provider_name: str):
        """Record a failed request for circuit breaker tracking."""
        entry = self._entries.get(provider_name)
        if entry:
            entry.circuit_breaker.record_failure()

    def get_status(self) -> dict[str, Any]:
        """Get status of all providers and circuit breakers."""
        return {
            name: {
                "provider_status": entry.provider.status.value,
                "circuit_breaker": entry.circuit_breaker.state_name,
                "weight": entry.weight,
                "avg_latency_ms": round(entry.provider.avg_latency_ms, 2),
                "success_rate": round(entry.provider.success_rate, 4),
                "total_requests": entry.provider._total_requests,
            }
            for name, entry in self._entries.items()
        }

    async def start_health_checks(self, interval: float | None = None):
        """Start periodic health checking of all providers."""
        interval = interval or self._health_check_interval

        async def _check_loop():
            while True:
                for entry in self._entries.values():
                    try:
                        await entry.provider.health_check()
                    except Exception:
                        entry.provider.status = ProviderStatus.UNHEALTHY
                await asyncio.sleep(interval)

        self._health_check_task = asyncio.create_task(_check_loop())

    async def stop_health_checks(self):
        if self._health_check_task:
            self._health_check_task.cancel()
            try:
                await self._health_check_task
            except asyncio.CancelledError:
                pass
