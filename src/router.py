"""Core router — classifies tasks, selects the best model, handles failover."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from src.classifier import TaskClassifier, TaskType, TASK_MODEL_SCORES
from src.load_balancer import LoadBalancer, Strategy
from src.providers.base import BaseProvider, ProviderResponse

logger = logging.getLogger(__name__)

# Scoring weights for model selection
WEIGHTS = {
    "task_match": 0.35,
    "latency": 0.20,
    "cost": 0.20,
    "availability": 0.15,
    "success_rate": 0.10,
}


@dataclass
class RoutingDecision:
    """Records why a particular model was selected."""

    task_type: str
    confidence: float
    selected_model: str
    selected_provider: str
    score: float
    scores_breakdown: dict[str, float] = field(default_factory=dict)
    alternatives: list[dict[str, Any]] = field(default_factory=list)
    failover_count: int = 0


class ModelRouter:
    """Intelligent router that selects the best model for each request."""

    def __init__(
        self,
        classifier: TaskClassifier | None = None,
        load_balancer: LoadBalancer | None = None,
        max_failover_attempts: int = 3,
    ):
        self.classifier = classifier or TaskClassifier()
        self.load_balancer = load_balancer or LoadBalancer(Strategy.LEAST_LATENCY)
        self.max_failover_attempts = max_failover_attempts
        # Model -> provider name mapping (which provider serves which model)
        self._model_provider_map: dict[str, str] = {}
        # Model -> cost per 1K tokens (average of input + output)
        self._model_costs: dict[str, float] = {}
        # Track routing decisions for metrics
        self._routing_history: list[RoutingDecision] = []

    def register_model(
        self,
        model_name: str,
        provider_name: str,
        cost_per_1k: float = 0.01,
    ):
        """Register a model with its provider and cost."""
        self._model_provider_map[model_name] = provider_name
        self._model_costs[model_name] = cost_per_1k

    def _score_model(
        self,
        model_name: str,
        task_type: TaskType,
        task_scores: dict[str, float],
    ) -> tuple[float, dict[str, float]]:
        """Score a model for a given task type.

        Returns (total_score, breakdown).
        """
        # Task match score from classifier
        task_match = task_scores.get(model_name, 0.5)

        # Latency score (inverse — lower is better, normalized)
        provider_name = self._model_provider_map.get(model_name)
        provider = None
        for entry in self.load_balancer._entries.values():
            if entry.provider.name == provider_name:
                provider = entry.provider
                break

        latency_score = 1.0
        if provider and provider._total_requests > 0:
            # Normalize: 0ms=1.0, 5000ms=0.0
            latency_score = max(0.0, 1.0 - (provider.avg_latency_ms / 5000.0))

        # Cost score (inverse — cheaper is better)
        cost = self._model_costs.get(model_name, 0.01)
        # Normalize: $0=1.0, $0.05/1k=0.0
        cost_score = max(0.0, 1.0 - (cost / 0.05))

        # Availability score
        avail_score = 1.0
        if provider:
            if not provider.is_available:
                avail_score = 0.0
            elif provider.status.value == "degraded":
                avail_score = 0.5

        # Success rate
        success_score = provider.success_rate if provider else 1.0

        breakdown = {
            "task_match": round(task_match, 3),
            "latency": round(latency_score, 3),
            "cost": round(cost_score, 3),
            "availability": round(avail_score, 3),
            "success_rate": round(success_score, 3),
        }

        total = (
            WEIGHTS["task_match"] * task_match
            + WEIGHTS["latency"] * latency_score
            + WEIGHTS["cost"] * cost_score
            + WEIGHTS["availability"] * avail_score
            + WEIGHTS["success_rate"] * success_score
        )

        return round(total, 4), breakdown

    def select_model(
        self, message: str, force_task: str | None = None
    ) -> tuple[str, str, RoutingDecision]:
        """Select the best model for a message.

        Args:
            message: The user's message content.
            force_task: Override classification (e.g., "math", "code").

        Returns:
            (model_name, provider_name, routing_decision)
        """
        # Classify the task
        if force_task:
            task_type = TaskType(force_task)
            classification = type("C", (), {
                "task_type": task_type,
                "confidence": 1.0,
                "matched_keywords": ["forced"],
            })()
        else:
            classification = self.classifier.classify(message)

        task_type = classification.task_type
        task_scores = TASK_MODEL_SCORES.get(task_type, {})

        # Score all registered models
        model_scores: list[tuple[str, float, dict[str, float]]] = []
        for model_name in self._model_provider_map:
            score, breakdown = self._score_model(model_name, task_type, task_scores)
            model_scores.append((model_name, score, breakdown))

        # Sort by score descending
        model_scores.sort(key=lambda x: x[1], reverse=True)

        if not model_scores:
            raise RuntimeError("No models registered in the router")

        best_model, best_score, best_breakdown = model_scores[0]
        best_provider = self._model_provider_map[best_model]

        alternatives = [
            {
                "model": m,
                "provider": self._model_provider_map[m],
                "score": s,
                "breakdown": b,
            }
            for m, s, b in model_scores[1:4]  # Top 3 alternatives
        ]

        decision = RoutingDecision(
            task_type=task_type.value,
            confidence=classification.confidence,
            selected_model=best_model,
            selected_provider=best_provider,
            score=best_score,
            scores_breakdown=best_breakdown,
            alternatives=alternatives,
        )

        self._routing_history.append(decision)
        return best_model, best_provider, decision

    async def route(
        self,
        messages: list[dict[str, str]],
        model: str = "auto",
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs,
    ) -> tuple[ProviderResponse, RoutingDecision]:
        """Route a request to the best provider with automatic failover.

        Args:
            messages: Chat messages in OpenAI format.
            model: "auto" for intelligent routing, or a specific task/model name.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.

        Returns:
            (response, routing_decision)
        """
        # Determine routing
        if model == "auto":
            last_msg = messages[-1]["content"] if messages else ""
            selected_model, selected_provider, decision = self.select_model(last_msg)
        elif model in TaskType.__members__.values() or model in [
            "math", "code", "creative", "general", "analysis"
        ]:
            last_msg = messages[-1]["content"] if messages else ""
            selected_model, selected_provider, decision = self.select_model(
                last_msg, force_task=model
            )
        else:
            # Specific model requested
            provider = self._model_provider_map.get(model)
            if not provider:
                raise ValueError(f"Unknown model: {model}")
            selected_model = model
            selected_provider = provider
            decision = RoutingDecision(
                task_type="direct",
                confidence=1.0,
                selected_model=model,
                selected_provider=provider,
                score=1.0,
            )

        # Try with failover
        last_error = None
        tried_providers: set[str] = set()

        for attempt in range(self.max_failover_attempts):
            try:
                # Get the provider from load balancer
                entry_candidates = [
                    e for e in self.load_balancer._entries.values()
                    if e.provider.name == selected_provider
                ]
                if not entry_candidates:
                    raise RuntimeError(f"Provider {selected_provider} not found")

                provider_instance = entry_candidates[0].provider

                response = await provider_instance.complete(
                    messages=messages,
                    model=selected_model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **kwargs,
                )

                # Record success
                self.load_balancer.record_success(selected_provider)
                decision.failover_count = attempt
                return response, decision

            except Exception as e:
                last_error = e
                tried_providers.add(selected_provider)
                self.load_balancer.record_failure(selected_provider)
                logger.warning(
                    f"Attempt {attempt + 1} failed with {selected_provider}: {e}"
                )

                # Try next best model for failover
                if attempt < self.max_failover_attempts - 1:
                    for alt in decision.alternatives:
                        if alt["provider"] not in tried_providers:
                            selected_model = alt["model"]
                            selected_provider = alt["provider"]
                            decision.failover_count = attempt + 1
                            logger.info(
                                f"Failing over to {selected_model} via {selected_provider}"
                            )
                            break

        raise RuntimeError(
            f"All {self.max_failover_attempts} attempts failed. "
            f"Last error: {last_error}"
        )

    def get_routing_stats(self) -> dict[str, Any]:
        """Get statistics about routing decisions."""
        if not self._routing_history:
            return {"total_routes": 0}

        task_counts: dict[str, int] = {}
        model_counts: dict[str, int] = {}
        for d in self._routing_history:
            task_counts[d.task_type] = task_counts.get(d.task_type, 0) + 1
            model_counts[d.selected_model] = model_counts.get(d.selected_model, 0) + 1

        return {
            "total_routes": len(self._routing_history),
            "routes_by_task": task_counts,
            "routes_by_model": model_counts,
            "avg_confidence": round(
                sum(d.confidence for d in self._routing_history)
                / len(self._routing_history),
                3,
            ),
            "total_failovers": sum(d.failover_count for d in self._routing_history),
        }
