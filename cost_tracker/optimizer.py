"""Cost optimizer — tracks spending per model, enforces budgets, suggests cheaper alternatives."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class CostEntry:
    """A single cost record."""

    timestamp: float
    model: str
    provider: str
    prompt_tokens: int
    completion_tokens: int
    cost: float
    task_type: str = ""


@dataclass
class BudgetConfig:
    """Budget limits."""

    daily_limit: float = 50.0      # USD per day
    monthly_limit: float = 500.0   # USD per month
    per_request_limit: float = 0.50  # USD per single request
    warn_at_percent: float = 80.0   # Warn when this % of budget is used


class CostTracker:
    """Track and optimize LLM API spending."""

    def __init__(
        self,
        budget: BudgetConfig | None = None,
        persist_path: str | None = None,
    ):
        self.budget = budget or BudgetConfig()
        self._entries: list[CostEntry] = []
        self._persist_path = Path(persist_path) if persist_path else None
        self._load()

    def record(
        self,
        model: str,
        provider: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost: float,
        task_type: str = "",
    ):
        """Record a cost entry."""
        entry = CostEntry(
            timestamp=time.time(),
            model=model,
            provider=provider,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost=cost,
            task_type=task_type,
        )
        self._entries.append(entry)
        self._persist()

    def get_daily_spend(self) -> float:
        """Total spend in the current UTC day."""
        now = datetime.now(timezone.utc)
        day_start = now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        return sum(e.cost for e in self._entries if e.timestamp >= day_start)

    def get_monthly_spend(self) -> float:
        """Total spend in the current UTC month."""
        now = datetime.now(timezone.utc)
        month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0).timestamp()
        return sum(e.cost for e in self._entries if e.timestamp >= month_start)

    def check_budget(self, estimated_cost: float = 0.0) -> dict[str, Any]:
        """Check if a request would exceed budget limits.

        Returns:
            Dict with 'allowed' bool, 'reason', and 'utilization' info.
        """
        daily = self.get_daily_spend()
        monthly = self.get_monthly_spend()

        result: dict[str, Any] = {
            "allowed": True,
            "daily_spend": round(daily, 4),
            "monthly_spend": round(monthly, 4),
            "daily_limit": self.budget.daily_limit,
            "monthly_limit": self.budget.monthly_limit,
            "daily_utilization": round(daily / self.budget.daily_limit * 100, 1)
            if self.budget.daily_limit > 0
            else 0,
            "monthly_utilization": round(
                monthly / self.budget.monthly_limit * 100, 1
            )
            if self.budget.monthly_limit > 0
            else 0,
            "warnings": [],
        }

        # Per-request limit
        if estimated_cost > self.budget.per_request_limit:
            result["allowed"] = False
            result["reason"] = (
                f"Estimated cost ${estimated_cost:.4f} exceeds per-request limit "
                f"${self.budget.per_request_limit}"
            )
            return result

        # Daily limit
        if daily + estimated_cost > self.budget.daily_limit:
            result["allowed"] = False
            result["reason"] = (
                f"Would exceed daily budget (${daily:.4f} + ${estimated_cost:.4f} > "
                f"${self.budget.daily_limit})"
            )
            return result

        # Monthly limit
        if monthly + estimated_cost > self.budget.monthly_limit:
            result["allowed"] = False
            result["reason"] = (
                f"Would exceed monthly budget (${monthly:.4f} + ${estimated_cost:.4f} > "
                f"${self.budget.monthly_limit})"
            )
            return result

        # Warnings
        if result["daily_utilization"] >= self.budget.warn_at_percent:
            result["warnings"].append(
                f"Daily budget {result['daily_utilization']}% used"
            )
        if result["monthly_utilization"] >= self.budget.warn_at_percent:
            result["warnings"].append(
                f"Monthly budget {result['monthly_utilization']}% used"
            )

        return result

    def suggest_cheaper_alternative(
        self, current_model: str, task_type: str
    ) -> str | None:
        """Suggest a cheaper model for the same task type.

        Returns model name if a cheaper alternative exists, None otherwise.
        """
        from src.classifier import TASK_MODEL_SCORES, TaskType

        try:
            tt = TaskType(task_type)
        except ValueError:
            return None

        scores = TASK_MODEL_SCORES.get(tt, {})
        from src.providers.openai_compat import MODEL_PRICING

        current_cost = MODEL_PRICING.get(
            current_model, {"input": 0.01, "output": 0.03}
        )
        current_avg = (current_cost["input"] + current_cost["output"]) / 2

        best_alternative = None
        best_savings = 0.0

        for model, task_score in scores.items():
            if model == current_model:
                continue
            # Only suggest models with reasonable task suitability
            if task_score < 0.6:
                continue

            pricing = MODEL_PRICING.get(model, {"input": 0.01, "output": 0.03})
            avg_cost = (pricing["input"] + pricing["output"]) / 2
            savings = current_avg - avg_cost

            if savings > best_savings:
                best_savings = savings
                best_alternative = model

        return best_alternative

    def get_cost_breakdown(self) -> dict[str, Any]:
        """Get detailed cost breakdown by model, provider, and time."""
        by_model: dict[str, float] = {}
        by_provider: dict[str, float] = {}
        by_task: dict[str, float] = {}
        total = 0.0

        for e in self._entries:
            by_model[e.model] = by_model.get(e.model, 0) + e.cost
            by_provider[e.provider] = by_provider.get(e.provider, 0) + e.cost
            if e.task_type:
                by_task[e.task_type] = by_task.get(e.task_type, 0) + e.cost
            total += e.cost

        return {
            "total_cost": round(total, 4),
            "total_requests": len(self._entries),
            "by_model": {k: round(v, 4) for k, v in sorted(by_model.items())},
            "by_provider": {k: round(v, 4) for k, v in sorted(by_provider.items())},
            "by_task_type": {k: round(v, 4) for k, v in sorted(by_task.items())},
            "daily_spend": round(self.get_daily_spend(), 4),
            "monthly_spend": round(self.get_monthly_spend(), 4),
        }

    def _persist(self):
        """Save entries to disk if persist_path is set."""
        if not self._persist_path:
            return
        data = [
            {
                "timestamp": e.timestamp,
                "model": e.model,
                "provider": e.provider,
                "prompt_tokens": e.prompt_tokens,
                "completion_tokens": e.completion_tokens,
                "cost": e.cost,
                "task_type": e.task_type,
            }
            for e in self._entries[-1000:]  # Keep last 1000 entries
        ]
        self._persist_path.parent.mkdir(parents=True, exist_ok=True)
        self._persist_path.write_text(json.dumps(data, indent=2))

    def _load(self):
        """Load entries from disk if persist_path exists."""
        if not self._persist_path or not self._persist_path.exists():
            return
        try:
            data = json.loads(self._persist_path.read_text())
            self._entries = [CostEntry(**d) for d in data]
        except (json.JSONDecodeError, TypeError):
            self._entries = []
