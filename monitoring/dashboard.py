"""Metrics dashboard — tracks requests, latency, errors, and costs. Exports to JSON."""

from __future__ import annotations

import json
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class RequestMetric:
    """Single request metric record."""

    timestamp: float
    model: str
    provider: str
    task_type: str
    latency_ms: float
    tokens_in: int
    tokens_out: int
    cost: float
    success: bool
    error: str = ""


class MetricsDashboard:
    """Collect and report on routing metrics."""

    def __init__(self, export_path: str | None = None):
        self._metrics: list[RequestMetric] = []
        self._export_path = Path(export_path) if export_path else None
        self._start_time = time.time()

    def record_request(
        self,
        model: str,
        provider: str,
        task_type: str,
        latency_ms: float,
        tokens_in: int = 0,
        tokens_out: int = 0,
        cost: float = 0.0,
        success: bool = True,
        error: str = "",
    ):
        """Record metrics for a completed request."""
        metric = RequestMetric(
            timestamp=time.time(),
            model=model,
            provider=provider,
            task_type=task_type,
            latency_ms=latency_ms,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost=cost,
            success=success,
            error=error,
        )
        self._metrics.append(metric)

    def get_summary(self) -> dict[str, Any]:
        """Get a full metrics summary."""
        if not self._metrics:
            return {
                "uptime_seconds": round(time.time() - self._start_time, 1),
                "total_requests": 0,
                "requests_per_model": {},
                "requests_per_task": {},
                "latency_percentiles": {},
                "error_rate": 0.0,
                "cost_breakdown": {},
            }

        latencies = [m.latency_ms for m in self._metrics]
        successes = [m for m in self._metrics if m.success]
        failures = [m for m in self._metrics if not m.success]

        # Requests per model
        per_model: dict[str, int] = defaultdict(int)
        per_model_latency: dict[str, list[float]] = defaultdict(list)
        per_model_cost: dict[str, float] = defaultdict(float)
        for m in self._metrics:
            per_model[m.model] += 1
            per_model_latency[m.model].append(m.latency_ms)
            per_model_cost[m.model] += m.cost

        # Requests per task type
        per_task: dict[str, int] = defaultdict(int)
        for m in self._metrics:
            per_task[m.task_type] += 1

        # Error details
        error_types: dict[str, int] = defaultdict(int)
        for m in failures:
            err_key = m.error[:100] if m.error else "unknown"
            error_types[err_key] += 1

        # Calculate percentiles
        sorted_lat = sorted(latencies)
        n = len(sorted_lat)
        percentiles = {
            "p50": round(sorted_lat[int(n * 0.5)], 1) if n > 0 else 0,
            "p90": round(sorted_lat[int(n * 0.9)], 1) if n > 0 else 0,
            "p95": round(sorted_lat[int(n * 0.95)], 1) if n > 0 else 0,
            "p99": round(sorted_lat[min(int(n * 0.99), n - 1)], 1) if n > 0 else 0,
            "mean": round(statistics.mean(latencies), 1) if latencies else 0,
        }

        # Per-model latency breakdown
        model_latency_stats = {}
        for model, lats in per_model_latency.items():
            sl = sorted(lats)
            mn = len(sl)
            model_latency_stats[model] = {
                "count": len(lats),
                "p50": round(sl[int(mn * 0.5)], 1) if mn > 0 else 0,
                "p95": round(sl[min(int(mn * 0.95), mn - 1)], 1) if mn > 0 else 0,
                "mean": round(statistics.mean(lats), 1),
            }

        return {
            "uptime_seconds": round(time.time() - self._start_time, 1),
            "total_requests": len(self._metrics),
            "successful_requests": len(successes),
            "failed_requests": len(failures),
            "error_rate": round(len(failures) / len(self._metrics), 4),
            "requests_per_model": dict(per_model),
            "requests_per_task": dict(per_task),
            "latency_percentiles": percentiles,
            "latency_per_model": model_latency_stats,
            "cost_breakdown": {
                "total": round(sum(per_model_cost.values()), 4),
                "per_model": {k: round(v, 4) for k, v in per_model_cost.items()},
            },
            "error_types": dict(error_types),
        }

    def export_json(self, path: str | None = None) -> str:
        """Export metrics to JSON file."""
        target = Path(path) if path else self._export_path
        summary = self.get_summary()
        json_str = json.dumps(summary, indent=2, default=str)

        if target:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json_str)

        return json_str

    def get_prometheus_format(self) -> str:
        """Export metrics in Prometheus text format."""
        summary = self.get_summary()
        lines = []

        lines.append(f'# HELP ai_router_requests_total Total routed requests')
        lines.append(f'# TYPE ai_router_requests_total counter')
        lines.append(f'ai_router_requests_total {summary["total_requests"]}')

        lines.append(f'# HELP ai_router_error_rate Request error rate')
        lines.append(f'# TYPE ai_router_error_rate gauge')
        lines.append(f'ai_router_error_rate {summary["error_rate"]}')

        lines.append(f'# HELP ai_router_latency_ms Request latency in milliseconds')
        lines.append(f'# TYPE ai_router_latency_ms summary')
        for label, val in summary["latency_percentiles"].items():
            lines.append(f'ai_router_latency_ms{{quantile="{label}"}} {val}')

        lines.append(f'# HELP ai_router_requests_per_model Requests by model')
        lines.append(f'# TYPE ai_router_requests_per_model counter')
        for model, count in summary["requests_per_model"].items():
            lines.append(f'ai_router_requests_per_model{{model="{model}"}} {count}')

        return "\n".join(lines) + "\n"

    def reset(self):
        """Clear all metrics."""
        self._metrics.clear()
        self._start_time = time.time()
