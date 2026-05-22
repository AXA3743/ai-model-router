"""AI Model Router — FastAPI server exposing an OpenAI-compatible /v1/chat/completions endpoint."""

from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.classifier import TaskClassifier
from src.cost_tracker.optimizer import BudgetConfig, CostTracker
from src.load_balancer import LoadBalancer, Strategy
from src.monitoring.dashboard import MetricsDashboard
from src.providers.anthropic_compat import AnthropicProvider
from src.providers.base import BaseProvider
from src.providers.local import LocalModelProvider
from src.providers.openai_compat import MODEL_PRICING, OpenAIProvider
from src.router import ModelRouter

logger = logging.getLogger("ai-model-router")


# ── Pydantic models ──────────────────────────────────────────────


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "auto"
    messages: list[ChatMessage]
    temperature: float = 0.7
    max_tokens: int = 2048
    stream: bool = False
    top_p: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    stop: list[str] | None = None


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: str = "stop"


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: Usage
    # Extra routing metadata
    routing: dict[str, Any] | None = None


class ModelInfo(BaseModel):
    id: str
    object: str = "model"
    created: int
    owned_by: str = "ai-model-router"


class ModelList(BaseModel):
    object: str = "list"
    data: list[ModelInfo]


# ── Application setup ────────────────────────────────────────────

# Global instances — initialized in lifespan
router: ModelRouter | None = None
cost_tracker: CostTracker | None = None
metrics: MetricsDashboard | None = None
load_balancer: LoadBalancer | None = None


def _build_router() -> ModelRouter:
    """Build the router with providers from environment variables."""
    global load_balancer, cost_tracker, metrics

    classifier = TaskClassifier()
    load_balancer = LoadBalancer(Strategy.LEAST_LATENCY)
    cost_tracker = CostTracker(
        budget=BudgetConfig(
            daily_limit=float(os.getenv("DAILY_BUDGET", "50")),
            monthly_limit=float(os.getenv("MONTHLY_BUDGET", "500")),
        ),
        persist_path="data/costs.json",
    )
    metrics = MetricsDashboard(export_path="data/metrics.json")

    model_router = ModelRouter(
        classifier=classifier,
        load_balancer=load_balancer,
        max_failover_attempts=3,
    )

    # Register OpenAI provider
    openai_key = os.getenv("OPENAI_API_KEY", "")
    if openai_key:
        openai_provider = OpenAIProvider(
            name="openai",
            api_key=openai_key,
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            default_model="gpt-4o",
        )
        load_balancer.add_provider(openai_provider, weight=1.0)
        model_router.register_model("gpt-4o", "openai", cost_per_1k=0.01)
        model_router.register_model("gpt-4o-mini", "openai", cost_per_1k=0.0003)

    # Register DeepSeek provider
    deepseek_key = os.getenv("DEEPSEEK_API_KEY", "")
    if deepseek_key:
        deepseek_provider = OpenAIProvider(
            name="deepseek",
            api_key=deepseek_key,
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
            default_model="deepseek-coder",
        )
        load_balancer.add_provider(deepseek_provider, weight=1.0)
        model_router.register_model("deepseek-coder", "deepseek", cost_per_1k=0.0002)
        model_router.register_model("deepseek-chat", "deepseek", cost_per_1k=0.0002)

    # Register MiMo provider
    mimo_key = os.getenv("MIMO_API_KEY", "")
    mimo_url = os.getenv("MIMO_API_URL", "")
    if mimo_key and mimo_url:
        mimo_provider = OpenAIProvider(
            name="mimo",
            api_key=mimo_key,
            base_url=mimo_url,
            default_model="MiMo-7B-RL",
        )
        load_balancer.add_provider(mimo_provider, weight=1.0)
        model_router.register_model("mimo", "mimo", cost_per_1k=0.0004)
        model_router.register_model("MiMo-7B-RL", "mimo", cost_per_1k=0.0004)

    # Register Anthropic provider
    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "")
    if anthropic_key:
        anthropic_provider = AnthropicProvider(
            name="anthropic",
            api_key=anthropic_key,
        )
        load_balancer.add_provider(anthropic_provider, weight=1.0)
        model_router.register_model("claude-sonnet-4-20250514", "anthropic", cost_per_1k=0.009)
        model_router.register_model("claude-3-opus-20240229", "anthropic", cost_per_1k=0.045)
        model_router.register_model("claude-3-haiku-20240307", "anthropic", cost_per_1k=0.00075)

    # Register local model provider (if configured)
    local_url = os.getenv("LOCAL_MODEL_URL", "")
    if local_url:
        local_provider = LocalModelProvider(
            name="local",
            base_url=local_url,
            default_model=os.getenv("LOCAL_MODEL_NAME", "local-model"),
        )
        load_balancer.add_provider(local_provider, weight=0.8)
        model_router.register_model("local-model", "local", cost_per_1k=0.0)

    return model_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and teardown the router."""
    global router
    router = _build_router()
    # Start health checks
    await load_balancer.start_health_checks(interval=30)
    logger.info("AI Model Router started")
    yield
    await load_balancer.stop_health_checks()
    logger.info("AI Model Router stopped")


# ── FastAPI app ──────────────────────────────────────────────────

app = FastAPI(
    title="AI Model Router",
    description="Intelligent routing for LLM APIs — OpenAI-compatible endpoint",
    version="1.0.0",
    lifespan=lifespan,
)


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(request: ChatCompletionRequest):
    """OpenAI-compatible chat completions endpoint with intelligent routing."""
    if not router:
        raise HTTPException(status_code=503, detail="Router not initialized")

    start = time.monotonic()
    messages = [m.model_dump() for m in request.messages]

    try:
        response, decision = await router.route(
            messages=messages,
            model=request.model,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )

        latency_ms = (time.monotonic() - start) * 1000

        # Track cost
        cost = response.cost
        if cost_tracker:
            cost_tracker.record(
                model=response.model,
                provider=response.provider,
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                cost=cost,
                task_type=decision.task_type,
            )

        # Track metrics
        if metrics:
            metrics.record_request(
                model=response.model,
                provider=response.provider,
                task_type=decision.task_type,
                latency_ms=latency_ms,
                tokens_in=response.prompt_tokens,
                tokens_out=response.completion_tokens,
                cost=cost,
                success=True,
            )

        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:24]}",
            created=int(time.time()),
            model=response.model,
            choices=[
                ChatCompletionChoice(
                    message=ChatMessage(role="assistant", content=response.content),
                    finish_reason=response.finish_reason,
                )
            ],
            usage=Usage(
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                total_tokens=response.total_tokens,
            ),
            routing={
                "task_type": decision.task_type,
                "confidence": decision.confidence,
                "score": decision.score,
                "failover_count": decision.failover_count,
            },
        )
    except Exception as e:
        latency_ms = (time.monotonic() - start) * 1000
        if metrics:
            metrics.record_request(
                model=request.model,
                provider="unknown",
                task_type="unknown",
                latency_ms=latency_ms,
                success=False,
                error=str(e),
            )
        logger.error(f"Request failed: {e}")
        raise HTTPException(status_code=502, detail=str(e))


@app.get("/v1/models")
async def list_models():
    """List available models."""
    models = []
    if router:
        for model_name in router._model_provider_map:
            models.append(
                ModelInfo(
                    id=model_name,
                    created=int(time.time()),
                    owned_by=router._model_provider_map.get(model_name, "unknown"),
                )
            )
    # Always include "auto" for intelligent routing
    models.insert(0, ModelInfo(id="auto", created=int(time.time()), owned_by="router"))
    return ModelList(data=models)


@app.get("/metrics")
async def get_metrics():
    """Get routing metrics in JSON format."""
    if not metrics:
        raise HTTPException(status_code=503, detail="Metrics not available")
    return JSONResponse(content=metrics.get_summary())


@app.get("/metrics/prometheus")
async def get_prometheus_metrics():
    """Get metrics in Prometheus text format."""
    if not metrics:
        raise HTTPException(status_code=503, detail="Metrics not available")
    from fastapi.responses import PlainTextResponse
    return PlainTextResponse(content=metrics.get_prometheus_format())


@app.get("/routing/stats")
async def get_routing_stats():
    """Get routing decision statistics."""
    if not router:
        raise HTTPException(status_code=503, detail="Router not initialized")
    return JSONResponse(content=router.get_routing_stats())


@app.get("/cost")
async def get_cost():
    """Get cost tracking information."""
    if not cost_tracker:
        raise HTTPException(status_code=503, detail="Cost tracker not available")
    return JSONResponse(content=cost_tracker.get_cost_breakdown())


@app.get("/health")
async def health():
    """Health check endpoint."""
    status = {"status": "healthy", "providers": {}}
    if load_balancer:
        status["providers"] = load_balancer.get_status()
    return JSONResponse(content=status)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(
        "server:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=False,
    )
