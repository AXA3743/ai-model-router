#!/usr/bin/env python3
"""Demo script showing AI Model Router's routing decisions.

Run: python examples/routing_demo.py
"""

from __future__ import annotations

import asyncio
import json
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.classifier import TaskClassifier, TaskType, TASK_MODEL_SCORES
from src.router import ModelRouter
from src.load_balancer import LoadBalancer, Strategy
from src.providers.openai_compat import OpenAIProvider, MODEL_PRICING


# ── Demo messages to classify and route ──────────────────────────

DEMO_MESSAGES = [
    {
        "category": "Math",
        "message": "Prove that the square root of 2 is irrational using proof by contradiction.",
        "expected": "mimo",
    },
    {
        "category": "Math",
        "message": "Solve the integral: ∫(3x² + 2x - 1)dx",
        "expected": "mimo",
    },
    {
        "category": "Code",
        "message": "Write a Python function to implement merge sort with O(n log n) time complexity.",
        "expected": "deepseek-coder",
    },
    {
        "category": "Code",
        "message": "Debug this JavaScript code: function fib(n) { return fib(n-1) + fib(n-2); }",
        "expected": "deepseek-coder",
    },
    {
        "category": "Creative",
        "message": "Write a short story about a robot discovering consciousness in a dystopian future.",
        "expected": "claude-sonnet-4-20250514",
    },
    {
        "category": "Creative",
        "message": "Write a haiku about the beauty of mathematics.",
        "expected": "claude-sonnet-4-20250514",
    },
    {
        "category": "General",
        "message": "What is the capital of France and what is it known for?",
        "expected": "gpt-4o",
    },
    {
        "category": "General",
        "message": "Explain how photosynthesis works in simple terms.",
        "expected": "gpt-4o",
    },
    {
        "category": "Analysis",
        "message": "Compare and contrast the pros and cons of microservices vs monolithic architecture.",
        "expected": "gpt-4o",
    },
    {
        "category": "Analysis",
        "message": "Analyze the key trends in the AI industry for 2025 and their implications.",
        "expected": "gpt-4o",
    },
]


def print_separator(char: str = "─", width: int = 72):
    print(char * width)


def print_header(title: str):
    print()
    print_separator("═")
    print(f"  {title}")
    print_separator("═")
    print()


def demo_classification():
    """Demo 1: Show task classification for each message."""
    print_header("Demo 1: Task Classification")

    classifier = TaskClassifier()

    for demo in DEMO_MESSAGES:
        result = classifier.classify(demo["message"])

        status = "✓" if result.task_type.value.lower() == demo["category"].lower() else "✗"
        print(f"  {status} [{demo['category']:>8}] → classified as: {result.task_type.value}")
        print(f"    Message: \"{demo['message'][:60]}...\"")
        print(f"    Confidence: {result.confidence:.1%}")
        print(f"    Scores: {json.dumps(result.scores)}")
        if result.matched_keywords:
            print(f"    Matched: {', '.join(result.matched_keywords[:3])}")
        print()


def demo_model_scoring():
    """Demo 2: Show model scoring for each task type."""
    print_header("Demo 2: Model Scoring by Task Type")

    classifier = TaskClassifier()

    for task_type in TaskType:
        scores = classifier.get_model_scores(task_type)
        sorted_models = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        print(f"  Task: {task_type.value.upper()}")
        print(f"  {'Model':<25} {'Score':>8} {'Cost/1K':>10} {'Best For':>12}")
        print(f"  {'─'*25} {'─'*8} {'─'*10} {'─'*12}")

        for model, score in sorted_models[:5]:
            pricing = MODEL_PRICING.get(model, {"input": 0.01, "output": 0.03})
            avg_cost = (pricing["input"] + pricing["output"]) / 2
            best = " ◄ PRIMARY" if model == sorted_models[0][0] else ""
            print(f"  {model:<25} {score:>8.2f} ${avg_cost:>8.4f}{best}")

        print()


def demo_routing_decisions():
    """Demo 3: Show full routing decisions."""
    print_header("Demo 3: Full Routing Decisions")

    # Set up a router with mock providers
    router = ModelRouter(
        classifier=TaskClassifier(),
        load_balancer=LoadBalancer(Strategy.LEAST_LATENCY),
    )

    # Register models
    for model, provider in [
        ("gpt-4o", "openai"),
        ("gpt-4o-mini", "openai"),
        ("deepseek-coder", "deepseek"),
        ("deepseek-chat", "deepseek"),
        ("mimo", "mimo"),
        ("MiMo-7B-RL", "mimo"),
        ("claude-sonnet-4-20250514", "anthropic"),
    ]:
        pricing = MODEL_PRICING.get(model, {"input": 0.01, "output": 0.03})
        avg_cost = (pricing["input"] + pricing["output"]) / 2
        router.register_model(model, provider, cost_per_1k=avg_cost)

    # Route each demo message
    correct = 0
    total = len(DEMO_MESSAGES)

    for demo in DEMO_MESSAGES:
        model, provider, decision = router.select_model(demo["message"])

        is_correct = model == demo["expected"]
        if is_correct:
            correct += 1

        status = "✓" if is_correct else "✗"
        print(f"  {status} Category: {demo['category']}")
        print(f"    Message: \"{demo['message'][:55]}...\"")
        print(f"    → Routed to: {model} (via {provider})")
        print(f"    Task: {decision.task_type} (confidence: {decision.confidence:.1%})")
        print(f"    Score: {decision.score:.4f}")
        print(f"    Breakdown: {json.dumps(decision.scores_breakdown)}")
        if decision.alternatives:
            alts = ", ".join(
                f"{a['model']} ({a['score']:.3f})" for a in decision.alternatives[:2]
            )
            print(f"    Alternatives: {alts}")
        print()

    print_separator()
    print(f"  Accuracy: {correct}/{total} ({correct/total:.0%})")
    print()


def demo_cost_optimization():
    """Demo 4: Show cost optimization suggestions."""
    print_header("Demo 4: Cost Optimization")

    from src.cost_tracker.optimizer import CostTracker, BudgetConfig

    tracker = CostTracker(budget=BudgetConfig(daily_limit=50.0, monthly_limit=500.0))

    # Simulate some spending
    for task_type in ["math", "code", "creative", "general"]:
        suggestion = tracker.suggest_cheaper_alternative("gpt-4o", task_type)
        if suggestion:
            pricing_current = MODEL_PRICING.get("gpt-4o", {"input": 0.01, "output": 0.03})
            pricing_alt = MODEL_PRICING.get(suggestion, {"input": 0.01, "output": 0.03})
            cost_current = (pricing_current["input"] + pricing_current["output"]) / 2
            cost_alt = (pricing_alt["input"] + pricing_alt["output"]) / 2
            savings = ((cost_current - cost_alt) / cost_current) * 100

            print(f"  Task: {task_type}")
            print(f"    Current: gpt-4o (${cost_current:.4f}/1K tokens)")
            print(f"    Suggested: {suggestion} (${cost_alt:.4f}/1K tokens)")
            print(f"    Savings: {savings:.0f}%")
        else:
            print(f"  Task: {task_type}")
            print(f"    gpt-4o is already cost-optimal for this task")
        print()

    # Budget check
    budget_check = tracker.check_budget(estimated_cost=0.05)
    print(f"  Budget Status:")
    print(f"    Daily: ${budget_check['daily_spend']:.2f} / ${budget_check['daily_limit']:.2f}")
    print(f"    Monthly: ${budget_check['monthly_spend']:.2f} / ${budget_check['monthly_limit']:.2f}")
    print(f"    Request allowed: {budget_check['allowed']}")


def main():
    print()
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║          AI Model Router — Routing Demo                     ║")
    print("║                                                              ║")
    print("║  Demonstrates intelligent task classification and model      ║")
    print("║  selection for optimal LLM routing.                          ║")
    print("╚══════════════════════════════════════════════════════════════╝")

    demo_classification()
    demo_model_scoring()
    demo_routing_decisions()
    demo_cost_optimization()

    print()
    print_separator("═")
    print("  Demo complete! The router classifies tasks and selects the")
    print("  optimal model based on task match, cost, and performance.")
    print_separator("═")
    print()


if __name__ == "__main__":
    main()
