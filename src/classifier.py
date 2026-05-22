"""Task classifier — determines the task type from a user's message."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TaskType(str, Enum):
    MATH = "math"
    CODE = "code"
    CREATIVE = "creative"
    GENERAL = "general"
    ANALYSIS = "analysis"


@dataclass
class ClassificationResult:
    task_type: TaskType
    confidence: float  # 0.0 to 1.0
    scores: dict[str, float] = field(default_factory=dict)
    matched_keywords: list[str] = field(default_factory=list)


# Keywords and patterns per task type
_TASK_PATTERNS: dict[TaskType, dict[str, Any]] = {
    TaskType.MATH: {
        "keywords": [
            "solve", "equation", "integral", "derivative", "prove", "theorem",
            "calculate", "algebra", "geometry", "trigonometry", "calculus",
            "matrix", "eigenvalue", "polynomial", "factorial", "sum of",
            "probability", "statistics", "mean", "variance", "standard deviation",
            "limit", "convergence", "divergent", "series", "sequence",
            "logarithm", "exponential", "sqrt", "square root",
        ],
        "patterns": [
            r"\d+\s*[\+\-\*\/\^]\s*\d+",       # arithmetic expressions
            r"[x-z]\s*[\^²³]\s*[\+\-]",         # polynomial expressions
            r"\b(?:dx|dy|dz)\b",                  # calculus notation
            r"\\(?:int|sum|prod|frac|sqrt)",       # LaTeX math
            r"=\s*0",                              # equations
            r"\b(?:lim|inf|sup)\b",               # limits
            r"\b\d+[x-z]\b",                      # algebraic terms
        ],
    },
    TaskType.CODE: {
        "keywords": [
            "code", "function", "program", "script", "algorithm", "implement",
            "debug", "error", "bug", "compile", "syntax", "refactor",
            "class", "method", "variable", "loop", "array", "list",
            "api", "endpoint", "database", "sql", "query", "git",
            "python", "javascript", "typescript", "rust", "golang", "java",
            "html", "css", "react", "docker", "kubernetes", "terraform",
            "write a function", "write a program", "write a script",
            "merge sort", "binary search", "linked list", "hash map",
            "regex", "regular expression", "unit test", "test case",
        ],
        "patterns": [
            r"```[\s\S]*?```",                     # code blocks
            r"\bdef\s+\w+\s*\(",                  # Python function
            r"\bfunction\s+\w+\s*\(",             # JS function
            r"\bclass\s+\w+",                     # class definition
            r"\bimport\s+\w+",                    # imports
            r"\b(?:for|while|if)\s*[\({]",        # control structures
            r"->\s*\w+",                          # type annotations
        ],
    },
    TaskType.CREATIVE: {
        "keywords": [
            "write a story", "write a poem", "creative", "fiction",
            "narrative", "character", "plot", "dialogue", "scene",
            "imagine", "fantasy", "adventure", "mystery", "romance",
            "haiku", "sonnet", "limerick", "prose", "essay",
            "brainstorm", "ideas for", "inspire", "artistic",
            "metaphor", "simile", "allegory", "satire",
            "short story", "flash fiction", "screenplay", "script",
        ],
        "patterns": [
            r"\bwrite\s+(?:a|me|an?)\s+(?:story|poem|song|essay|letter)\b",
            r"\bimagine\s+(?:a|you|that)\b",
            r"\bcreative\s+(?:writing|piece|work)\b",
        ],
    },
    TaskType.ANALYSIS: {
        "keywords": [
            "analyze", "analyse", "compare", "contrast", "evaluate",
            "assess", "review", "critique", "examine", "investigate",
            "pros and cons", "advantages", "disadvantages", "trade-off",
            "summarize", "summary", "key points", "main ideas",
            "data", "trend", "pattern", "insight", "findings",
            "strategy", "market", "competitor", "business",
        ],
        "patterns": [
            r"\banaly[sz]e\s+(?:the|this|these)\b",
            r"\bcompare\s+(?:and|the)\b",
            r"\bwhat\s+(?:are|is)\s+the\s+(?:pros|cons|advantage|disadvantage)\b",
        ],
    },
    TaskType.GENERAL: {
        "keywords": [
            "what", "how", "why", "when", "where", "who",
            "explain", "tell me", "describe", "define",
            "help", "assist", "recommend", "suggest",
            "translate", "convert", "summarize",
        ],
        "patterns": [
            r"^(?:what|how|why|when|where|who)\b",
            r"\bexplain\s+(?:to\s+me\s+)?(?:how|what|why)\b",
        ],
    },
}

# Model scoring weights per task type (task_match, latency, cost, availability, success_rate)
# Used by the router for model selection
TASK_MODEL_SCORES: dict[TaskType, dict[str, float]] = {
    TaskType.MATH: {
        "mimo": 0.95,
        "MiMo-7B-RL": 0.95,
        "gpt-4o": 0.75,
        "gpt-4o-mini": 0.60,
        "claude-sonnet-4-20250514": 0.70,
        "deepseek-coder": 0.50,
        "deepseek-chat": 0.65,
    },
    TaskType.CODE: {
        "deepseek-coder": 0.93,
        "gpt-4o": 0.85,
        "gpt-4o-mini": 0.72,
        "claude-sonnet-4-20250514": 0.80,
        "mimo": 0.60,
        "MiMo-7B-RL": 0.60,
        "deepseek-chat": 0.78,
    },
    TaskType.CREATIVE: {
        "claude-sonnet-4-20250514": 0.91,
        "gpt-4o": 0.82,
        "gpt-4o-mini": 0.70,
        "deepseek-chat": 0.65,
        "mimo": 0.55,
        "MiMo-7B-RL": 0.55,
        "deepseek-coder": 0.45,
    },
    TaskType.GENERAL: {
        "gpt-4o": 0.88,
        "claude-sonnet-4-20250514": 0.85,
        "gpt-4o-mini": 0.78,
        "deepseek-chat": 0.75,
        "mimo": 0.70,
        "MiMo-7B-RL": 0.70,
        "deepseek-coder": 0.55,
    },
    TaskType.ANALYSIS: {
        "gpt-4o": 0.90,
        "claude-sonnet-4-20250514": 0.87,
        "mimo": 0.80,
        "MiMo-7B-RL": 0.80,
        "gpt-4o-mini": 0.75,
        "deepseek-chat": 0.72,
        "deepseek-coder": 0.50,
    },
}


class TaskClassifier:
    """Classifies user messages into task types using keyword and pattern matching."""

    def __init__(self, custom_patterns: dict[TaskType, dict[str, Any]] | None = None):
        self.patterns = custom_patterns or _TASK_PATTERNS
        # Pre-compile regex patterns
        self._compiled: dict[TaskType, list[re.Pattern]] = {}
        for task_type, config in self.patterns.items():
            self._compiled[task_type] = [
                re.compile(p, re.IGNORECASE) for p in config.get("patterns", [])
            ]

    def classify(self, message: str) -> ClassificationResult:
        """Classify a single message into a task type.

        Scoring: each task type gets points for keyword matches (1 point each)
        and pattern matches (2 points each). The type with the highest score wins.
        """
        message_lower = message.lower()
        scores: dict[TaskType, float] = {t: 0.0 for t in TaskType}
        matched: dict[TaskType, list[str]] = {t: [] for t in TaskType}

        for task_type, config in self.patterns.items():
            # Keyword matching
            for kw in config.get("keywords", []):
                if kw.lower() in message_lower:
                    scores[task_type] += 1.0
                    matched[task_type].append(kw)

            # Pattern matching (weighted higher)
            for pattern in self._compiled.get(task_type, []):
                if pattern.search(message):
                    scores[task_type] += 2.0
                    matched[task_type].append(f"pattern:{pattern.pattern[:40]}")

        total = sum(scores.values()) or 1.0

        # Normalize to get confidence scores
        best_type = max(scores, key=lambda t: scores[t])
        best_score = scores[best_type]
        confidence = best_score / total if total > 0 else 0.0

        # If nothing matched at all, default to general with low confidence
        if best_score == 0:
            best_type = TaskType.GENERAL
            confidence = 0.3

        return ClassificationResult(
            task_type=best_type,
            confidence=round(confidence, 3),
            scores={t.value: round(s / total, 3) for t, s in scores.items()},
            matched_keywords=matched[best_type],
        )

    def get_model_scores(self, task_type: TaskType) -> dict[str, float]:
        """Return model suitability scores for a given task type."""
        return TASK_MODEL_SCORES.get(task_type, {})
